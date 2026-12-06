"""Physics-first unittest suite for simsopt.jax.biotsavart and device handling."""

import copy
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from scipy import constants as scipy_constants
import sympy as sp

from simsopt import load
from simsopt.field import BiotSavart, Coil, Current, JaxBiotSavart as FieldJaxBiotSavart, coils_via_symmetries
from simsopt.field.coil import CurrentSum, ScaledCurrent
from simsopt.field.magneticfield import MagneticFieldMultiply, MagneticFieldSum
from simsopt.geo import (
    CurveFilament,
    CurveHelical,
    CurvePerturbed,
    CurvePlanarFourier,
    CurveRZFourier,
    CurveXYZFourier,
    CurveXYZFourierSymmetries,
    FramedCurveCentroid,
    FramedCurveFrenet,
    FrameRotation,
    GaussianSampler,
    JaxCurveXYZFourier,
    PerturbationSample,
    RotatedCurve,
    SurfaceRZFourier,
    create_equally_spaced_curves,
)
from simsopt.objectives import SquaredFlux
import simsopt.jax
from simsopt.jax import (
    JaxBiotSavart,
    biot_savart_A,
    biot_savart_B,
    biot_savart_B_and_dB,
    biot_savart_B_and_dB_vjp,
    biot_savart_B_vjp,
    biot_savart_d2A_by_dXdX,
    biot_savart_d2B_by_dXdX,
    biot_savart_dA_by_dX,
    biot_savart_dB_by_dX,
    ensure_x64,
    group_coil_data,
    hessian_point_chunk_size,
    resolve_device,
)
from simsopt.jax._device import (
    _copy_numpy_leaves,
    _device_context,
    jit,
    to_device_f64,
)
from simsopt.jax.biotsavart import _DiffMode, _Integrand, _get_kernel, _get_pair_vjp_kernel, _get_vjp_kernel


def _make_aligned_buffer(shape) -> np.ndarray:
    """Return a 64-byte aligned float64 array (read zero-copy by CPU JAX device_put)."""
    size = int(np.prod(shape))
    storage = np.empty(size + 8, dtype=np.float64)
    start = (-storage.ctypes.data % 64) // storage.itemsize
    return storage[start : start + size].reshape(shape)


@jax.tree_util.register_pytree_node_class
@dataclass
class _RegisteredParams:
    """Registered JAX PyTree dataclass wrapping a NumPy array."""

    values: np.ndarray
    label: str = "params"

    def tree_flatten(self):
        return (self.values,), self.label

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(children[0], aux_data)


@jax.tree_util.register_pytree_node_class
class _RegisteredFloatParams(float):
    """Registered JAX PyTree subclass of float holding a NumPy leaf."""

    def __new__(cls, value: float, buf: np.ndarray):
        obj = super().__new__(cls, value)
        obj.buf = buf
        return obj

    def tree_flatten(self):
        return (self.buf,), float(self)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(aux_data, children[0])


class _OpaqueParams:
    """Unregistered opaque object used to verify tree mapping leaves it untouched."""

    def __init__(self, values):
        self.values = values


class BiotSavartFieldTests(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(0)
        self.curves = create_equally_spaced_curves(
            2, 3, stellsym=True, R0=1.0, R1=0.4, order=2, numquadpoints=40
        )
        for curve in self.curves:
            curve.x = curve.x + 0.02 * rng.standard_normal(curve.x.size)
        self.currents = [Current(1e5), Current(-4e4)]
        self.coils = coils_via_symmetries(self.curves, self.currents, 3, True)
        self.points_cyl = np.column_stack(
            (rng.uniform(0.9, 1.1, 7), rng.uniform(-7.0, 7.0, 7), rng.uniform(-0.1, 0.1, 7))
        )
        r, phi, z = self.points_cyl.T
        self.points = np.column_stack((r * np.cos(phi), r * np.sin(phi), z))

    def _assert_taylor_2nd_order(self, eval_at, slope, eps_values, *, final_rtol=None):
        """Assert O(eps^2) central-difference convergence to slope across decreasing step sizes."""
        err = np.inf
        for eps in eps_values:
            new_err = float(np.max(np.abs((eval_at(eps) - eval_at(-eps)) / (2.0 * eps) - slope)))
            self.assertLess(new_err, 0.3 * err)
            err = new_err
        if final_rtol is not None:
            self.assertLess(err, final_rtol * abs(float(slope)))

    def test_circular_loop_on_axis_analytic(self):
        """Circular loop on-axis B_z matches closed-form Biot-Savart and SymPy integral, and B_cyl preserves phi."""
        radius, current = 1.3, 2e5
        curve = CurveXYZFourier(64, 1)
        curve.set("xc(1)", radius)
        curve.set("ys(1)", radius)
        z_vals = np.array([-2.0, -0.4, 0.0, 0.25, 3.0])
        phi_vals = np.array([-0.7, 0.0, 1.9, 5.1, 8.0])
        points_cyl = np.column_stack((np.zeros_like(z_vals), phi_vals, z_vals))

        field = JaxBiotSavart([Coil(curve, Current(current))]).set_points_cyl(points_cyl)
        t_sym, z_sym = sp.symbols("t z", real=True)
        gamma_sym = sp.Matrix([radius * sp.cos(2 * sp.pi * t_sym), radius * sp.sin(2 * sp.pi * t_sym), 0])
        diff_sym = sp.Matrix([0, 0, z_sym]) - gamma_sym
        integrand_z = sp.simplify(gamma_sym.diff(t_sym).cross(diff_sym)[2] / diff_sym.norm() ** 3)
        mu0 = scipy_constants.mu_0
        expected_Bz = np.array([float((mu0 / (4.0 * np.pi)) * current * integrand_z.subs(z_sym, zv)) for zv in z_vals])
        analytic_Bz = mu0 * current * radius**2 / (2.0 * (radius**2 + z_vals**2) ** 1.5)
        np.testing.assert_allclose(expected_Bz, analytic_Bz, rtol=1e-14, atol=0)

        expected_cart = np.column_stack((np.zeros_like(z_vals), np.zeros_like(z_vals), analytic_Bz))
        dBz_dz = -3.0 * z_vals * analytic_Bz / (radius**2 + z_vals**2)
        expected_grad_abs = np.column_stack((np.zeros_like(z_vals), np.zeros_like(z_vals), dBz_dz))
        atol_b = 1e-14 * analytic_Bz.max()
        np.testing.assert_allclose(field.B(), expected_cart, rtol=1e-14, atol=atol_b)
        np.testing.assert_allclose(field.AbsB(), np.abs(analytic_Bz)[:, None], rtol=1e-14, atol=atol_b)
        np.testing.assert_allclose(field.B_cyl(), expected_cart, rtol=1e-14, atol=atol_b)
        np.testing.assert_allclose(field.A(), 0.0, atol=atol_b * radius)
        np.testing.assert_allclose(field.A_cyl(), 0.0, atol=atol_b * radius)
        atol_g = 1e-13 * np.abs(dBz_dz).max()
        np.testing.assert_allclose(field.GradAbsB(), expected_grad_abs, rtol=1e-13, atol=atol_g)
        np.testing.assert_allclose(field.GradAbsB_cyl(), expected_grad_abs, rtol=1e-13, atol=atol_g)
        np.testing.assert_allclose(field.get_points_cyl()[:, 1], np.fmod(phi_vals, 2.0 * np.pi), rtol=0, atol=1e-15)

        # Pure kernel matches object wrapper and zero-current unit derivative still gives unit-current B.
        B_pure = biot_savart_B(
            field.get_points_cart(), curve.gamma()[None, ...], curve.gammadash()[None, ...], np.array([current])
        )
        np.testing.assert_allclose(B_pure, expected_cart, rtol=1e-14, atol=atol_b)
        zero_curr_field = JaxBiotSavart([Coil(curve, Current(0.0))]).set_points_cyl(points_cyl)
        np.testing.assert_allclose(
            zero_curr_field.dB_by_dcoilcurrents()[0], expected_cart / current, rtol=1e-14, atol=atol_b / current
        )

    def test_symmetries_and_current_linearity(self):
        """B obeys nfp rotation symmetry, stellarator symmetry, and linearity in currents."""
        field = JaxBiotSavart(self.coils).set_points(self.points)
        B = np.asarray(field.B())
        angle = 2.0 * np.pi / 3.0
        rot = np.array([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])
        flip = np.diag([1.0, -1.0, -1.0])

        for name, transform, sign in (("nfp rotation", rot, 1.0), ("stellarator symmetry", flip, -1.0)):
            with self.subTest(symmetry=name):
                mapped = np.asarray(field.set_points(self.points @ transform.T).B())
                np.testing.assert_allclose(mapped, sign * B @ transform.T, rtol=1e-13, atol=1e-13 * np.abs(B).max())

        field.set_points(self.points)
        for cur in self.currents:
            cur.x = -2.5 * cur.x
        np.testing.assert_allclose(field.B(), -2.5 * B, rtol=1e-13, atol=1e-13 * np.abs(B).max())

    def test_mixed_coils_nquad_and_tiling_matches_native(self):
        """B, AbsB, B_cyl, and dB_by_dcoilcurrents match C++ BiotSavart across coil types, nquad, tiling, and empty cases."""
        rng = np.random.default_rng(2)
        curves = self.curves
        sample = PerturbationSample(GaussianSampler(curves[0].quadpoints, 1e-2, 0.2, n_derivs=1), randomgen=rng)
        rotation = FrameRotation(curves[1].quadpoints, 1)
        rotation.x = [0.2, -0.1, 0.05]
        symmetric = CurveXYZFourierSymmetries(40, 1, nfp=3, stellsym=True, ntor=1)
        symmetric.x = [1.6, 0.05, 0.05, 0.05]
        planar = CurvePlanarFourier(40, 1)
        planar.x = [0.3, 0.02, 0.01, 1.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.8]
        rz = CurveRZFourier(40, 1, 3, True)
        rz.x = [1.8, 0.05, 0.05]
        first, second = Current(1e5), Current(-3e4)
        mixed = [
            Coil(CurvePerturbed(curves[0], sample), first),
            Coil(JaxCurveXYZFourier(40, 2, dofs=curves[0].dofs), Current(2e4)),
            Coil(CurveFilament(FramedCurveCentroid(curves[1], rotation), 0.01, 0.02), CurrentSum(first, ScaledCurrent(second, -1.0))),
            Coil(CurvePerturbed(CurveFilament(FramedCurveFrenet(curves[1], rotation), -0.01, 0.02), sample), ScaledCurrent(second, -2.0)),
            Coil(symmetric, Current(3e4)),
            Coil(planar, Current(-2e4)),
            Coil(rz, Current(1e4)),
            Coil(CurveHelical(40, 1, 5, 2, 1.0, 0.45), Current(5e3)),
            Coil(curves[0], Current(0.0)),
        ]

        # Exercise mixed nquad > 64, > 64 coils in one group (coil tiling), and points > 256 (point tiling).
        fine = create_equally_spaced_curves(2, 3, stellsym=True, R0=1.0, R1=0.4, order=2, numquadpoints=100)
        fine[1] = CurveXYZFourier(150, 2, dofs=fine[1].dofs)
        many_coils = [Coil(fine[0], Current(1e4 * (1 + (i % 5)))) for i in range(70)] + [
            Coil(fine[1], Current(1e4 * (1 + (i % 5)))) for i in range(10)
        ]
        many_points_cyl = np.column_stack(
            (rng.uniform(0.9, 1.1, 1100), rng.uniform(0.0, 7.0, 1100), rng.uniform(-0.1, 0.1, 1100))
        )

        variants = {
            "stellarator-symmetric": (self.coils, self.points_cyl),
            "mixed curve and current types": (mixed, self.points_cyl),
            "tiling 80 coils (70+10) x 100/150 nodes x 1100 points": (many_coils, many_points_cyl),
            "zero coils": ([], self.points_cyl),
        }
        for name, (coils, pts_cyl) in variants.items():
            with self.subTest(variant=name):
                native = BiotSavart(coils).set_points_cyl(pts_cyl)
                field = JaxBiotSavart(coils).set_points_cyl(pts_cyl)
                np.testing.assert_allclose(field.get_points_cart(), native.get_points_cart(), rtol=1e-15, atol=1e-15)
                np.testing.assert_allclose(field.get_points_cyl(), native.get_points_cyl(), rtol=1e-15, atol=1e-15)
                for method_name in (
                    "B",
                    "AbsB",
                    "B_cyl",
                    "dB_by_dX",
                    "A",
                    "dA_by_dX",
                    "A_cyl",
                    "GradAbsB",
                    "GradAbsB_cyl",
                ):
                    expected = getattr(native, method_name)()
                    actual = getattr(field, method_name)()
                    self.assertEqual(actual.dtype, jnp.float64)
                    np.testing.assert_allclose(
                        actual, expected, rtol=1e-11, atol=1e-12 * np.abs(expected).max(initial=0.0)
                    )
                if name == "zero coils":
                    self.assertTrue(np.all(np.isnan(np.asarray(field.GradAbsB()))))
                    self.assertTrue(np.all(np.isnan(np.asarray(field.GradAbsB_cyl()))))
                actual_pairs = field.B_and_dB()
                expected_pairs = (native.B(), native.dB_by_dX())
                self.assertEqual(len(actual_pairs), len(expected_pairs))
                for actual_pair, expected_pair in zip(actual_pairs, expected_pairs):
                    np.testing.assert_allclose(
                        actual_pair, expected_pair, rtol=1e-11, atol=1e-12 * np.abs(expected_pair).max(initial=0.0)
                    )
                for deriv_method in (
                    "dB_by_dcoilcurrents",
                    "d2B_by_dXdcoilcurrents",
                    "dA_by_dcoilcurrents",
                    "d2A_by_dXdcoilcurrents",
                ):
                    actual_d = getattr(field, deriv_method)()
                    expected_d = getattr(native, deriv_method)()
                    self.assertEqual(len(actual_d), len(expected_d))
                    for actual_i, expected_i in zip(actual_d, expected_d):
                        np.testing.assert_allclose(
                            actual_i, expected_i, rtol=1e-11, atol=1e-12 * np.abs(expected_i).max(initial=0.0)
                        )
                if len(pts_cyl) <= 200 or name == "zero coils":
                    hess_native, hess_field = native, field
                else:
                    # > 32 points still triggers multi-chunk Hessian tiling cleanly without 70x1100 overhead.
                    hess_native = BiotSavart(coils).set_points_cyl(pts_cyl[:200])
                    hess_field = JaxBiotSavart(coils).set_points_cyl(pts_cyl[:200])
                for method_name in ("d2B_by_dXdX", "d2A_by_dXdX"):
                    expected = getattr(hess_native, method_name)()
                    np.testing.assert_allclose(
                        getattr(hess_field, method_name)(), expected, rtol=1e-10, atol=1e-12 * np.abs(expected).max(initial=0.0)
                    )
                for deriv_method in ("d3B_by_dXdXdcoilcurrents", "d3A_by_dXdXdcoilcurrents"):
                    actual_hd = getattr(hess_field, deriv_method)()
                    expected_hd = getattr(hess_native, deriv_method)()
                    self.assertEqual(len(actual_hd), len(expected_hd))
                    for actual_i, expected_i in zip(actual_hd, expected_hd):
                        np.testing.assert_allclose(
                            actual_i, expected_i, rtol=1e-10, atol=1e-12 * np.abs(expected_i).max(initial=0.0)
                        )

        # Native C++ MagneticField rejects 0-point arrays; verify JaxBiotSavart preserves shapes cleanly.
        empty_pts_field = JaxBiotSavart(self.coils).set_points(np.zeros((0, 3)))
        for method_name, shape in (
            ("B", (0, 3)),
            ("A", (0, 3)),
            ("d2B_by_dXdX", (0, 3, 3, 3)),
            ("d2A_by_dXdX", (0, 3, 3, 3)),
            ("AbsB", (0, 1)),
            ("GradAbsB", (0, 3)),
            ("B_cyl", (0, 3)),
            ("A_cyl", (0, 3)),
            ("GradAbsB_cyl", (0, 3)),
        ):
            self.assertEqual(getattr(empty_pts_field, method_name)().shape, shape)
        self.assertEqual([a.shape for a in empty_pts_field.dB_by_dcoilcurrents()], [(0, 3)] * len(self.coils))
        self.assertEqual([hessian_point_chunk_size(n) for n in (1024, 4, 0)], [128, 1, 0])

    def test_field_follows_changes_and_copy(self):
        """Field and its shallow copy invalidate caches on point, DOF, fixed-DOF, and current updates."""
        sample = PerturbationSample(
            GaussianSampler(self.curves[0].quadpoints, 1e-2, 0.2, n_derivs=1), randomgen=np.random.default_rng(3)
        )
        coils = coils_via_symmetries([CurvePerturbed(self.curves[0], sample), self.curves[1]], self.currents, 3, True)
        field = JaxBiotSavart(coils).set_points(self.points)
        copied = copy.copy(field)
        # Empty coils deepcopy cleanly; native C++ Coil objects are not picklable.
        self.assertEqual(copy.deepcopy(JaxBiotSavart([], device="cpu").set_points(self.points)).B().shape, (len(self.points), 3))
        with self.assertRaises(TypeError):
            copy.deepcopy(field)

        field.coils.append(coils[0])
        self.assertEqual(len(field.coils), len(coils))
        changes = {
            "none": lambda: None,
            "set_points": lambda: field.set_points(jnp.asarray(self.points[::-1])),
            "set_points_cyl": lambda: field.set_points_cyl(field.get_points_cyl() + [0.05, 0.1, 0.02]),
            "field.x": lambda: setattr(field, "x", 1.01 * field.x),
            "curve.x": lambda: setattr(self.curves[1], "x", self.curves[1].x + 2e-3),
            "current.x": lambda: setattr(self.currents[0], "x", [2.5e5]),
            "fix DOF": lambda: self.curves[1].fix(0),
            "set fixed DOF": lambda: self.curves[1].set(0, self.curves[1].get(0) + 5e-3),
            "current scale": lambda: setattr(coils[-1].current, "scale", 1.5),
        }
        for name, apply in changes.items():
            apply()
            for label, f in (("field", field), ("copy", copied)):
                with self.subTest(change=name, target=label):
                    np.testing.assert_allclose(f.B(), BiotSavart(coils).set_points(f.get_points_cart()).B(), rtol=1e-12, atol=1e-14)

    def test_async_mutation_safety(self):
        """Mutating caller NumPy or aliased CPU device_put buffers does not alter held points or fields."""
        native_b = BiotSavart(self.coils).set_points(self.points).B()
        for kind in ("NumPy", "JAX device_put"):
            with self.subTest(buffer=kind):
                buf = _make_aligned_buffer(self.points.shape)
                buf[:] = self.points
                passed = buf if kind == "NumPy" else jax.device_put(buf, resolve_device("cpu"))
                field = JaxBiotSavart(self.coils, device="cpu").set_points_cart(passed)
                buf += 0.3
                np.testing.assert_array_equal(field.get_points_cart(), self.points)
                np.testing.assert_allclose(field.B(), native_b, rtol=1e-12, atol=1e-14)

        # Pure kernel snapshots aligned NumPy inputs safely.
        pts_buf, g_buf, gd_buf, i_buf = (
            _make_aligned_buffer(s) for s in (self.points.shape, (1, 40, 3), (1, 40, 3), (1,))
        )
        pts_buf[:], g_buf[0], gd_buf[0], i_buf[0] = self.points, self.curves[0].gamma(), self.curves[0].gammadash(), 1e5
        expected = BiotSavart([Coil(self.curves[0], Current(1e5))]).set_points(self.points).B()
        held = biot_savart_B(pts_buf, g_buf, gd_buf, i_buf)
        pts_buf += 1.0
        g_buf += 1.0
        gd_buf += 1.0
        i_buf[:] = 0.0
        np.testing.assert_allclose(held, expected, rtol=1e-12, atol=1e-14)

        # Returned dB_by_dcoilcurrents list and arrays survive subsequent point changes.
        field = JaxBiotSavart(self.coils).set_points(self.points)
        held_list = field.dB_by_dcoilcurrents()
        snap0 = np.array(held_list[0], copy=True)
        held_list[0] = None
        field.set_points(self.points + 0.25)
        self.assertIsNotNone(field.dB_by_dcoilcurrents()[0])
        np.testing.assert_allclose(field.set_points(self.points).dB_by_dcoilcurrents()[0], snap0, rtol=1e-14)

    def test_save_load_and_clear_points(self):
        """GSON save/load preserves points, cylindrical phi, device, B, and cleared-points state."""
        pts_cyl = np.vstack([self.points_cyl, [[0.0, 0.7, 0.2]]])
        for dev in (None, "cpu"):
            with self.subTest(device=dev), TemporaryDirectory() as tmp:
                field = JaxBiotSavart(self.coils, device=dev).set_points_cyl(pts_cyl)
                path = Path(tmp) / "field.json"
                field.save(path)
                loaded = load(path)
                np.testing.assert_array_equal(loaded.get_points_cart(), field.get_points_cart())
                np.testing.assert_allclose(loaded.get_points_cyl(), field.get_points_cyl(), rtol=1e-15, atol=1e-15)
                np.testing.assert_allclose(loaded.B(), field.B(), rtol=1e-14, atol=1e-16)
                np.testing.assert_allclose(loaded.B_cyl(), field.B_cyl(), rtol=1e-14, atol=1e-16)
                if dev == "cpu":
                    self.assertEqual(loaded._device.platform, "cpu")
                field.clear_points()
                self.assertIsNone(field.get_points_cart_ref())
                field.save(path)
                for f in (field, load(path)):
                    with self.assertRaises(RuntimeError):
                        f.B()

    def test_field_arithmetic_and_device_validation(self):
        """Unsupported native field arithmetic raises TypeError; device and float64 transfer validation works."""
        field = JaxBiotSavart(self.coils)
        for name, op in (
            ("add", lambda: field + field),
            ("radd", lambda: BiotSavart(self.coils) + field),
            ("mul", lambda: field * 2.0),
            ("rmul", lambda: 2.0 * field),
            ("MagneticFieldSum", lambda: MagneticFieldSum([BiotSavart(self.coils), field])),
            ("MagneticFieldMultiply", lambda: MagneticFieldMultiply(2.0, field)),
        ):
            with self.subTest(op=name), self.assertRaises(TypeError):
                op()

        for bad in ("tpu", "invalid", 123):
            with self.subTest(bad_device=bad), self.assertRaises(ValueError):
                resolve_device(bad)

        self.assertEqual(to_device_f64([1.0, 2.0], device="cpu").dtype, jnp.float64)
        mixed_buf = _make_aligned_buffer((4096,))
        mixed_buf[:] = np.arange(4096.0)
        mixed_placed = to_device_f64([jnp.zeros(4096, dtype=jnp.float64), mixed_buf], device="cpu")
        mixed_buf[:] = -999.0
        np.testing.assert_array_equal(np.asarray(mixed_placed)[1], np.arange(4096.0))
        self.assertEqual(group_coil_data([], [], []), [])
        with self.assertRaises(ValueError):
            group_coil_data([self.curves[0].gamma()], [], [])

        fake_config = mock.Mock(values={"jax_enable_x64": False})
        with mock.patch.object(simsopt.jax._device.jax, "config", fake_config):
            with self.assertRaises(RuntimeError):
                ensure_x64()

    def test_fresh_process_isolation_and_standalone_x64(self):
        """Importing core simsopt stays isolated; standalone simsopt.jax enables float64 without simsopt.geo or field."""
        self.assertIs(FieldJaxBiotSavart, JaxBiotSavart)
        env = {**os.environ, "JAX_PLATFORMS": "cpu"}

        iso_proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import json, sys, simsopt, jax; "
                "print(json.dumps({'has_jax_pkg': 'simsopt.jax' in sys.modules, "
                "'has_geo': any(k.startswith('simsopt.geo') for k in sys.modules), "
                "'has_mpi': 'mpi4py.MPI' in sys.modules, "
                "'x64': bool(jax.config.values['jax_enable_x64'])}))",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        iso = json.loads(iso_proc.stdout.strip().splitlines()[-1])
        self.assertEqual(iso, {"has_jax_pkg": False, "has_geo": False, "has_mpi": False, "x64": False})

        standalone_proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import json, sys, numpy as np, simsopt.jax; "
                "theta = np.linspace(0.0, 2*np.pi, 64, endpoint=False); "
                "g = np.column_stack((np.cos(theta), np.sin(theta), np.zeros_like(theta)))[None]; "
                "gd = 2*np.pi*np.column_stack((-np.sin(theta), np.cos(theta), np.zeros_like(theta)))[None]; "
                "b = simsopt.jax.biot_savart_B(np.array([[0.0, 0.0, 0.5]]), g, gd, np.array([1e5])); "
                "print(json.dumps({'has_geo': any(k.startswith('simsopt.geo') for k in sys.modules), "
                "'has_field': any(k.startswith('simsopt.field') for k in sys.modules), "
                "'has_mpi': 'mpi4py.MPI' in sys.modules, "
                "'dtype': str(b.dtype), 'bz': float(b[0, 2])}))",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        standalone = json.loads(standalone_proc.stdout.strip().splitlines()[-1])
        for flag in ("has_geo", "has_field", "has_mpi"):
            self.assertFalse(standalone[flag], msg=flag)
        self.assertEqual(standalone["dtype"], "float64")
        np.testing.assert_allclose(standalone["bz"], scipy_constants.mu_0 * 1e5 / (2.0 * 1.25**1.5), rtol=1e-13)

        # Missing GPU backend raises RuntimeError explicitly on CPU-only JAX.
        gpu_err_proc = subprocess.run(
            [sys.executable, "-c", "from simsopt.jax import resolve_device; resolve_device('gpu')"],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(gpu_err_proc.returncode, 0)
        self.assertIn("RuntimeError", gpu_err_proc.stderr)

    def test_imports_do_not_initialize_xla_with_invalid_platform(self):
        """Fresh imports avoid XLA init, standalone simsopt.jax keeps platform flags, and explicit device overrides default."""
        env = {k: v for k, v in os.environ.items() if k not in ("JAX_PLATFORMS", "JAX_PLATFORM_NAME")}
        env["JAX_PLATFORM_NAME"] = "tpu"
        script = (
            "import json, sys, jax; sys.modules['desc'] = None; import simsopt.{module}; "
            "from jax._src import xla_bridge; "
            "fn = getattr(xla_bridge, 'backends_are_initialized', None); "
            "init = fn() if callable(fn) else bool(getattr(xla_bridge, '_backends', ())); "
            "print(json.dumps({{'initialized': bool(init), 'platform': jax.config.values.get('jax_platform_name', '')}}))"
        )
        for module in ("field", "jax"):
            with self.subTest(module=module):
                proc = subprocess.run(
                    [sys.executable, "-c", script.format(module=module)], env=env, capture_output=True, text=True
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                data = json.loads(proc.stdout.strip().splitlines()[-1])
                self.assertFalse(data["initialized"])
                if module == "jax":
                    self.assertEqual(data["platform"], "tpu")

        # Explicit device= on JaxBiotSavart overrides a locked default device (e.g. simsopt.geo.jit CPU default).
        two_dev_env = {**os.environ, "JAX_PLATFORMS": "cpu"}
        two_dev_env["XLA_FLAGS"] = (
            two_dev_env.get("XLA_FLAGS", "").strip() + " --xla_force_host_platform_device_count=2"
        ).strip()
        two_dev_script = (
            "import jax, numpy as np\n"
            "from simsopt.geo import CurveXYZFourier\n"
            "from simsopt.field import Coil, Current, JaxBiotSavart\n"
            "dev0, dev1 = jax.devices('cpu')[:2]\n"
            "jax.config.update('jax_default_device', dev0)\n"
            "c = CurveXYZFourier(16, 1); c.set('xc(0)', 1.0); c.set('xc(1)', 0.3); c.set('zs(1)', 0.3)\n"
            "bs = JaxBiotSavart([Coil(c, Current(1e5))], device=dev1).set_points(np.array([[1.1, 0.0, 0.05]]))\n"
            "outs = [bs.B(), bs.AbsB(), bs.B_cyl(), *bs.dB_by_dcoilcurrents()]\n"
            "bad = [o.device for o in outs if o.device != dev1]\n"
            "if bad: raise SystemExit(f'wrong devices: {bad}')\n"
        )
        dev_proc = subprocess.run([sys.executable, "-c", two_dev_script], env=two_dev_env, capture_output=True, text=True)
        self.assertEqual(dev_proc.returncode, 0, dev_proc.stderr)

    def test_on_device_kernels_do_not_transfer_host_data(self):
        """On-device kernels and transfers run under transfer_guard('disallow') without host-to-device copies."""
        device = resolve_device("cpu")
        gamma, gammadash, current = (
            self.curves[0].gamma()[None, ...],
            self.curves[0].gammadash()[None, ...],
            np.array([1e5]),
        )
        expected_b = biot_savart_B(self.points, gamma, gammadash, current)
        expected_pair = biot_savart_B_and_dB(self.points, gamma, gammadash, current)
        points, g, gd, curr = (jax.device_put(a, device) for a in (self.points, gamma, gammadash, current))
        grad_fn = jax.jit(
            jax.grad(lambda p, gg, ggd, cc: 0.5 * jnp.sum(biot_savart_B(p, gg, ggd, cc) ** 2), argnums=(1, 2, 3))
        )
        with jax.transfer_guard("disallow"):
            placed = to_device_f64(points, device=device)
            actual_b = biot_savart_B(points, g, gd, curr)
            actual_pair = biot_savart_B_and_dB(points, g, gd, curr)
            actual_grad = grad_fn(points, g, gd, curr)
        np.testing.assert_array_equal(placed, self.points)
        np.testing.assert_allclose(actual_b, expected_b, rtol=1e-13, atol=1e-14)
        for act_p, exp_p in zip(actual_pair, expected_pair):
            np.testing.assert_allclose(act_p, exp_p, rtol=1e-13, atol=1e-14)
        self.assertEqual([a.shape for a in actual_grad], [gamma.shape, gammadash.shape, current.shape])

    def test_jit_snapshots_numpy_pytree_leaves(self):
        """jit snapshots registered-PyTree NumPy leaves before dispatch while leaving opaque objects untouched."""
        aligned = _make_aligned_buffer((4096,))
        aligned[:] = np.arange(4096.0)
        params = _RegisteredParams(aligned)

        copied = _copy_numpy_leaves(params)
        self.assertIsInstance(copied, _RegisteredParams)
        self.assertIsNot(copied.values, aligned)
        aligned[:] = -1.0
        np.testing.assert_array_equal(copied.values, np.arange(4096.0))

        compiled = jit(lambda p: p.values * 2.0)
        aligned[:] = np.arange(4096.0)
        result = compiled(params)
        aligned[:] = -2.0
        np.testing.assert_array_equal(result, 2.0 * np.arange(4096.0))

        aligned[:] = np.arange(4096.0)
        static_result = jit(lambda p, scale: p.values * scale, static_argnums=1)(params, 3)
        np.testing.assert_array_equal(static_result, 3.0 * np.arange(4096.0))

        opaque = _OpaqueParams(np.ones(4))
        for passthrough in (opaque, None):
            self.assertIs(_copy_numpy_leaves(passthrough), passthrough)
        self.assertEqual(_copy_numpy_leaves(7), 7)

        sub_buf = _make_aligned_buffer((16,))
        sub_buf[:] = np.arange(16.0)
        sub_copied = _copy_numpy_leaves(_RegisteredFloatParams(1.5, sub_buf))
        self.assertIsNot(sub_copied.buf, sub_buf)
        sub_buf[:] = -5.0
        np.testing.assert_array_equal(sub_copied.buf, np.arange(16.0))

    def test_device_context_shared_and_device_aware(self):
        """_device_context places new outputs on the reference device even when jax_default_device differs."""
        device = resolve_device("cpu")
        self.assertIs(simsopt.jax.biotsavart._device_context, _device_context)
        for target in (device, jax.device_put(self.points, device)):
            with self.subTest(target=type(target).__name__):
                with _device_context(target):
                    self.assertEqual(jnp.zeros(1).device, device)
        for fallback in (None, object(), np.zeros(3)):
            with self.subTest(fallback=type(fallback).__name__):
                with _device_context(fallback):
                    self.assertIsInstance(jnp.zeros(1).device, jax.Device)

        two_dev_env = {**os.environ, "JAX_PLATFORMS": "cpu"}
        two_dev_env["XLA_FLAGS"] = (
            two_dev_env.get("XLA_FLAGS", "").strip() + " --xla_force_host_platform_device_count=2"
        ).strip()
        two_dev_script = (
            "import jax, jax.numpy as jnp, numpy as np\n"
            "from simsopt.jax._device import _device_context\n"
            "dev0, dev1 = jax.devices('cpu')[:2]\n"
            "jax.config.update('jax_default_device', dev0)\n"
            "for ref in (dev1, jax.device_put(np.zeros(1), dev1)):\n"
            "    with _device_context(ref):\n"
            "        out = jnp.zeros(1)\n"
            "    if out.device != dev1:\n"
            "        raise SystemExit(f'expected {dev1}, got {out.device}')\n"
        )
        proc = subprocess.run([sys.executable, "-c", two_dev_script], env=two_dev_env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_biot_savart_B_custom_vjp_grads_vmap_hvp_and_boundaries(self):
        """biot_savart_B analytical custom_vjp matches Taylor/FD across all args, I=0, empty shapes, vmap, and HVP."""
        rng = np.random.default_rng(19)
        g = np.stack([c.gamma() for c in self.curves])
        gd = np.stack([c.gammadash() for c in self.curves])
        curr = np.array([1.2e5, 0.0], dtype=np.float64)  # Exercise I=0 Euler homogeneity.
        pts = self.points
        v = rng.standard_normal(pts.shape)

        def scalar_obj(p, gg, ggd, cc):
            return jnp.sum(v * biot_savart_B(p, gg, ggd, cc))

        dp, dg, dgd, dc = jax.jit(jax.grad(scalar_obj, argnums=(0, 1, 2, 3)))(pts, g, gd, curr)
        hp, hg, hgd = (1e-2 * rng.standard_normal(a.shape) for a in (pts, g, gd))
        hc = np.array([1e3, 1e3], dtype=np.float64)
        slope = float(jnp.sum(dp * hp) + jnp.sum(dg * hg) + jnp.sum(dgd * hgd) + jnp.sum(dc * hc))
        self._assert_taylor_2nd_order(
            lambda eps: float(scalar_obj(pts + eps * hp, g + eps * hg, gd + eps * hgd, curr + eps * hc)),
            slope,
            0.5 ** np.arange(3, 10),
            final_rtol=1e-8,
        )

        # At I=0, d_gammas[1] and d_gammadashs[1] vanish while d_currents[1] stays non-zero.
        np.testing.assert_array_equal(np.asarray(dg[1]), np.zeros_like(g[1]))
        np.testing.assert_array_equal(np.asarray(dgd[1]), np.zeros_like(gd[1]))
        self.assertGreater(abs(float(dc[1])), 0.0)

        # Multi-chunk VJP matches unchunked VJP across coil, quadrature, and point tiles (including points pullback).
        big_pts = rng.uniform(-0.2, 0.2, size=(300, 3))
        big_v = rng.standard_normal(big_pts.shape)
        g3, gd3 = np.concatenate([g, g[:1] + 0.05]), np.concatenate([gd, gd[:1]])
        curr3 = np.array([1.2e5, 0.0, -7e4], dtype=np.float64)
        grad_all = jax.grad(lambda p_, gg, ggd, cc: jnp.sum(big_v * biot_savart_B(p_, gg, ggd, cc)), argnums=(0, 1, 2, 3))
        with mock.patch.object(simsopt.jax.biotsavart, "COIL_CHUNK_SIZE", 0), mock.patch.object(
            simsopt.jax.biotsavart, "QUADRATURE_BLOCK_SIZE", 0
        ), mock.patch.object(simsopt.jax.biotsavart, "POINT_CHUNK_SIZE", 0):
            ref_grads = grad_all(big_pts, g3, gd3, curr3)
        with mock.patch.object(simsopt.jax.biotsavart, "COIL_CHUNK_SIZE", 2), mock.patch.object(
            simsopt.jax.biotsavart, "QUADRATURE_BLOCK_SIZE", 16
        ), mock.patch.object(simsopt.jax.biotsavart, "POINT_CHUNK_SIZE", 64):
            chk_grads = grad_all(big_pts, g3, gd3, curr3)
        for chk, ref in zip(chk_grads, ref_grads):
            np.testing.assert_allclose(chk, ref, rtol=1e-13, atol=1e-14)

        # vmap over forward and reverse passes (coils and points), plus reverse-over-reverse HVP.
        g_bat, gd_bat = jnp.stack([g, g + 0.01]), jnp.stack([gd, gd * 1.02])
        c_bat = jnp.stack([curr, np.array([8e4, -3e4])])
        vmapped_b = jax.jit(jax.vmap(biot_savart_B, in_axes=(None, 0, 0, 0)))(pts, g_bat, gd_bat, c_bat)
        loss_coils = lambda gg, ggd, cc: 0.5 * jnp.sum(biot_savart_B(pts, gg, ggd, cc) ** 2)
        vmapped_g = jax.jit(jax.vmap(jax.grad(loss_coils, argnums=(0, 1, 2))))(g_bat, gd_bat, c_bat)
        pts_bat = jnp.stack([pts, pts + 0.02])
        loss_pts = lambda p_: 0.5 * jnp.sum(biot_savart_B(p_, g, gd, curr) ** 2)
        vmapped_gp = jax.jit(jax.vmap(jax.grad(loss_pts)))(pts_bat)
        for idx in range(2):
            np.testing.assert_allclose(vmapped_b[idx], biot_savart_B(pts, g_bat[idx], gd_bat[idx], c_bat[idx]), rtol=1e-14)
            single_g = jax.grad(loss_coils, argnums=(0, 1, 2))(g_bat[idx], gd_bat[idx], c_bat[idx])
            for a, b in zip(vmapped_g, single_g):
                np.testing.assert_allclose(a[idx], b, rtol=1e-13, atol=1e-14)
            np.testing.assert_allclose(vmapped_gp[idx], jax.grad(loss_pts)(pts_bat[idx]), rtol=1e-13, atol=1e-14)

        def hvp_rev_rev(gg, ggd, cc):
            def inner(a, b, c):
                ga, gb, gc = jax.grad(loss_coils, argnums=(0, 1, 2))(a, b, c)
                return jnp.sum(ga * hg) + jnp.sum(gb * hgd) + jnp.sum(gc * hc)
            return jax.grad(inner, argnums=(0, 1, 2))(gg, ggd, cc)

        eps_h = 1e-6
        hvp_vals = jax.jit(hvp_rev_rev)(g, gd, curr)
        gp = jax.grad(loss_coils, argnums=(0, 1, 2))(g + eps_h * hg, gd + eps_h * hgd, curr + eps_h * hc)
        gm = jax.grad(loss_coils, argnums=(0, 1, 2))(g - eps_h * hg, gd - eps_h * hgd, curr - eps_h * hc)
        for actual_h, p_val, m_val in zip(hvp_vals, gp, gm):
            fd_h = (p_val - m_val) / (2.0 * eps_h)
            np.testing.assert_allclose(actual_h, fd_h, rtol=1e-6, atol=1e-8 * np.abs(fd_h).max(initial=1.0))

        # Degenerate empty shapes (P=0, C=0, Q=0) return zero arrays cleanly without division by zero.
        for empty_args in (
            (np.zeros((0, 3)), g, gd, curr),
            (pts, np.zeros((0, 40, 3)), np.zeros((0, 40, 3)), np.zeros((0,))),
            (pts, np.zeros((2, 0, 3)), np.zeros((2, 0, 3)), curr),
        ):
            out = biot_savart_B(*empty_args)
            self.assertEqual(out.shape, (empty_args[0].shape[0], 3))
            np.testing.assert_array_equal(np.asarray(out), np.zeros((empty_args[0].shape[0], 3)))
            eg = jax.grad(lambda *a: jnp.sum(biot_savart_B(*a)), argnums=(0, 1, 2, 3))(*empty_args)
            for arr, expected_arr in zip(eg, empty_args):
                self.assertEqual(arr.shape, expected_arr.shape)
                np.testing.assert_array_equal(np.asarray(arr), np.zeros_like(expected_arr))

        # Direct forward-mode jvp on biot_savart_B is documented as unsupported due to custom_vjp.
        with self.assertRaises(TypeError):
            jax.jvp(biot_savart_B, (pts, g, gd, curr), (hp, hg, hgd, hc))

    def test_caching_cyl_points_and_current_only_refresh(self):
        """JaxBiotSavart caches derived cylindrical points without altering GSON and keeps geometry on current-only edits."""
        field = JaxBiotSavart(self.coils).set_points(self.points)
        with mock.patch.object(
            simsopt.jax.biotsavart, "_cart_to_cyl", wraps=simsopt.jax.biotsavart._cart_to_cyl
        ) as spy_cyl:
            b_cyl_1 = field.B_cyl()
            pts_cyl_1 = field.get_points_cyl()
            a_cyl_1 = field.A_cyl()
            b_cyl_2 = field.B_cyl()
            self.assertEqual(spy_cyl.call_count, 1)
        np.testing.assert_array_equal(np.asarray(b_cyl_1), np.asarray(b_cyl_2))
        self.assertEqual(a_cyl_1.shape, self.points.shape)
        np.testing.assert_allclose(
            pts_cyl_1, BiotSavart(self.coils).set_points(self.points).get_points_cyl(), rtol=1e-15, atol=1e-15
        )
        # Derived cylindrical cache must not change GSON serialization semantics.
        self.assertIsNone(field.as_dict(serial_objs_dict={})["points_cyl"])

        # Current-only updates preserve device geometry buffers and unit-current caches.
        with mock.patch.object(
            simsopt.jax.biotsavart, "_per_group_unit_field", wraps=simsopt.jax.biotsavart._per_group_unit_field
        ) as spy_unit:
            unit_before = field.dB_by_dcoilcurrents()
            self.assertEqual(spy_unit.call_count, 1)
            gammas_buf_before, gammadashs_buf_before = field._coil_groups[0][:2]

            for label, mutate in (
                ("current.x", lambda: setattr(self.currents[0], "x", [2.2e5])),
                ("current.scale", lambda: setattr(self.coils[-1].current, "scale", 1.7)),
            ):
                with self.subTest(edit=label):
                    mutate()
                    np.testing.assert_allclose(
                        field.B(), BiotSavart(self.coils).set_points(self.points).B(), rtol=1e-12, atol=1e-14
                    )
                    self.assertIs(field._coil_groups[0][0], gammas_buf_before)
                    self.assertIs(field._coil_groups[0][1], gammadashs_buf_before)
                    unit_after = field.dB_by_dcoilcurrents()
                    self.assertEqual(spy_unit.call_count, 1)
                    np.testing.assert_array_equal(np.asarray(unit_after[0]), np.asarray(unit_before[0]))

            # Geometry edit invalidates both device geometry buffers and unit-current cache.
            self.curves[0].x = self.curves[0].x + 3e-3
            unit_after_geom = field.dB_by_dcoilcurrents()
            self.assertEqual(spy_unit.call_count, 2)
            self.assertIsNot(field._coil_groups[0][0], gammas_buf_before)
            np.testing.assert_allclose(
                unit_after_geom[0],
                BiotSavart(self.coils).set_points(self.points).dB_by_dcoilcurrents()[0],
                rtol=1e-11,
                atol=1e-12,
            )

        # Unnotified CurvePerturbed.resample() followed by a ScaledCurrent.scale edit must still see fresh geometry.
        pc = CurvePerturbed(
            self.curves[0],
            PerturbationSample(
                GaussianSampler(self.curves[0].quadpoints, 1e-2, 0.2, n_derivs=1), randomgen=np.random.default_rng(0)
            ),
        )
        pcoil = Coil(pc, ScaledCurrent(Current(1e5), 1.0))
        pfield = JaxBiotSavart([pcoil]).set_points(self.points)
        _ = pfield.B()
        _ = pfield.dB_by_dcoilcurrents()
        pc.resample()
        pcoil.current.scale = 2.0
        pnative = BiotSavart([pcoil]).set_points(self.points)
        np.testing.assert_allclose(pfield.B(), pnative.B(), rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(
            pfield.dB_by_dcoilcurrents()[0], pnative.dB_by_dcoilcurrents()[0], rtol=1e-12, atol=1e-13
        )

    def _assert_two_slot_vjp(self, seed, field_name, deriv_name, vjp_name, pair_vjp_name):
        """Verify native parity, two-slot independence, Taylor convergence, and empty/fixed edge cases for a VJP family."""
        rng = np.random.default_rng(seed)
        c_fourier = CurveXYZFourier(40, 2, dofs=self.curves[0].dofs)
        c_jax = JaxCurveXYZFourier(40, 2, dofs=self.curves[1].dofs)
        c_rot = RotatedCurve(c_jax, 2.0 * np.pi / 3.0, True)
        i_a, i_b = Current(1.2e5), Current(-5e4)
        c_fourier.fix(0)
        coils = [
            Coil(c_fourier, i_a),
            Coil(c_jax, ScaledCurrent(i_a, -0.5)),
            Coil(c_rot, CurrentSum(i_a, ScaledCurrent(i_b, 2.0))),
        ]
        field = JaxBiotSavart(coils).set_points(self.points)
        native = BiotSavart(coils).set_points(self.points)
        v = rng.standard_normal((len(self.points), 3))
        vgrad = rng.standard_normal((len(self.points), 3, 3))

        jax_vjp = getattr(field, vjp_name)(v)
        nat_vjp = getattr(native, vjp_name)(v)
        np.testing.assert_allclose(jax_vjp(field), nat_vjp(native), rtol=1e-11, atol=1e-13)
        np.testing.assert_allclose(
            jax_vjp(c_fourier, as_derivative=True).data[c_fourier],
            nat_vjp(c_fourier, as_derivative=True).data[c_fourier],
            rtol=1e-11,
        )

        jax_pair = getattr(field, pair_vjp_name)(v, vgrad)
        nat_pair = getattr(native, pair_vjp_name)(v, vgrad)
        for slot in (0, 1):
            np.testing.assert_allclose(jax_pair[slot](field), nat_pair[slot](native), rtol=1e-10, atol=1e-12)

        # Verify the two slots are never summed: perturbing vgrad leaves slot 0 unchanged and vice versa.
        np.testing.assert_array_equal(getattr(field, pair_vjp_name)(v, 3.0 * vgrad + 1.0)[0](field), jax_pair[0](field))
        np.testing.assert_array_equal(getattr(field, pair_vjp_name)(-2.0 * v + 1.0, vgrad)[1](field), jax_pair[1](field))

        x0 = field.x.copy()
        h = 1e-2 * rng.uniform(-1.0, 1.0, x0.size) * np.maximum(np.abs(x0), 1.0)
        for name, eval_j, slope in (
            (vjp_name, lambda: float(jnp.sum(v * getattr(field, field_name)())), jax_vjp(field) @ h),
            (f"{pair_vjp_name}[0]", lambda: float(jnp.sum(v * getattr(field, field_name)())), jax_pair[0](field) @ h),
            (f"{pair_vjp_name}[1]", lambda: float(jnp.sum(vgrad * getattr(field, deriv_name)())), jax_pair[1](field) @ h),
        ):
            with self.subTest(vjp=name):
                def _eval_at(eps, fn=eval_j):
                    field.x = x0 + eps * h
                    return fn()

                self._assert_taylor_2nd_order(_eval_at, slope, 0.5 ** np.arange(6))
                field.x = x0

        # Zero coils returns empty Derivative objects (compatible with Derivative addition).
        empty_field = JaxBiotSavart([]).set_points(self.points)
        empty_vjp = getattr(empty_field, vjp_name)(v)
        self.assertEqual(dict(empty_vjp.data), {})
        self.assertEqual(empty_vjp(empty_field, as_derivative=True).data, {})
        np.testing.assert_array_equal((empty_vjp + jax_vjp)(field), jax_vjp(field))
        empty_pair = getattr(empty_field, pair_vjp_name)(v, vgrad)
        self.assertEqual(dict(empty_pair[0].data), {})
        self.assertEqual(dict(empty_pair[1].data), {})

        # All-fixed coils populate full owner partials matching native BiotSavart.
        fixed_curve = CurveXYZFourier(16, 1)
        fixed_curve.set("xc(1)", 1.0)
        fixed_curve.set("ys(1)", 1.0)
        fixed_curr = Current(1.2e5)
        fixed_coils = [Coil(fixed_curve, fixed_curr)]
        fixed_field = JaxBiotSavart(fixed_coils).set_points(self.points)
        fixed_native = BiotSavart(fixed_coils).set_points(self.points)
        fixed_field.fix_all()
        for jax_d, nat_d in (
            (getattr(fixed_field, vjp_name)(v), getattr(fixed_native, vjp_name)(v)),
            *zip(getattr(fixed_field, pair_vjp_name)(v, vgrad), getattr(fixed_native, pair_vjp_name)(v, vgrad)),
        ):
            jax_full = jax_d(fixed_field, as_derivative=True).data
            nat_full = nat_d(fixed_native, as_derivative=True).data
            self.assertEqual(set(jax_full), {fixed_curve, fixed_curr})
            for owner in (fixed_curve, fixed_curr):
                np.testing.assert_allclose(jax_full[owner], nat_full[owner], rtol=1e-11, atol=1e-13)

        return c_fourier, c_jax, v, vgrad

    def test_jacobian_div_curl_free_and_spatial_taylor(self):
        """dB/dX is traceless (div B = 0), symmetric (curl B = 0), matches B_and_dB, and passes spatial Taylor test."""
        field = JaxBiotSavart(self.coils).set_points(self.points)
        B, dB = field.B_and_dB()
        dB_ad = field.dB_by_dX()
        np.testing.assert_allclose(B, field.B(), rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(dB, dB_ad, rtol=1e-13, atol=1e-13 * np.abs(dB_ad).max())
        np.testing.assert_allclose(np.trace(dB, axis1=1, axis2=2), 0.0, atol=1e-13 * np.abs(dB).max())
        np.testing.assert_allclose(dB, np.swapaxes(dB, 1, 2), atol=1e-13 * np.abs(dB).max())

        g, gd, curr = self.curves[0].gamma()[None, ...], self.curves[0].gammadash()[None, ...], np.array([1e5])
        np.testing.assert_allclose(
            biot_savart_dB_by_dX(self.points, g, gd, curr),
            biot_savart_B_and_dB(self.points, g, gd, curr)[1],
            rtol=1e-13,
            atol=1e-13,
        )

        # Second-order central differences in x verify dB[p, j, l] = dB_l / dx_j.
        direction = np.array([0.3, -0.5, 0.2])
        self._assert_taylor_2nd_order(
            lambda eps: np.asarray(field.set_points(self.points + eps * direction).B()),
            np.einsum("pjl,j->pl", np.asarray(dB), direction),
            0.5 ** np.arange(5, 11),
        )

    def test_vjp_two_slot_taylor_and_native_parity(self):
        """B_vjp and both separate slots of B_and_dB_vjp pass 2nd-order Taylor tests and match native."""
        c_fourier, c_jax, v, vgrad = self._assert_two_slot_vjp(7, "B", "dB_by_dX", "B_vjp", "B_and_dB_vjp")

        # Pure VJP kernels pass two-slot independence and central-difference check.
        g = np.stack([c_fourier.gamma(), c_jax.gamma()])
        gd = np.stack([c_fourier.gammadash(), c_jax.gammadash()])
        curr = np.array([1.2e5, -6e4])
        dg_b, dgd_b, dc_b = biot_savart_B_vjp(self.points, v, g, gd, curr)
        slot0, slot1 = biot_savart_B_and_dB_vjp(self.points, v, vgrad, g, gd, curr)
        for act, exp in zip(slot0, (dg_b, dgd_b, dc_b)):
            np.testing.assert_allclose(act, exp, rtol=1e-14)
        step_i = 1e3
        dc_fd = (
            float(jnp.sum(vgrad * biot_savart_dB_by_dX(self.points, g, gd, curr + step_i * np.array([1.0, 0.0]))))
            - float(jnp.sum(vgrad * biot_savart_dB_by_dX(self.points, g, gd, curr - step_i * np.array([1.0, 0.0]))))
        ) / (2.0 * step_i)
        np.testing.assert_allclose(slot1[2][0], dc_fd, rtol=1e-12)

    def test_squared_flux_matches_native(self):
        """SquaredFlux value and gradient on JaxBiotSavart match native BiotSavart."""
        surface = SurfaceRZFourier.from_nphi_ntheta(nphi=12, ntheta=8, nfp=3, range="half period")
        surface.set_rc(1, 0, 0.2)
        surface.set_zs(1, 0, 0.2)
        target = np.full((12, 8), 0.01)
        for defn in ("quadratic flux", "normalized", "local"):
            with self.subTest(definition=defn):
                native_sf = SquaredFlux(surface, BiotSavart(self.coils), target=target, definition=defn)
                jax_sf = SquaredFlux(surface, JaxBiotSavart(self.coils), target=target, definition=defn)
                np.testing.assert_allclose(jax_sf.J(), native_sf.J(), rtol=1e-12)
                np.testing.assert_allclose(
                    jax_sf.dJ(), native_sf.dJ(), rtol=1e-10, atol=1e-12 * np.abs(native_sf.dJ()).max()
                )

    def test_xla_issue_52437_current_first_contraction_guard(self):
        """Lowered StableHLO contracts currents before stack/concatenate (`openxla/xla#52437`)."""
        # Distinct prime dimensions (P=7, C=5, Q=16) distinguish coil axis 5 from spatial axis 3.
        pts = jax.ShapeDtypeStruct((7, 3), np.float64)
        g = jax.ShapeDtypeStruct((5, 16, 3), np.float64)
        gd = jax.ShapeDtypeStruct((5, 16, 3), np.float64)
        curr = jax.ShapeDtypeStruct((5,), np.float64)
        v = jax.ShapeDtypeStruct((7, 3), np.float64)
        vg = jax.ShapeDtypeStruct((7, 3, 3), np.float64)

        for name, lowered_fn, args in (
            ("B", _get_kernel(_Integrand.B, _DiffMode.VALUE), (pts, g, gd, curr)),
            ("dB_by_dX", _get_kernel(_Integrand.B, _DiffMode.JACOBIAN), (pts, g, gd, curr)),
            ("d2B_by_dXdX", _get_kernel(_Integrand.B, _DiffMode.HESSIAN), (pts, g, gd, curr)),
            ("B_and_dB", _get_kernel(_Integrand.B, _DiffMode.VALUE_AND_JACOBIAN), (pts, g, gd, curr)),
            ("A", _get_kernel(_Integrand.A, _DiffMode.VALUE), (pts, g, gd, curr)),
            ("dA_by_dX", _get_kernel(_Integrand.A, _DiffMode.JACOBIAN), (pts, g, gd, curr)),
            ("d2A_by_dXdX", _get_kernel(_Integrand.A, _DiffMode.HESSIAN), (pts, g, gd, curr)),
            ("B_vjp", _get_vjp_kernel(_Integrand.B, _DiffMode.VALUE), (pts, v, g, gd, curr)),
            ("dB_by_dX_vjp", _get_vjp_kernel(_Integrand.B, _DiffMode.JACOBIAN), (pts, vg, g, gd, curr)),
            ("B_and_dB_vjp", _get_pair_vjp_kernel(_Integrand.B), (pts, v, vg, g, gd, curr)),
            ("A_vjp", _get_vjp_kernel(_Integrand.A, _DiffMode.VALUE), (pts, v, g, gd, curr)),
            ("dA_by_dX_vjp", _get_vjp_kernel(_Integrand.A, _DiffMode.JACOBIAN), (pts, vg, g, gd, curr)),
            ("A_and_dA_vjp", _get_pair_vjp_kernel(_Integrand.A), (pts, v, vg, g, gd, curr)),
        ):
            with self.subTest(kernel=name):
                hlo_lines = lowered_fn.lower(*args).as_text().splitlines()
                dot_lines = [i for i, line in enumerate(hlo_lines) if "stablehlo.dot_general" in line]
                if name in ("A", "dA_by_dX", "d2A_by_dXdX"):
                    # Bilinear GEMM A-family contracts (P, C*Q) @ (C*Q, 3) with zero stablehlo.reduce ops.
                    self.assertTrue(dot_lines, f"{name} emitted no stablehlo.dot_general")
                    self.assertEqual([line for line in hlo_lines if "stablehlo.reduce" in line], [])
                elif "vjp" not in name:
                    self.assertTrue(dot_lines, f"{name} emitted no stablehlo.dot_general")
                    curr_dots = [i for i in dot_lines if "tensor<5xf64>" in hlo_lines[i]]
                    cat_lines = [i for i, line in enumerate(hlo_lines) if "stablehlo.concatenate" in line]
                    self.assertTrue(curr_dots, f"{name} has no current contraction dot_general")
                    if cat_lines:
                        self.assertLess(max(curr_dots), min(cat_lines))
                else:
                    # Analytical VJP kernels reduce component-major slices with no trailing-3 dot_general.
                    self.assertEqual([hlo_lines[i] for i in dot_lines if "x3xf64>" in hlo_lines[i]], [])
                # No reduction may carry a trailing length-3 component dimension (`openxla/xla#52437`).
                self.assertEqual(
                    [line for line in hlo_lines if "stablehlo.reduce" in line and "x3xf64>" in line], []
                )

    def test_B_dB_and_B_and_dB_share_cache(self):
        """GradAbsB/B_and_dB populate B and dB_by_dX caches and reuse them without redundant kernel calls."""
        field = JaxBiotSavart(self.coils).set_points(self.points)
        with mock.patch.object(
            simsopt.jax.biotsavart, "_get_kernel", wraps=simsopt.jax.biotsavart._get_kernel
        ) as spy_kernel:
            _ = field.GradAbsB()
            b_hit, db_hit = field.B(), field.dB_by_dX()
            b_pair2, db_pair2 = field.B_and_dB()
            self.assertEqual(spy_kernel.call_count, 1)
        self.assertIs(b_pair2, b_hit)
        self.assertIs(db_pair2, db_hit)

        # Reverse order: B() then dB_by_dX() satisfies B_and_dB()/GradAbsB() from cache without a 3rd call.
        field.set_points(self.points + 0.05)
        with mock.patch.object(
            simsopt.jax.biotsavart, "_get_kernel", wraps=simsopt.jax.biotsavart._get_kernel
        ) as spy_kernel:
            b_only, db_only = field.B(), field.dB_by_dX()
            b_from_pair, db_from_pair = field.B_and_dB()
            _ = field.GradAbsB()
            self.assertEqual(spy_kernel.call_count, 2)
        self.assertIs(b_from_pair, b_only)
        self.assertIs(db_from_pair, db_only)

    def test_vector_potential_curl_and_hessian_invariants(self):
        """curl(A) = B, div(A) = 0, Laplace(B) = Laplace(A) = 0, curl-free d2B symmetry, and spatial Taylor tests hold."""
        field = JaxBiotSavart(self.coils).set_points(self.points)
        B, dA, d2A, d2B = (np.asarray(getattr(field, m)()) for m in ("B", "dA_by_dX", "d2A_by_dXdX", "d2B_by_dXdX"))
        curl_A = np.column_stack((dA[:, 1, 2] - dA[:, 2, 1], dA[:, 2, 0] - dA[:, 0, 2], dA[:, 0, 1] - dA[:, 1, 0]))
        np.testing.assert_allclose(curl_A, B, rtol=1e-13, atol=1e-13 * np.abs(B).max())
        # Coulomb-gauge div(A) = 0, vacuum Laplace(A) = 0, vacuum Laplace(B) = 0 (checks zz entries),
        # and (j, l) symmetry of d2B from curl(B) = 0.
        np.testing.assert_allclose(np.einsum("pii->p", dA), 0.0, atol=1e-13 * np.abs(dA).max())
        np.testing.assert_allclose(np.einsum("piil->pl", d2A), 0.0, atol=1e-13 * np.abs(d2A).max())
        np.testing.assert_allclose(np.einsum("piil->pl", d2B), 0.0, atol=1e-13 * np.abs(d2B).max())
        np.testing.assert_allclose(d2B, np.swapaxes(d2B, 2, 3), atol=1e-13 * np.abs(d2B).max())

        # Pure A / dA / d2A / d2B kernels match the wrapper on a single coil.
        g, gd, curr = self.curves[0].gamma()[None, ...], self.curves[0].gammadash()[None, ...], np.array([1e5])
        single = JaxBiotSavart([Coil(self.curves[0], Current(1e5))]).set_points(self.points)
        for pure_fn, method_name in (
            (biot_savart_A, "A"),
            (biot_savart_dA_by_dX, "dA_by_dX"),
            (biot_savart_d2A_by_dXdX, "d2A_by_dXdX"),
            (biot_savart_d2B_by_dXdX, "d2B_by_dXdX"),
        ):
            np.testing.assert_allclose(pure_fn(self.points, g, gd, curr), getattr(single, method_name)(), rtol=1e-13)

        # Second-order spatial central-difference Taylor tests for dA/dX, d2A/dXdX, d2B/dXdX, and GradAbsB.
        direction = np.array([0.2, -0.4, 0.3])
        taylor_cases = (
            ("dA_by_dX", lambda: np.asarray(field.A()), np.einsum("pjl,j->pl", dA, direction)),
            ("d2A_by_dXdX", lambda: np.asarray(field.dA_by_dX()), np.einsum("pijl,i->pjl", d2A, direction)),
            ("d2B_by_dXdX", lambda: np.asarray(field.dB_by_dX()), np.einsum("pijl,i->pjl", d2B, direction)),
            ("GradAbsB", lambda: np.asarray(field.AbsB())[:, 0], np.einsum("pj,j->p", np.asarray(field.GradAbsB()), direction)),
        )
        for name, eval_fn, slope in taylor_cases:
            with self.subTest(spatial_deriv=name):
                self._assert_taylor_2nd_order(
                    lambda eps, fn=eval_fn: (field.set_points(self.points + eps * direction), fn())[1],
                    slope,
                    0.5 ** np.arange(5, 11),
                )

    def test_vector_potential_vjps_two_slot_taylor_and_native_parity(self):
        """A_vjp and both separate slots of A_and_dA_vjp pass 2nd-order Taylor tests and match native."""
        c_fourier, c_jax, v, vgrad = self._assert_two_slot_vjp(11, "A", "dA_by_dX", "A_vjp", "A_and_dA_vjp")

        # Zero-current Euler homogeneity and empty shapes on A, dA, d2A, d2B, and A_and_dA_vjp.
        g_zero = np.stack([c_fourier.gamma(), c_jax.gamma()])
        gd_zero = np.stack([c_fourier.gammadash(), c_jax.gammadash()])
        curr_zero = np.array([1.2e5, 0.0], dtype=np.float64)
        a_slot0, a_slot1 = _get_pair_vjp_kernel(_Integrand.A)(self.points, v, vgrad, g_zero, gd_zero, curr_zero)
        for slot in (a_slot0, a_slot1):
            np.testing.assert_array_equal(np.asarray(slot[0][1]), np.zeros_like(g_zero[1]))
            self.assertGreater(abs(float(slot[2][1])), 0.0)
        for pure_fn, tail in (
            (biot_savart_A, (3,)),
            (biot_savart_dA_by_dX, (3, 3)),
            (biot_savart_d2A_by_dXdX, (3, 3, 3)),
            (biot_savart_d2B_by_dXdX, (3, 3, 3)),
        ):
            for e_args in (
                (np.zeros((0, 3)), g_zero, gd_zero, curr_zero),
                (self.points, np.zeros((0, 40, 3)), np.zeros((0, 40, 3)), np.zeros((0,))),
                (self.points, np.zeros((2, 0, 3)), np.zeros((2, 0, 3)), curr_zero),
            ):
                out = pure_fn(*e_args)
                expected_shape = (e_args[0].shape[0],) + tail
                self.assertEqual(out.shape, expected_shape)
                np.testing.assert_array_equal(np.asarray(out), np.zeros(expected_shape))


if __name__ == "__main__":
    unittest.main()
