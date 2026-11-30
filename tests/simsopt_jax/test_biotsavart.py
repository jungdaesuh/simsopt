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
    to_device_bool,
    to_device_f64,
    to_device_i32,
)
from simsopt.jax.biotsavart import _DiffMode, _Integrand, _get_kernel, _get_vjp_kernel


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
        B_cart = np.asarray(field.B())
        abs_B = np.asarray(field.AbsB())
        B_cyl = np.asarray(field.B_cyl())

        # Verify analytic formula against SymPy quadrature integrand at z=0.25.
        t_sym, z_sym = sp.symbols("t z", real=True)
        gamma_sym = sp.Matrix([radius * sp.cos(2 * sp.pi * t_sym), radius * sp.sin(2 * sp.pi * t_sym), 0])
        gammadash_sym = gamma_sym.diff(t_sym)
        diff_sym = sp.Matrix([0, 0, z_sym]) - gamma_sym
        integrand_z = sp.simplify(gammadash_sym.cross(diff_sym)[2] / diff_sym.norm() ** 3)
        expected_Bz = np.array(
            [float(1e-7 * current * integrand_z.subs(z_sym, zv)) for zv in z_vals],
            dtype=np.float64,
        )
        analytic_Bz = 4e-7 * np.pi * current * radius**2 / (2.0 * (radius**2 + z_vals**2) ** 1.5)
        np.testing.assert_allclose(expected_Bz, analytic_Bz, rtol=1e-14, atol=0)

        expected_cart = np.column_stack((np.zeros_like(z_vals), np.zeros_like(z_vals), analytic_Bz))
        dBz_dz = -3.0 * z_vals * analytic_Bz / (radius**2 + z_vals**2)
        expected_grad_abs = np.column_stack((np.zeros_like(z_vals), np.zeros_like(z_vals), dBz_dz))
        np.testing.assert_allclose(B_cart, expected_cart, rtol=1e-14, atol=1e-14 * analytic_Bz.max())
        np.testing.assert_allclose(abs_B, np.abs(analytic_Bz)[:, None], rtol=1e-14, atol=1e-14 * analytic_Bz.max())
        np.testing.assert_allclose(B_cyl, expected_cart, rtol=1e-14, atol=1e-14 * analytic_Bz.max())
        np.testing.assert_allclose(field.A(), 0.0, atol=1e-14 * analytic_Bz.max() * radius)
        np.testing.assert_allclose(field.A_cyl(), 0.0, atol=1e-14 * analytic_Bz.max() * radius)
        np.testing.assert_allclose(
            field.GradAbsB(), expected_grad_abs, rtol=1e-13, atol=1e-13 * np.abs(dBz_dz).max()
        )
        np.testing.assert_allclose(
            field.GradAbsB_cyl(), expected_grad_abs, rtol=1e-13, atol=1e-13 * np.abs(dBz_dz).max()
        )
        np.testing.assert_allclose(
            field.get_points_cyl()[:, 1],
            np.fmod(phi_vals, 2.0 * np.pi),
            rtol=0,
            atol=1e-15,
        )

        # Pure kernel matches object wrapper and zero-current unit derivative still gives unit-current B.
        B_pure = biot_savart_B(
            field.get_points_cart(),
            curve.gamma()[None, ...],
            curve.gammadash()[None, ...],
            np.array([current]),
        )
        np.testing.assert_allclose(B_pure, expected_cart, rtol=1e-14, atol=1e-14 * analytic_Bz.max())
        zero_curr_field = JaxBiotSavart([Coil(curve, Current(0.0))]).set_points_cyl(points_cyl)
        np.testing.assert_allclose(
            zero_curr_field.dB_by_dcoilcurrents()[0],
            expected_cart / current,
            rtol=1e-14,
            atol=1e-14 * analytic_Bz.max() / current,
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
        jax_curve = JaxCurveXYZFourier(40, 2, dofs=curves[0].dofs)
        first, second, zero_curr = Current(1e5), Current(-3e4), Current(0.0)
        mixed = [
            Coil(CurvePerturbed(curves[0], sample), first),
            Coil(jax_curve, Current(2e4)),
            Coil(CurveFilament(FramedCurveCentroid(curves[1], rotation), 0.01, 0.02), CurrentSum(first, ScaledCurrent(second, -1.0))),
            Coil(CurvePerturbed(CurveFilament(FramedCurveFrenet(curves[1], rotation), -0.01, 0.02), sample), ScaledCurrent(second, -2.0)),
            Coil(symmetric, Current(3e4)),
            Coil(planar, Current(-2e4)),
            Coil(rz, Current(1e4)),
            Coil(CurveHelical(40, 1, 5, 2, 1.0, 0.45), Current(5e3)),
            Coil(curves[0], zero_curr),
        ]

        # Exercise mixed nquad > 64, > 64 coils in one group (coil tiling), and points > 1024 (point tiling).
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
                    actual_derivs = getattr(field, deriv_method)()
                    expected_derivs = getattr(native, deriv_method)()
                    self.assertEqual(len(actual_derivs), len(expected_derivs))
                    for actual_i, expected_i in zip(actual_derivs, expected_derivs):
                        np.testing.assert_allclose(
                            actual_i, expected_i, rtol=1e-11, atol=1e-12 * np.abs(expected_i).max(initial=0.0)
                        )
                if len(pts_cyl) <= 200 or name == "zero coils":
                    hess_native, hess_field = native, field
                else:
                    # > 128 points still triggers multi-chunk Hessian tiling cleanly without 70x1100 overhead.
                    hess_native = BiotSavart(coils).set_points_cyl(pts_cyl[:200])
                    hess_field = JaxBiotSavart(coils).set_points_cyl(pts_cyl[:200])
                for method_name in ("d2B_by_dXdX", "d2A_by_dXdX"):
                    expected = getattr(hess_native, method_name)()
                    actual = getattr(hess_field, method_name)()
                    np.testing.assert_allclose(
                        actual, expected, rtol=1e-10, atol=1e-12 * np.abs(expected).max(initial=0.0)
                    )
                for deriv_method in ("d3B_by_dXdXdcoilcurrents", "d3A_by_dXdXdcoilcurrents"):
                    actual_hess_derivs = getattr(hess_field, deriv_method)()
                    expected_hess_derivs = getattr(hess_native, deriv_method)()
                    self.assertEqual(len(actual_hess_derivs), len(expected_hess_derivs))
                    for actual_i, expected_i in zip(actual_hess_derivs, expected_hess_derivs):
                        np.testing.assert_allclose(
                            actual_i, expected_i, rtol=1e-10, atol=1e-12 * np.abs(expected_i).max(initial=0.0)
                        )

        # Native C++ MagneticField rejects 0-point arrays; verify JaxBiotSavart preserves shapes cleanly.
        empty_pts_field = JaxBiotSavart(self.coils).set_points(np.zeros((0, 3)))
        self.assertEqual(empty_pts_field.B().shape, (0, 3))
        self.assertEqual(empty_pts_field.A().shape, (0, 3))
        self.assertEqual(empty_pts_field.d2B_by_dXdX().shape, (0, 3, 3, 3))
        self.assertEqual(empty_pts_field.d2A_by_dXdX().shape, (0, 3, 3, 3))
        self.assertEqual(empty_pts_field.AbsB().shape, (0, 1))
        self.assertEqual(empty_pts_field.GradAbsB().shape, (0, 3))
        self.assertEqual(empty_pts_field.B_cyl().shape, (0, 3))
        self.assertEqual(empty_pts_field.A_cyl().shape, (0, 3))
        self.assertEqual(empty_pts_field.GradAbsB_cyl().shape, (0, 3))
        self.assertEqual([a.shape for a in empty_pts_field.dB_by_dcoilcurrents()], [(0, 3)] * len(self.coils))
        self.assertEqual(hessian_point_chunk_size(1024), 128)
        self.assertEqual(hessian_point_chunk_size(4), 1)
        self.assertEqual(hessian_point_chunk_size(0), 0)

    def test_field_follows_changes_and_copy(self):
        """Field and its shallow copy invalidate caches on point, DOF, fixed-DOF, and current updates."""
        sample = PerturbationSample(
            GaussianSampler(self.curves[0].quadpoints, 1e-2, 0.2, n_derivs=1),
            randomgen=np.random.default_rng(3),
        )
        perturbed = CurvePerturbed(self.curves[0], sample)
        coils = coils_via_symmetries([perturbed, self.curves[1]], self.currents, 3, True)
        field = JaxBiotSavart(coils).set_points(self.points)
        copied = copy.copy(field)
        # Empty coils deepcopy cleanly; native C++ Coil objects are not picklable.
        deep_empty = copy.deepcopy(JaxBiotSavart([], device="cpu").set_points(self.points))
        self.assertEqual(deep_empty.B().shape, (len(self.points), 3))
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
                    native = BiotSavart(coils).set_points(f.get_points_cart())
                    np.testing.assert_allclose(f.B(), native.B(), rtol=1e-12, atol=1e-14)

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

        # Pure kernel and set_points_cyl also snapshot aligned NumPy inputs safely.
        pts_buf = _make_aligned_buffer(self.points.shape)
        pts_buf[:] = self.points
        g_buf = _make_aligned_buffer((1, 40, 3))
        g_buf[0] = self.curves[0].gamma()
        gd_buf = _make_aligned_buffer((1, 40, 3))
        gd_buf[0] = self.curves[0].gammadash()
        i_buf = _make_aligned_buffer((1,))
        i_buf[0] = 1e5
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
        """Unsupported native field arithmetic raises TypeError; device/typed-transfer validation works."""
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

        idx = to_device_i32([0, 1, 2], device="cpu")
        mask = to_device_bool([True, False, True], device="cpu")
        val = to_device_f64([1.0, 2.0], device="cpu")
        self.assertEqual(idx.dtype, jnp.int32)
        self.assertEqual(mask.dtype, jnp.bool_)
        self.assertEqual(val.dtype, jnp.float64)
        self.assertEqual(group_coil_data([], [], []), [])

        fake_config = mock.Mock()
        fake_config.values = {"jax_enable_x64": False}
        with mock.patch.object(simsopt.jax._device.jax, "config", fake_config):
            with self.assertRaises(RuntimeError):
                ensure_x64()

    def test_fresh_process_isolation_and_standalone_x64(self):
        """Importing core simsopt stays isolated; standalone simsopt.jax enables float64 without simsopt.geo or field."""
        self.assertIs(FieldJaxBiotSavart, JaxBiotSavart)
        env = os.environ.copy()
        env["JAX_PLATFORMS"] = "cpu"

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
        self.assertFalse(iso["has_jax_pkg"])
        self.assertFalse(iso["has_geo"])
        self.assertFalse(iso["has_mpi"])
        self.assertFalse(iso["x64"])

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
        self.assertFalse(standalone["has_geo"])
        self.assertFalse(standalone["has_field"])
        self.assertFalse(standalone["has_mpi"])
        self.assertEqual(standalone["dtype"], "float64")
        expected_bz = 4e-7 * np.pi * 1e5 * 1.0**2 / (2.0 * (1.0 + 0.25) ** 1.5)
        np.testing.assert_allclose(standalone["bz"], expected_bz, rtol=1e-13)

        # Missing GPU backend raises RuntimeError explicitly on CPU-only JAX.
        cpu_env = os.environ.copy()
        cpu_env["JAX_PLATFORMS"] = "cpu"
        gpu_err_proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "from simsopt.jax import resolve_device; resolve_device('gpu')",
            ],
            env=cpu_env,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(gpu_err_proc.returncode, 0)
        self.assertIn("RuntimeError", gpu_err_proc.stderr)

    def test_imports_do_not_initialize_xla_with_invalid_platform(self):
        """Fresh simsopt.field and simsopt.jax imports succeed under JAX_PLATFORM_NAME=tpu without initializing XLA."""
        env = os.environ.copy()
        env.pop("JAX_PLATFORMS", None)
        env["JAX_PLATFORM_NAME"] = "tpu"
        script = (
            "import json, sys; "
            "sys.modules['desc'] = None; "
            "import simsopt.{module}; "
            "from jax._src import xla_bridge; "
            "fn = getattr(xla_bridge, 'backends_are_initialized', None); "
            "initialized = fn() if callable(fn) else bool(getattr(xla_bridge, '_backends', ())); "
            "print(json.dumps({{'initialized': bool(initialized)}}))"
        )
        for module in ("field", "jax"):
            with self.subTest(module=module):
                proc = subprocess.run(
                    [sys.executable, "-c", script.format(module=module)],
                    env=env,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                result = json.loads(proc.stdout.strip().splitlines()[-1])
                self.assertFalse(result["initialized"])

    def test_on_device_kernels_do_not_transfer_host_data(self):
        """On-device kernels and transfers run under transfer_guard('disallow') without host-to-device copies."""
        device = resolve_device("cpu")
        gamma = self.curves[0].gamma()[None, ...]
        gammadash = self.curves[0].gammadash()[None, ...]
        current = np.array([1e5])
        expected_b = biot_savart_B(self.points, gamma, gammadash, current)
        expected_pair = biot_savart_B_and_dB(self.points, gamma, gammadash, current)
        points = jax.device_put(self.points, device)
        g = jax.device_put(gamma, device)
        gd = jax.device_put(gammadash, device)
        curr = jax.device_put(current, device)
        with jax.transfer_guard("disallow"):
            placed = to_device_f64(points, device=device)
            actual_b = biot_savart_B(points, g, gd, curr)
            actual_pair = biot_savart_B_and_dB(points, g, gd, curr)
        np.testing.assert_array_equal(placed, self.points)
        np.testing.assert_allclose(actual_b, expected_b, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(actual_pair[0], expected_pair[0], rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(actual_pair[1], expected_pair[1], rtol=1e-13, atol=1e-14)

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

        def fun(p):
            return p.values * 2.0

        compiled = jit(fun)
        aligned[:] = np.arange(4096.0)
        result = compiled(params)
        aligned[:] = -2.0
        np.testing.assert_array_equal(result, 2.0 * np.arange(4096.0))

        aligned[:] = np.arange(4096.0)
        static_result = jit(lambda p, scale: p.values * scale, static_argnums=1)(params, 3)
        np.testing.assert_array_equal(static_result, 3.0 * np.arange(4096.0))

        opaque = _OpaqueParams(np.ones(4))
        self.assertIs(_copy_numpy_leaves(opaque), opaque)
        self.assertIs(_copy_numpy_leaves(None), None)
        self.assertEqual(_copy_numpy_leaves(7), 7)

        sub_buf = _make_aligned_buffer((16,))
        sub_buf[:] = np.arange(16.0)
        sub_params = _RegisteredFloatParams(1.5, sub_buf)
        sub_copied = _copy_numpy_leaves(sub_params)
        self.assertIsNot(sub_copied.buf, sub_buf)
        sub_buf[:] = -5.0
        np.testing.assert_array_equal(sub_copied.buf, np.arange(16.0))

        with self.assertRaises(OverflowError):
            to_device_i32([2**31])

    def test_device_context_shared_and_device_aware(self):
        """_device_context is shared by _device and biotsavart and handles devices, arrays, and fallbacks."""
        device = resolve_device("cpu")
        self.assertIs(simsopt.jax.biotsavart._device_context, _device_context)
        with _device_context(device):
            pass
        with _device_context(jax.device_put(self.points, device)):
            pass
        for fallback in (None, object(), np.zeros(3)):
            with self.subTest(fallback=type(fallback).__name__):
                with _device_context(fallback):
                    pass

    def test_jacobian_div_curl_free_and_spatial_taylor(self):
        """dB/dX is traceless (div B = 0), symmetric (curl B = 0), matches B_and_dB, and passes spatial Taylor test."""
        field = JaxBiotSavart(self.coils).set_points(self.points)
        B, dB = field.B_and_dB()
        dB_ad = field.dB_by_dX()
        np.testing.assert_allclose(B, field.B(), rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(dB, dB_ad, rtol=1e-13, atol=1e-13 * np.abs(dB_ad).max())
        np.testing.assert_allclose(np.trace(dB, axis1=1, axis2=2), 0.0, atol=1e-13 * np.abs(dB).max())
        np.testing.assert_allclose(dB, np.swapaxes(dB, 1, 2), atol=1e-13 * np.abs(dB).max())

        # Pure dB kernel matches object wrapper.
        g = self.curves[0].gamma()[None, ...]
        gd = self.curves[0].gammadash()[None, ...]
        curr = np.array([1e5])
        np.testing.assert_allclose(
            biot_savart_dB_by_dX(self.points, g, gd, curr),
            biot_savart_B_and_dB(self.points, g, gd, curr)[1],
            rtol=1e-13,
            atol=1e-13,
        )

        # Second-order central differences in x verify dB[p, j, l] = dB_l / dx_j.
        direction = np.array([0.3, -0.5, 0.2])
        slope = np.einsum("pjl,j->pl", np.asarray(dB), direction)
        err = np.inf
        for eps in 0.5 ** np.arange(5, 11):
            b_plus = np.asarray(field.set_points(self.points + eps * direction).B())
            b_minus = np.asarray(field.set_points(self.points - eps * direction).B())
            new_err = float(np.max(np.abs((b_plus - b_minus) / (2.0 * eps) - slope)))
            self.assertLess(new_err, 0.3 * err)
            err = new_err

    def test_vjp_two_slot_taylor_and_native_parity(self):
        """B_vjp and both separate slots of B_and_dB_vjp pass 2nd-order Taylor tests and match native."""
        rng = np.random.default_rng(7)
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

        # Check native parity including fixed DOFs via full partial dict.
        jax_b_vjp = field.B_vjp(v)
        nat_b_vjp = native.B_vjp(v)
        np.testing.assert_allclose(jax_b_vjp(field), nat_b_vjp(native), rtol=1e-11, atol=1e-13)
        np.testing.assert_allclose(jax_b_vjp(c_fourier, as_derivative=True).data[c_fourier],
                                   nat_b_vjp(c_fourier, as_derivative=True).data[c_fourier], rtol=1e-11)

        jax_pair = field.B_and_dB_vjp(v, vgrad)
        nat_pair = native.B_and_dB_vjp(v, vgrad)
        for slot in (0, 1):
            np.testing.assert_allclose(jax_pair[slot](field), nat_pair[slot](native), rtol=1e-10, atol=1e-12)

        # Verify the two slots are never summed: perturbing vgrad leaves slot 0 unchanged and vice versa.
        pair_other_vg = field.B_and_dB_vjp(v, 3.0 * vgrad + 1.0)
        pair_other_v = field.B_and_dB_vjp(-2.0 * v + 1.0, vgrad)
        np.testing.assert_array_equal(jax_pair[0](field), pair_other_vg[0](field))
        np.testing.assert_array_equal(jax_pair[1](field), pair_other_v[1](field))

        # Second-order central-difference Taylor convergence on B_vjp and both slots of B_and_dB_vjp.
        x0 = field.x.copy()
        h = 1e-2 * rng.uniform(-1.0, 1.0, x0.size) * np.maximum(np.abs(x0), 1.0)
        cases = {
            "B_vjp": (lambda: float(jnp.sum(v * field.B())), jax_b_vjp(field) @ h),
            "B_and_dB_vjp[0]": (lambda: float(jnp.sum(v * field.B())), jax_pair[0](field) @ h),
            "B_and_dB_vjp[1]": (lambda: float(jnp.sum(vgrad * field.dB_by_dX())), jax_pair[1](field) @ h),
        }
        for name, (eval_j, slope) in cases.items():
            with self.subTest(vjp=name):
                err = np.inf
                for eps in 0.5 ** np.arange(6):
                    field.x = x0 + eps * h
                    j_plus = eval_j()
                    field.x = x0 - eps * h
                    new_err = abs((j_plus - eval_j()) / (2.0 * eps) - slope)
                    self.assertLess(new_err, 0.3 * err)
                    err = new_err
                field.x = x0

        # Pure VJP kernels pass two-slot independence and central-difference check.
        g = np.stack([c_fourier.gamma(), c_jax.gamma()])
        gd = np.stack([c_fourier.gammadash(), c_jax.gammadash()])
        curr = np.array([1.2e5, -6e4])
        dg_b, dgd_b, dc_b = biot_savart_B_vjp(self.points, v, g, gd, curr)
        slot0, slot1 = biot_savart_B_and_dB_vjp(self.points, v, vgrad, g, gd, curr)
        np.testing.assert_allclose(slot0[0], dg_b, rtol=1e-14)
        np.testing.assert_allclose(slot0[1], dgd_b, rtol=1e-14)
        np.testing.assert_allclose(slot0[2], dc_b, rtol=1e-14)
        step_i = 1e3
        dc_fd = (
            float(jnp.sum(vgrad * biot_savart_dB_by_dX(self.points, g, gd, curr + step_i * np.array([1.0, 0.0]))))
            - float(jnp.sum(vgrad * biot_savart_dB_by_dX(self.points, g, gd, curr - step_i * np.array([1.0, 0.0]))))
        ) / (2.0 * step_i)
        np.testing.assert_allclose(slot1[2][0], dc_fd, rtol=1e-12)

        # Zero coils returns empty Derivative objects (compatible with Derivative addition).
        empty_field = JaxBiotSavart([]).set_points(self.points)
        empty_vjp = empty_field.B_vjp(v)
        self.assertEqual(dict(empty_vjp.data), {})
        self.assertEqual(empty_vjp(empty_field, as_derivative=True).data, {})
        np.testing.assert_array_equal((empty_vjp + jax_b_vjp)(field), jax_b_vjp(field))
        empty_pair = empty_field.B_and_dB_vjp(v, vgrad)
        self.assertEqual(dict(empty_pair[0].data), {})
        self.assertEqual(dict(empty_pair[1].data), {})

        # All-fixed coils return float64 np.zeros(0) via 0a's Derivative.__call__ fix.
        fixed_curve = CurveXYZFourier(16, 1)
        fixed_curve.set("xc(1)", 1.0)
        fixed_curve.set("ys(1)", 1.0)
        fixed_field = JaxBiotSavart([Coil(fixed_curve, Current(1.2e5))]).set_points(self.points)
        fixed_field.fix_all()
        for grad in (
            fixed_field.B_vjp(v)(fixed_field),
            *(slot(fixed_field) for slot in fixed_field.B_and_dB_vjp(v, vgrad)),
        ):
            np.testing.assert_array_equal(grad, np.zeros(0))
            self.assertEqual(grad.dtype, np.float64)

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
            ("A_vjp", _get_vjp_kernel(_Integrand.A, _DiffMode.VALUE), (pts, v, g, gd, curr)),
            ("dA_by_dX_vjp", _get_vjp_kernel(_Integrand.A, _DiffMode.JACOBIAN), (pts, vg, g, gd, curr)),
        ):
            with self.subTest(kernel=name):
                hlo_lines = lowered_fn.lower(*args).as_text().splitlines()
                dot_lines = [i for i, line in enumerate(hlo_lines) if "stablehlo.dot_general" in line]
                self.assertTrue(dot_lines, f"{name} emitted no stablehlo.dot_general")
                if "vjp" not in name:
                    # Forward kernels must contract currents (tensor<5xf64>) before any concatenate.
                    curr_dots = [
                        i for i in dot_lines if "tensor<5xf64>" in hlo_lines[i]
                    ]
                    cat_lines = [i for i, line in enumerate(hlo_lines) if "stablehlo.concatenate" in line]
                    self.assertTrue(curr_dots, f"{name} has no current contraction dot_general")
                    if cat_lines:
                        self.assertLess(max(curr_dots), min(cat_lines))
                # No quadrature-axis reduction may carry a trailing length-3 component dimension.
                bad_reduces = [
                    line for line in hlo_lines
                    if "stablehlo.reduce" in line and "x3xf64>" in line and "across dimensions = [1]" in line
                ]
                self.assertEqual(bad_reduces, [])

    def test_vector_potential_curl_and_hessian_invariants(self):
        """curl(A) = B, d2B/dXdX and d2A/dXdX are symmetric in spatial derivatives, and spatial Taylor tests converge."""
        field = JaxBiotSavart(self.coils).set_points(self.points)
        B = np.asarray(field.B())
        dA = np.asarray(field.dA_by_dX())
        d2A = np.asarray(field.d2A_by_dXdX())
        d2B = np.asarray(field.d2B_by_dXdX())
        curl_A = np.column_stack((dA[:, 1, 2] - dA[:, 2, 1], dA[:, 2, 0] - dA[:, 0, 2], dA[:, 0, 1] - dA[:, 1, 0]))
        np.testing.assert_allclose(curl_A, B, rtol=1e-13, atol=1e-13 * np.abs(B).max())
        np.testing.assert_allclose(d2B, np.swapaxes(d2B, 1, 2), atol=1e-13 * np.abs(d2B).max())
        np.testing.assert_allclose(d2A, np.swapaxes(d2A, 1, 2), atol=1e-13 * np.abs(d2A).max())

        # Pure A / dA / d2A / d2B kernels match the wrapper on a single coil.
        g = self.curves[0].gamma()[None, ...]
        gd = self.curves[0].gammadash()[None, ...]
        curr = np.array([1e5])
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
        taylor_cases = {
            "dA_by_dX": (lambda: np.asarray(field.A()), np.einsum("pjl,j->pl", dA, direction)),
            "d2A_by_dXdX": (lambda: np.asarray(field.dA_by_dX()), np.einsum("pijl,i->pjl", d2A, direction)),
            "d2B_by_dXdX": (lambda: np.asarray(field.dB_by_dX()), np.einsum("pijl,i->pjl", d2B, direction)),
            "GradAbsB": (lambda: np.asarray(field.AbsB())[:, 0], np.einsum("pj,j->p", np.asarray(field.GradAbsB()), direction)),
        }
        for name, (eval_fn, slope) in taylor_cases.items():
            with self.subTest(spatial_deriv=name):
                err = np.inf
                for eps in 0.5 ** np.arange(5, 11):
                    field.set_points(self.points + eps * direction)
                    val_plus = eval_fn()
                    field.set_points(self.points - eps * direction)
                    val_minus = eval_fn()
                    new_err = float(np.max(np.abs((val_plus - val_minus) / (2.0 * eps) - slope)))
                    self.assertLess(new_err, 0.3 * err)
                    err = new_err

    def test_vector_potential_vjps_two_slot_taylor_and_native_parity(self):
        """A_vjp and both separate slots of A_and_dA_vjp pass 2nd-order Taylor tests and match native."""
        rng = np.random.default_rng(11)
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

        jax_a_vjp = field.A_vjp(v)
        nat_a_vjp = native.A_vjp(v)
        np.testing.assert_allclose(jax_a_vjp(field), nat_a_vjp(native), rtol=1e-11, atol=1e-13)
        np.testing.assert_allclose(
            jax_a_vjp(c_fourier, as_derivative=True).data[c_fourier],
            nat_a_vjp(c_fourier, as_derivative=True).data[c_fourier],
            rtol=1e-11,
        )

        jax_pair = field.A_and_dA_vjp(v, vgrad)
        nat_pair = native.A_and_dA_vjp(v, vgrad)
        for slot in (0, 1):
            np.testing.assert_allclose(jax_pair[slot](field), nat_pair[slot](native), rtol=1e-10, atol=1e-12)

        # Two slots are never summed.
        np.testing.assert_array_equal(field.A_and_dA_vjp(v, 3.0 * vgrad + 1.0)[0](field), jax_pair[0](field))
        np.testing.assert_array_equal(field.A_and_dA_vjp(-2.0 * v + 1.0, vgrad)[1](field), jax_pair[1](field))

        x0 = field.x.copy()
        h = 1e-2 * rng.uniform(-1.0, 1.0, x0.size) * np.maximum(np.abs(x0), 1.0)
        cases = {
            "A_vjp": (lambda: float(jnp.sum(v * field.A())), jax_a_vjp(field) @ h),
            "A_and_dA_vjp[0]": (lambda: float(jnp.sum(v * field.A())), jax_pair[0](field) @ h),
            "A_and_dA_vjp[1]": (lambda: float(jnp.sum(vgrad * field.dA_by_dX())), jax_pair[1](field) @ h),
        }
        for name, (eval_j, slope) in cases.items():
            with self.subTest(vjp=name):
                err = np.inf
                for eps in 0.5 ** np.arange(6):
                    field.x = x0 + eps * h
                    j_plus = eval_j()
                    field.x = x0 - eps * h
                    new_err = abs((j_plus - eval_j()) / (2.0 * eps) - slope)
                    self.assertLess(new_err, 0.3 * err)
                    err = new_err
                field.x = x0

        empty_field = JaxBiotSavart([]).set_points(self.points)
        self.assertEqual(dict(empty_field.A_vjp(v).data), {})
        empty_pair = empty_field.A_and_dA_vjp(v, vgrad)
        self.assertEqual(dict(empty_pair[0].data), {})
        self.assertEqual(dict(empty_pair[1].data), {})

        # All-fixed coils return float64 np.zeros(0) via 0a's Derivative.__call__ fix.
        fixed_curve = CurveXYZFourier(16, 1)
        fixed_curve.set("xc(1)", 1.0)
        fixed_curve.set("ys(1)", 1.0)
        fixed_field = JaxBiotSavart([Coil(fixed_curve, Current(1.2e5))]).set_points(self.points)
        fixed_field.fix_all()
        for grad in (
            fixed_field.A_vjp(v)(fixed_field),
            *(slot(fixed_field) for slot in fixed_field.A_and_dA_vjp(v, vgrad)),
        ):
            np.testing.assert_array_equal(grad, np.zeros(0))
            self.assertEqual(grad.dtype, np.float64)


if __name__ == "__main__":
    unittest.main()
