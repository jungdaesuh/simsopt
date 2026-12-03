"""Physics-first unittest suite for simsopt.jax.biotsavart kernels and device handling."""

from dataclasses import dataclass
import json
import os
import subprocess
import sys
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import sympy as sp

from simsopt.field import BiotSavart, Coil, Current
from simsopt.geo import CurveXYZFourier, create_equally_spaced_curves
import simsopt.jax
from simsopt.jax import biot_savart_B, ensure_x64, group_coil_data, resolve_device
from simsopt.jax._device import (
    _copy_numpy_leaves,
    _device_context,
    jit,
    to_device_bool,
    to_device_f64,
    to_device_i32,
)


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


class BiotSavartKernelTests(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(0)
        self.curves = create_equally_spaced_curves(
            2, 3, stellsym=True, R0=1.0, R1=0.4, order=2, numquadpoints=40
        )
        for curve in self.curves:
            curve.x = curve.x + 0.02 * rng.standard_normal(curve.x.size)
        self.points_cyl = np.column_stack(
            (rng.uniform(0.9, 1.1, 7), rng.uniform(-7.0, 7.0, 7), rng.uniform(-0.1, 0.1, 7))
        )
        r, phi, z = self.points_cyl.T
        self.points = np.column_stack((r * np.cos(phi), r * np.sin(phi), z))

    def test_circular_loop_on_axis_analytic(self):
        """Circular loop on-axis B_z matches closed-form Biot-Savart and SymPy integral."""
        radius, current = 1.3, 2e5
        curve = CurveXYZFourier(64, 1)
        curve.set("xc(1)", radius)
        curve.set("ys(1)", radius)
        z_vals = np.array([-2.0, -0.4, 0.0, 0.25, 3.0])
        points = np.column_stack((np.zeros_like(z_vals), np.zeros_like(z_vals), z_vals))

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
        B_pure = biot_savart_B(
            points,
            curve.gamma()[None, ...],
            curve.gammadash()[None, ...],
            np.array([current]),
        )
        np.testing.assert_allclose(B_pure, expected_cart, rtol=1e-14, atol=1e-14 * analytic_Bz.max())

    def test_group_coil_data_mixed_nquad_and_tiling_matches_native(self):
        """group_coil_data batches mixed quadrature counts and chunked biot_savart_B matches native."""
        rng = np.random.default_rng(7)
        coils = []
        for idx, nq in enumerate((12, 32, 12, 70)):
            curve = CurveXYZFourier(nq, 2)
            curve.set("xc(0)", 1.0 + 0.1 * idx)
            curve.set("xc(1)", 0.3)
            curve.set("ys(1)", 0.3)
            curve.set("zs(2)", 0.05)
            coils.append(Coil(curve, Current((-1) ** idx * (1e4 + 5e3 * idx))))

        groups = group_coil_data(
            [c.curve.gamma() for c in coils],
            [c.curve.gammadash() for c in coils],
            [c.current.get_value() for c in coils],
        )
        self.assertEqual([indices for _, _, _, indices in groups], [[0, 2], [1], [3]])
        self.assertEqual(group_coil_data([], [], []), [])
        with self.assertRaises(ValueError):
            group_coil_data([coils[0].curve.gamma()], [], [])

        pts = rng.uniform(-0.3, 0.3, size=(5, 3))
        native = BiotSavart(coils).set_points(pts).B()
        B_jax = np.zeros_like(native)
        for gammas, gammadashs, currents, _ in groups:
            B_jax += np.asarray(biot_savart_B(pts, gammas, gammadashs, currents))
        np.testing.assert_allclose(B_jax, native, rtol=1e-13, atol=1e-14)

        # Exercise multi-chunk paths (points, coils, quadrature blocks) against native.
        big_pts = rng.uniform(-0.2, 0.2, size=(1027, 3))
        with mock.patch.object(simsopt.jax.biotsavart, "COIL_CHUNK_SIZE", 1), mock.patch.object(
            simsopt.jax.biotsavart, "QUADRATURE_BLOCK_SIZE", 16
        ), mock.patch.object(simsopt.jax.biotsavart, "POINT_CHUNK_SIZE", 256):
            B_chunked = np.zeros((1027, 3), dtype=np.float64)
            for gammas, gammadashs, currents, _ in groups:
                B_chunked += np.asarray(biot_savart_B(big_pts, gammas, gammadashs, currents))
        np.testing.assert_allclose(
            B_chunked, BiotSavart(coils).set_points(big_pts).B(), rtol=1e-13, atol=1e-14
        )

    def test_device_validation_and_typed_transfers(self):
        """Device validation, typed transfers, and ensure_x64 guard behave as expected."""
        for bad in ("tpu", "invalid", 123):
            with self.subTest(bad_device=bad), self.assertRaises(ValueError):
                resolve_device(bad)

        idx = to_device_i32([0, 1, 2], device="cpu")
        mask = to_device_bool([True, False, True], device="cpu")
        val = to_device_f64([1.0, 2.0], device="cpu")
        self.assertEqual(idx.dtype, jnp.int32)
        self.assertEqual(mask.dtype, jnp.bool_)
        self.assertEqual(val.dtype, jnp.float64)

        fake_config = mock.Mock()
        fake_config.values = {"jax_enable_x64": False}
        with mock.patch.object(simsopt.jax._device.jax, "config", fake_config):
            with self.assertRaises(RuntimeError):
                ensure_x64()

    def test_fresh_process_isolation_and_standalone_x64(self):
        """Importing core simsopt stays isolated; standalone simsopt.jax enables float64 without simsopt.geo or field."""
        env = os.environ.copy()
        env.setdefault("JAX_PLATFORMS", "cpu")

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
        """Fresh simsopt.jax import succeeds under JAX_PLATFORM_NAME=tpu without initializing XLA."""
        env = os.environ.copy()
        env.pop("JAX_PLATFORMS", None)
        env["JAX_PLATFORM_NAME"] = "tpu"
        script = (
            "import json, sys; "
            "sys.modules['desc'] = None; "
            "import simsopt.jax; "
            "from jax._src import xla_bridge; "
            "fn = getattr(xla_bridge, 'backends_are_initialized', None); "
            "initialized = fn() if callable(fn) else bool(getattr(xla_bridge, '_backends', ())); "
            "print(json.dumps({'initialized': bool(initialized)}))"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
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
        points = jax.device_put(self.points, device)
        g = jax.device_put(gamma, device)
        gd = jax.device_put(gammadash, device)
        curr = jax.device_put(current, device)
        with jax.transfer_guard("disallow"):
            placed = to_device_f64(points, device=device)
            actual_b = biot_savart_B(points, g, gd, curr)
        np.testing.assert_array_equal(placed, self.points)
        np.testing.assert_allclose(actual_b, expected_b, rtol=1e-13, atol=1e-14)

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


if __name__ == "__main__":
    unittest.main()
