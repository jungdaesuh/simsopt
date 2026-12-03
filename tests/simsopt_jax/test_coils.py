"""Physics and regression tests for ``simsopt.jax.coils``."""

from __future__ import annotations

import gc
import os
import subprocess
import sys
import textwrap
import unittest

import jax
import jax.numpy as jnp
import numpy as np

import simsoptpp as sopp
from simsopt._core.optimizable import Optimizable
from simsopt.configs import get_data
from simsopt.field.biotsavart import BiotSavart
from simsopt.field.coil import (
    Coil,
    Current,
    CurrentBase,
    CurrentSum,
    ScaledCurrent,
    coils_via_symmetries,
)
from simsopt.geo.curve import RotatedCurve
from simsopt.geo.curvehelical import CurveHelical
from simsopt.geo.curveperturbed import (
    CurvePerturbed,
    GaussianSampler,
    PerturbationSample,
)
from simsopt.geo.curverzfourier import CurveRZFourier
from simsopt.geo.curvexyzfourier import CurveXYZFourier, JaxCurveXYZFourier
from simsopt.jax._device import _copy_numpy_leaves
from simsopt.jax.coils import (
    CoilModel,
    CoilParams,
    biot_savart_B_coils,
    eval_coil_group,
    eval_coils,
    eval_coils_in_order,
    get_coils,
    put_coils,
)


class _DummyUnsupportedCurrent(sopp.CurrentBase, CurrentBase):
    """Minimal unsupported CurrentBase subclass to verify explicit rejection."""

    def __init__(self) -> None:
        sopp.CurrentBase.__init__(self)
        CurrentBase.__init__(self)

    def get_value(self) -> float:
        return 1.0


def _make_fourier_curve(
    quadpoints: int | np.ndarray,
    order: int,
    seed: int = 0,
    cls: type = CurveXYZFourier,
    dofs=None,
) -> CurveXYZFourier | JaxCurveXYZFourier:
    curve = cls(quadpoints, order, dofs=dofs)
    if dofs is None:
        rng = np.random.default_rng(seed)
        coeffs = np.zeros(3 * (2 * order + 1), dtype=np.float64)
        if order >= 1:
            # Non-circular 3D loop around R ~ 0.8 m with modest helical shaping.
            stride = 2 * order + 1
            coeffs[0] = 0.2 * rng.normal()
            coeffs[2] = 0.8 + 0.05 * rng.normal()
            coeffs[stride + 1] = 0.8 + 0.05 * rng.normal()
            coeffs[2 * stride + 1] = 0.35 + 0.05 * rng.normal()
            coeffs += 0.03 * rng.normal(size=coeffs.shape)
        else:
            coeffs[:] = rng.normal(size=coeffs.shape)
        curve.x = coeffs
    return curve


def _points_away_from_coils(
    coils: list[Coil], seed: int = 7, n_points: int = 11
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    points = rng.uniform(-0.35, 0.35, size=(n_points, 3))
    for coil in coils:
        gamma = coil.curve.gamma()
        min_dist = np.linalg.norm(points[:, None, :] - gamma[None, :, :], axis=-1).min()
        if min_dist < 0.05:
            points = points + np.array([0.0, 0.0, 0.25])
    return points


def _current_free_indices(coils: list[Coil]) -> list[int]:
    root = Optimizable(depends_on=list(coils))
    indices: list[int] = []
    for opt in root.unique_dof_lineage:
        if isinstance(opt, Current) and int(opt.local_dof_size) > 0:
            start, stop = root.dof_indices[opt]
            indices.extend(range(start, stop))
    for parent in dict.fromkeys(root.parents):
        parent._remove_child(root)
    return indices


def _live_child_counts(coils: list[Coil]) -> list[int]:
    nodes = list(
        {id(obj): obj for coil in coils for obj in [coil] + coil.ancestors}.values()
    )
    return [sum(ref() is not None for ref in node._children) for node in nodes]


def _snapshot_root_x(coils: list[Coil]) -> np.ndarray:
    root = Optimizable(depends_on=list(coils))
    try:
        return np.array(root.x, copy=True)
    finally:
        for parent in dict.fromkeys(root.parents):
            parent._remove_child(root)


def _assert_get_coils_rejected_without_mutation(
    testcase: unittest.TestCase,
    model: CoilModel,
    params: CoilParams,
    target: list[Coil],
) -> None:
    before_x = _snapshot_root_x(target)
    before_children = _live_child_counts(target)
    with testcase.assertRaises(ValueError):
        get_coils(model, params, target)
    np.testing.assert_array_equal(_snapshot_root_x(target), before_x)
    testcase.assertEqual(_live_child_counts(target), before_children)


class TestCoilsPyTreeAndParity(unittest.TestCase):
    """Tests for geometry parity, DOF deduplication, and PyTree compatibility."""

    def test_ncsx_symmetries_flip_modes_parity(self) -> None:
        """NCSX coils built via symmetries match native curve derivatives up to 3rd order and B."""
        base_curves, base_currents, ma, nfp, _ = get_data(
            "ncsx", coil_order=8, points_per_period=6
        )
        points = np.asarray(ma.gamma()[:13], dtype=np.float64) + np.array(
            [0.05, -0.04, 0.03]
        )

        for stellsym in (False, True):
            with self.subTest(stellsym=stellsym):
                coils = coils_via_symmetries(base_curves, base_currents, nfp, stellsym)
                bs = BiotSavart(coils)
                bs.set_points(points)
                b_ref = bs.B()

                model, params = put_coils(coils, max_deriv_order=3)
                self.assertEqual(model.num_coils, len(coils))
                self.assertEqual(model.n_free_dofs, bs.dof_size)
                np.testing.assert_array_equal(np.asarray(params.free_dofs), bs.x)

                per_coil = eval_coils_in_order(model, params)
                self.assertEqual(len(per_coil), len(coils))
                for coil, (gam, gamd, cur, gamdd, gamddd) in zip(coils, per_coil):
                    np.testing.assert_allclose(
                        np.asarray(gam), coil.curve.gamma(), rtol=1e-13, atol=1e-14
                    )
                    np.testing.assert_allclose(
                        np.asarray(gamd),
                        coil.curve.gammadash(),
                        rtol=1e-13,
                        atol=1e-13,
                    )
                    np.testing.assert_allclose(
                        np.asarray(gamdd),
                        coil.curve.gammadashdash(),
                        rtol=1e-12,
                        atol=1e-11,
                    )
                    np.testing.assert_allclose(
                        np.asarray(gamddd),
                        coil.curve.gammadashdashdash(),
                        rtol=1e-11,
                        atol=1e-10,
                    )
                    self.assertAlmostEqual(
                        float(cur), float(coil.current.get_value()), places=10
                    )

                b_jax = np.asarray(biot_savart_B_coils(points, model, params))
                np.testing.assert_allclose(b_jax, b_ref, rtol=1e-13, atol=1e-14)

    def test_w7x_coils_via_symmetries_parity(self) -> None:
        """W7-X stellarator-symmetric coils match native Biot-Savart B."""
        base_curves, base_currents, ma, nfp, _ = get_data(
            "w7x", coil_order=12, points_per_period=2
        )
        coils = coils_via_symmetries(base_curves, base_currents, nfp, True)
        points = np.asarray(ma.gamma()[:9], dtype=np.float64) + np.array(
            [0.1, 0.05, -0.08]
        )
        bs = BiotSavart(coils)
        bs.set_points(points)

        model, params = put_coils(coils)
        b_jax = np.asarray(biot_savart_B_coils(points, model, params))
        np.testing.assert_allclose(b_jax, bs.B(), rtol=1e-13, atol=1e-14)

    def test_nested_rotated_and_jax_curves(self) -> None:
        """Nested RotatedCurve layers, JaxCurveXYZFourier, and ScaledCurrent match native Biot-Savart."""
        q = np.linspace(0.0, 1.0, 18, endpoint=False)
        c_cpp = _make_fourier_curve(q, order=3, seed=11, cls=CurveXYZFourier)
        c_jax = _make_fourier_curve(q, order=3, seed=12, cls=JaxCurveXYZFourier)
        rot_nested = RotatedCurve(RotatedCurve(c_cpp, 0.4, True), -0.25, False)
        rot_jax = RotatedCurve(c_jax, 0.7, True)

        coils = [
            Coil(c_cpp, Current(2.0e4)),
            Coil(rot_nested, Current(-1.5e4)),
            Coil(rot_jax, ScaledCurrent(Current(1.0e4), 2.5)),
        ]
        points = _points_away_from_coils(coils, seed=19)
        bs = BiotSavart(coils)
        bs.set_points(points)

        model, params = put_coils(coils, max_deriv_order=2)
        self.assertEqual(len(model.groups), 1)
        self.assertTrue(model.groups[0].shared_basis)

        for coil, (gam, gamd, cur, gamdd) in zip(
            coils, eval_coils_in_order(model, params)
        ):
            np.testing.assert_allclose(
                np.asarray(gam), coil.curve.gamma(), rtol=1e-13, atol=1e-14
            )
            np.testing.assert_allclose(
                np.asarray(gamd), coil.curve.gammadash(), rtol=1e-13, atol=1e-13
            )
            np.testing.assert_allclose(
                np.asarray(gamdd),
                coil.curve.gammadashdash(),
                rtol=1e-12,
                atol=1e-11,
            )
            self.assertAlmostEqual(
                float(cur), float(coil.current.get_value()), places=10
            )

        b_jax = np.asarray(biot_savart_B_coils(points, model, params))
        np.testing.assert_allclose(b_jax, bs.B(), rtol=1e-13, atol=1e-14)

    def test_shifted_quadpoints_and_distinct_orders_do_not_collide(self) -> None:
        """Coils with equal nquad but shifted quadpoints disable shared basis, and orders stay separate."""
        nquad = 16
        q_base = np.linspace(0.0, 1.0, nquad, endpoint=False)
        q_shift = q_base + 0.5 / nquad
        c0 = _make_fourier_curve(q_base, order=3, seed=21)
        c1 = _make_fourier_curve(q_shift, order=3, seed=22)
        c2 = _make_fourier_curve(q_base, order=4, seed=23)

        coils = [
            Coil(c0, Current(1.2e4)),
            Coil(c2, Current(0.9e4)),
            Coil(c1, Current(-1.1e4)),
        ]
        points = _points_away_from_coils(coils, seed=24)
        bs = BiotSavart(coils)
        bs.set_points(points)

        model, params = put_coils(coils)
        # (order=3, nquad=16) with shifted grids -> shared_basis=False;
        # (order=4, nquad=16) -> separate group with shared_basis=True.
        self.assertEqual(len(model.groups), 2)
        self.assertFalse(model.groups[0].shared_basis)
        self.assertEqual(model.groups[0].coil_indices, (0, 2))
        self.assertEqual(model.groups[0].basis.shape, (2, 7, nquad))
        self.assertTrue(model.groups[1].shared_basis)
        self.assertEqual(model.groups[1].coil_indices, (1,))
        self.assertEqual(model.groups[1].basis.shape, (9, nquad))

        per_coil = eval_coils_in_order(model, params)
        for coil, (gam, gamd, cur) in zip(coils, per_coil):
            np.testing.assert_allclose(
                np.asarray(gam), coil.curve.gamma(), rtol=1e-13, atol=1e-14
            )
            np.testing.assert_allclose(
                np.asarray(gamd), coil.curve.gammadash(), rtol=1e-13, atol=1e-13
            )
            self.assertAlmostEqual(
                float(cur), float(coil.current.get_value()), places=10
            )

        b_jax = np.asarray(biot_savart_B_coils(points, model, params))
        np.testing.assert_allclose(b_jax, bs.B(), rtol=1e-13, atol=1e-14)

    def test_shared_current_across_groups_and_shared_curve_dofs(self) -> None:
        """Shared curve and current DOFs propagate consistently across groups and get_coils."""
        q1 = np.linspace(0.0, 1.0, 12, endpoint=False)
        q2 = np.linspace(0.0, 1.0, 20, endpoint=False)
        q3 = np.linspace(0.0, 1.0, 12, endpoint=False) + 0.25 / 12

        c1 = _make_fourier_curve(q1, order=2, seed=31)
        # Distinct CurveXYZFourier instances sharing DOFs storage on distinct grids.
        c2_same_nq = CurveXYZFourier(q3, 2, dofs=c1.dofs)
        c3_diff_nq = CurveXYZFourier(q2, 2, dofs=c1.dofs)

        shared_curr = Current(1.5e4)
        coils = [
            Coil(c1, shared_curr),
            Coil(
                RotatedCurve(c2_same_nq, 0.3, True),
                ScaledCurrent(shared_curr, -0.5),
            ),
            Coil(c3_diff_nq, ScaledCurrent(shared_curr, 2.0)),
        ]
        points = _points_away_from_coils(coils, seed=33)
        bs = BiotSavart(coils)
        bs.set_points(points)

        model, params = put_coils(coils)
        self.assertEqual(len(model.groups), 2)
        self.assertEqual(model.n_free_dofs, bs.dof_size)
        self.assertEqual(model.n_free_dofs, c1.dof_size + shared_curr.dof_size)
        np.testing.assert_array_equal(np.asarray(params.free_dofs), bs.x)
        np.testing.assert_allclose(
            np.asarray(biot_savart_B_coils(points, model, params)),
            bs.B(),
            rtol=1e-13,
            atol=1e-14,
        )

        # Perturb all shared DOFs identically in JAX and native SIMSOPT.
        delta = np.linspace(-0.01, 0.02, model.n_free_dofs)
        for idx in _current_free_indices(coils):
            delta[idx] = 350.0
        bs.x = bs.x + delta
        perturbed_params = CoilParams(free_dofs=params.free_dofs + jnp.asarray(delta))

        for coil, (gam, gamd, cur) in zip(
            coils, eval_coils_in_order(model, perturbed_params)
        ):
            np.testing.assert_allclose(
                np.asarray(gam), coil.curve.gamma(), rtol=1e-13, atol=1e-14
            )
            np.testing.assert_allclose(
                np.asarray(gamd), coil.curve.gammadash(), rtol=1e-13, atol=1e-13
            )
            self.assertAlmostEqual(
                float(cur), float(coil.current.get_value()), places=10
            )
        np.testing.assert_allclose(
            np.asarray(biot_savart_B_coils(points, model, perturbed_params)),
            bs.B(),
            rtol=1e-13,
            atol=1e-14,
        )

        # Round-trip perturbed_params back into the shared-DOF coils via get_coils.
        bs.x = np.asarray(params.free_dofs)
        get_coils(model, perturbed_params, coils)
        np.testing.assert_allclose(
            bs.B(),
            np.asarray(biot_savart_B_coils(points, model, perturbed_params)),
            rtol=1e-13,
            atol=1e-14,
        )

    def test_all_fixed_partial_fixed_scaled_and_current_sum(self) -> None:
        """Mixed free/fixed masks, linear current expressions, and all-fixed zero-DOF graphs match native VJPs."""
        q = np.linspace(0.0, 1.0, 16, endpoint=False)
        c1 = _make_fourier_curve(q, order=2, seed=41)
        c2 = _make_fourier_curve(q, order=2, seed=42)
        i_free_a = Current(1.2e4)
        i_free_b = Current(-0.4e4)
        i_fixed = Current(0.8e4)
        i_fixed.fix_all()

        c1.fix(0)
        c1.fix("zs(2)")
        c2.fix_all()

        expr_1 = (
            ScaledCurrent(CurrentSum(i_free_a, ScaledCurrent(i_fixed, 1.5)), 0.75)
            - 0.25 * i_free_b
        )
        expr_2 = i_fixed + ScaledCurrent(i_free_b, -2.0) + (i_free_a - i_free_a)
        coils = [Coil(c1, expr_1), Coil(c2, expr_2)]
        points = _points_away_from_coils(coils, seed=43)
        bs = BiotSavart(coils)
        bs.set_points(points)

        model, params = put_coils(coils)
        np.testing.assert_array_equal(np.asarray(params.free_dofs), bs.x)
        np.testing.assert_allclose(
            np.asarray(biot_savart_B_coils(points, model, params)),
            bs.B(),
            rtol=1e-13,
            atol=1e-14,
        )

        def obj(p: CoilParams) -> jax.Array:
            b = biot_savart_B_coils(points, model, p)
            return 0.5 * jnp.sum(b * b)

        loss_val, grad_p = jax.jit(jax.value_and_grad(obj))(params)
        b_ref = bs.B()
        grad_ref = bs.B_vjp(b_ref)(bs)
        self.assertAlmostEqual(
            float(loss_val), 0.5 * float(np.sum(b_ref * b_ref)), places=10
        )
        np.testing.assert_allclose(
            np.asarray(grad_p.free_dofs), grad_ref, rtol=1e-12, atol=1e-14
        )

        # Fix everything so n_free_dofs == 0.
        c1.fix_all()
        i_free_a.fix_all()
        i_free_b.fix_all()
        model_fixed, params_fixed = put_coils(coils)
        self.assertEqual(model_fixed.n_free_dofs, 0)
        self.assertEqual(params_fixed.free_dofs.shape, (0,))
        np.testing.assert_allclose(
            np.asarray(biot_savart_B_coils(points, model_fixed, params_fixed)),
            bs.B(),
            rtol=1e-13,
            atol=1e-14,
        )
        def obj_fixed(p: CoilParams) -> jax.Array:
            b = biot_savart_B_coils(points, model_fixed, p)
            return 0.5 * jnp.sum(b * b)

        grad_empty = jax.jit(jax.grad(obj_fixed))(params_fixed)
        self.assertEqual(grad_empty.free_dofs.shape, (0,))

        # get_coils on 0-free-DOF model must validate without IndexError.
        get_coils(model_fixed, params_fixed, coils)

    def test_jit_grad_taylor_convergence_and_vjp_parity(self) -> None:
        """JIT-compiled value_and_grad through biot_savart_B_coils matches native B_vjp and passes 2nd-order Taylor tests."""
        base_curves, base_currents, ma, nfp, _ = get_data(
            "ncsx", coil_order=4, points_per_period=4
        )
        coils = coils_via_symmetries(base_curves, base_currents, nfp, True)
        points = np.asarray(ma.gamma()[:8], dtype=np.float64) + np.array(
            [0.04, 0.02, -0.03]
        )
        bs = BiotSavart(coils)
        bs.set_points(points)

        model, params = put_coils(coils)

        def loss_fn(p: CoilParams) -> jax.Array:
            b = biot_savart_B_coils(points, model, p)
            return 0.5 * jnp.sum(b * b)

        jitted_vg = jax.jit(jax.value_and_grad(loss_fn))
        val, grad_p = jitted_vg(params)

        b_ref = bs.B()
        grad_ref = bs.B_vjp(b_ref)(bs)
        np.testing.assert_allclose(
            np.asarray(grad_p.free_dofs), grad_ref, rtol=1e-11, atol=1e-12
        )

        rng = np.random.default_rng(101)
        direction = 0.05 * rng.normal(size=model.n_free_dofs)
        for idx in _current_free_indices(coils):
            direction[idx] *= 1e5
        direction_jax = jnp.asarray(direction)
        directional_deriv = float(jnp.dot(grad_p.free_dofs, direction_jax))

        prev_err = np.inf
        for k in range(3, 10):
            eps = 0.5**k
            val_plus = float(
                loss_fn(CoilParams(free_dofs=params.free_dofs + eps * direction_jax))
            )
            val_minus = float(
                loss_fn(CoilParams(free_dofs=params.free_dofs - eps * direction_jax))
            )
            fd = (val_plus - val_minus) / (2.0 * eps)
            err = abs(fd - directional_deriv)
            if np.isfinite(prev_err):
                self.assertLess(err, 0.27 * prev_err)
            prev_err = err
        self.assertLess(prev_err, 1e-6 * abs(directional_deriv))
        self.assertAlmostEqual(float(val), 0.5 * float(np.sum(b_ref * b_ref)), places=8)

    def test_vmap_batch_over_params_sharing_one_model(self) -> None:
        """Vectorized jax.vmap evaluation over batched CoilParams sharing one CoilModel matches per-item evaluation."""
        q = np.linspace(0.0, 1.0, 14, endpoint=False)
        coils = [
            Coil(_make_fourier_curve(q, order=2, seed=51), Current(1.0e4)),
            Coil(_make_fourier_curve(q, order=3, seed=52), Current(-0.8e4)),
        ]
        points = _points_away_from_coils(coils, seed=53)
        model, params = put_coils(coils)

        rng = np.random.default_rng(54)
        batch_size = 4
        offsets = rng.normal(scale=0.02, size=(batch_size, model.n_free_dofs))
        for idx in _current_free_indices(coils):
            offsets[:, idx] *= 1e3
        batched_dofs = params.free_dofs[None, :] + jnp.asarray(offsets)
        batched_params = CoilParams(free_dofs=batched_dofs)

        batched_b = jax.vmap(
            lambda p, m: biot_savart_B_coils(points, m, p),
            in_axes=(0, None),
        )(batched_params, model)
        batched_b_direct = jax.vmap(
            biot_savart_B_coils,
            in_axes=(None, None, 0),
        )(points, model, batched_params)
        self.assertEqual(batched_b.shape, (batch_size, points.shape[0], 3))
        np.testing.assert_allclose(
            np.asarray(batched_b_direct),
            np.asarray(batched_b),
            rtol=1e-14,
            atol=1e-15,
        )

        for i in range(batch_size):
            single_params = CoilParams(free_dofs=batched_dofs[i])
            expected_b = biot_savart_B_coils(points, model, single_params)
            np.testing.assert_allclose(
                np.asarray(batched_b[i]),
                np.asarray(expected_b),
                rtol=1e-13,
                atol=1e-14,
            )

    def test_get_coils_round_trip_and_mismatch_validation(self) -> None:
        """put_coils isolates from host mutations and get_coils writes back valid params or raises before mutating."""
        q1 = np.linspace(0.0, 1.0, 14, endpoint=False)
        q2 = np.linspace(0.0, 1.0, 18, endpoint=False)
        c1 = _make_fourier_curve(q1, order=2, seed=61)
        c2 = _make_fourier_curve(q2, order=3, seed=62)
        c1.fix(0)
        i1 = Current(1.0e4)
        i2 = Current(-0.5e4)
        coils = [Coil(c1, i1), Coil(RotatedCurve(c2, 0.2, True), i2)]
        points = _points_away_from_coils(coils, seed=63)

        model, params = put_coils(coils)
        curr_idx_1, curr_idx_2 = _current_free_indices(coils)
        orig_x = np.array(Optimizable(depends_on=coils).x, copy=True)
        orig_gamma_c1 = c1.gamma().copy()
        orig_b = BiotSavart(coils).set_points(points).B().copy()

        # Model/params remain insulated from later native host mutations.
        c1.x = c1.x + 0.05
        i1.x = [2.5e4]
        np.testing.assert_array_equal(np.asarray(params.free_dofs), orig_x)
        np.testing.assert_allclose(
            np.asarray(biot_savart_B_coils(points, model, params)),
            orig_b,
            rtol=1e-13,
            atol=1e-14,
        )

        # Apply new params via get_coils and check C++ caches update.
        rng = np.random.default_rng(64)
        new_free = orig_x + 0.03 * rng.normal(size=orig_x.shape)
        new_free[curr_idx_1] = 1.8e4
        new_free[curr_idx_2] = -0.9e4
        new_params = CoilParams(free_dofs=jnp.asarray(new_free))
        expected_b = np.asarray(biot_savart_B_coils(points, model, new_params))

        updated_coils = get_coils(model, new_params, coils)
        self.assertEqual(len(updated_coils), 2)
        np.testing.assert_allclose(
            c1.gamma(),
            np.asarray(eval_coils_in_order(model, new_params)[0][0]),
            rtol=1e-13,
            atol=1e-14,
        )
        self.assertFalse(np.allclose(c1.gamma(), orig_gamma_c1))
        self.assertAlmostEqual(i1.get_value(), 1.8e4, places=10)
        self.assertAlmostEqual(i2.get_value(), -0.9e4, places=10)
        np.testing.assert_allclose(
            BiotSavart(coils).set_points(points).B(),
            expected_b,
            rtol=1e-13,
            atol=1e-14,
        )

        # Mismatched free/fixed mask must raise ValueError BEFORE mutating coils.
        snapshot_gamma = c1.gamma().copy()
        c1.unfix(0)
        try:
            with self.assertRaises(ValueError):
                get_coils(model, params, coils)
            np.testing.assert_allclose(
                c1.gamma(), snapshot_gamma, rtol=0.0, atol=0.0
            )
        finally:
            c1.fix(0)

        with self.assertRaises(ValueError):
            get_coils(model, params, coils[:1])
        with self.assertRaises(ValueError):
            bad_params = CoilParams(free_dofs=jnp.zeros(model.n_free_dofs + 1))
            get_coils(model, bad_params, coils)

    def test_get_coils_positional_layout_reverse_creation_order(self) -> None:
        """get_coils maps parameters by coil position even when target objects are created in reverse order."""
        q = np.linspace(0.0, 1.0, 14, endpoint=False)
        c_a = _make_fourier_curve(q, order=2, seed=141)
        c_b = _make_fourier_curve(q, order=2, seed=142)
        coeffs_a = np.array(c_a.local_full_x, copy=True)
        coeffs_b = np.array(c_b.local_full_x, copy=True)
        i_a = Current(1.2e4)
        i_b = Current(-0.7e4)
        model, params = put_coils([Coil(c_a, i_a), Coil(c_b, i_b)])

        # Rebuild both coils in reverse creation order: coil_B_new is
        # constructed before coil_A_new, then passed as [coil_A_new, coil_B_new].
        c_b_new = _make_fourier_curve(q, order=2, seed=999)
        i_b_new = Current(-0.7e4)
        coil_b_new = Coil(c_b_new, i_b_new)
        c_a_new = _make_fourier_curve(q, order=2, seed=998)
        i_a_new = Current(1.2e4)
        coil_a_new = Coil(c_a_new, i_a_new)
        target = [coil_a_new, coil_b_new]

        shift = 0.03
        shifted_params = CoilParams(free_dofs=params.free_dofs + shift)
        updated = get_coils(model, shifted_params, target)
        self.assertEqual(len(updated), 2)
        self.assertIs(updated[0], coil_a_new)
        self.assertIs(updated[1], coil_b_new)
        np.testing.assert_allclose(
            c_a_new.local_full_x, coeffs_a + shift, rtol=1e-15, atol=1e-15
        )
        np.testing.assert_allclose(
            c_b_new.local_full_x, coeffs_b + shift, rtol=1e-15, atol=1e-15
        )
        self.assertAlmostEqual(i_a_new.get_value(), 1.2e4 + shift, places=8)
        self.assertAlmostEqual(i_b_new.get_value(), -0.7e4 + shift, places=8)

        # Per-slot random perturbations must reproduce native BiotSavart.
        rng = np.random.default_rng(143)
        perturbed = CoilParams(
            free_dofs=params.free_dofs
            + jnp.asarray(0.02 * rng.normal(size=model.n_free_dofs))
        )
        get_coils(model, perturbed, target)
        points = _points_away_from_coils(target, seed=144)
        bs = BiotSavart(target)
        bs.set_points(points)
        np.testing.assert_allclose(
            np.asarray(biot_savart_B_coils(points, model, perturbed)),
            bs.B(),
            rtol=1e-13,
            atol=1e-14,
        )

    def test_get_coils_rejects_structural_mismatch_without_mutation(self) -> None:
        """get_coils rejects unsupported curves, changed rotations/scales, and shifted quadpoints without mutating targets."""
        q = np.linspace(0.0, 1.0, 16, endpoint=False)

        # Unsupported curve type with matching DOF width and free mask.
        c_xyz = _make_fourier_curve(q, order=1, seed=151)
        model_rz, params_rz = put_coils([Coil(c_xyz, Current(1.0e4))])
        rz = CurveRZFourier(q, 4, 1, True)
        self.assertEqual(
            int(rz.local_full_dof_size), int(c_xyz.local_full_dof_size)
        )
        self.assertTrue(rz.local_dofs_free_status.all())
        _assert_get_coils_rejected_without_mutation(
            self, model_rz, params_rz, [Coil(rz, Current(1.0e4))]
        )

        # RotatedCurve with a changed angle or flip.
        c_rot = _make_fourier_curve(q, order=2, seed=152)
        model_rot, params_rot = put_coils(
            [Coil(RotatedCurve(c_rot, 0.2, True), Current(1.0e4))]
        )
        for angle, flip in ((0.4, True), (0.2, False)):
            with self.subTest(angle=angle, flip=flip):
                target_curve = RotatedCurve(
                    _make_fourier_curve(q, order=2, seed=152), angle, flip
                )
                _assert_get_coils_rejected_without_mutation(
                    self,
                    model_rot,
                    params_rot,
                    [Coil(target_curve, Current(1.0e4))],
                )

        # ScaledCurrent with a changed scale.
        c_scaled = _make_fourier_curve(q, order=2, seed=153)
        model_scaled, params_scaled = put_coils(
            [Coil(c_scaled, ScaledCurrent(Current(1.0e4), 2.0))]
        )
        _assert_get_coils_rejected_without_mutation(
            self,
            model_scaled,
            params_scaled,
            [
                Coil(
                    _make_fourier_curve(q, order=2, seed=153),
                    ScaledCurrent(Current(1.0e4), 3.0),
                )
            ],
        )

        # Shifted quadrature points at the same order and point count.
        c_quad = _make_fourier_curve(q, order=2, seed=154)
        model_quad, params_quad = put_coils([Coil(c_quad, Current(1.0e4))])
        shifted_q = q + 0.3 / q.shape[0]
        _assert_get_coils_rejected_without_mutation(
            self,
            model_quad,
            params_quad,
            [
                Coil(
                    _make_fourier_curve(shifted_q, order=2, seed=154),
                    Current(1.0e4),
                )
            ],
        )

    def test_put_coils_uses_live_cpp_current_values(self) -> None:
        """put_coils packs live Current.get_value() after direct C++ set_dofs calls for free and fixed currents."""
        q = np.linspace(0.0, 1.0, 12, endpoint=False)

        # Free current: C++ set_dofs leaves the Python DOFs snapshot stale.
        c_free = _make_fourier_curve(q, order=2, seed=171)
        i_free = Current(1.0e5)
        i_free.set_dofs([2.5e4])
        self.assertAlmostEqual(i_free.get_value(), 2.5e4, places=8)
        self.assertAlmostEqual(float(i_free.local_full_x[0]), 1.0e5, places=8)
        coil_free = Coil(c_free, i_free)
        points = _points_away_from_coils([coil_free], seed=172)
        bs_free = BiotSavart([coil_free])
        bs_free.set_points(points)

        model_free, params_free = put_coils([coil_free])
        _, _, cur_free = eval_coils_in_order(model_free, params_free)[0]
        self.assertAlmostEqual(float(cur_free), 2.5e4, places=8)
        np.testing.assert_allclose(
            np.asarray(biot_savart_B_coils(points, model_free, params_free)),
            bs_free.B(),
            rtol=1e-13,
            atol=1e-14,
        )

        # Fixed current: the fixed snapshot must also track the live value.
        c_fixed = _make_fourier_curve(q, order=2, seed=173)
        i_fixed = Current(1.0e5)
        i_fixed.fix_all()
        i_fixed.set_dofs([2.5e4])
        self.assertAlmostEqual(i_fixed.get_value(), 2.5e4, places=8)
        self.assertAlmostEqual(float(i_fixed.local_full_x[0]), 1.0e5, places=8)
        coil_fixed = Coil(c_fixed, i_fixed)
        bs_fixed = BiotSavart([coil_fixed])
        bs_fixed.set_points(points)

        model_fixed, params_fixed = put_coils([coil_fixed])
        _, _, cur_fixed = eval_coils_in_order(model_fixed, params_fixed)[0]
        self.assertAlmostEqual(float(cur_fixed), 2.5e4, places=8)
        np.testing.assert_allclose(
            np.asarray(biot_savart_B_coils(points, model_fixed, params_fixed)),
            bs_fixed.B(),
            rtol=1e-13,
            atol=1e-14,
        )

    def test_eval_coil_group_rejects_malformed_free_dofs(self) -> None:
        """eval_coil_group raises ValueError on truncated or oversized free_dofs while allowing valid jit/vmap calls."""
        q = np.linspace(0.0, 1.0, 14, endpoint=False)
        coils = [
            Coil(_make_fourier_curve(q, order=2, seed=161), Current(1.0e4)),
            Coil(_make_fourier_curve(q, order=1, seed=162), Current(-0.5e4)),
        ]
        model, params = put_coils(coils)
        self.assertGreater(model.n_free_dofs, 0)
        for group in model.groups:
            self.assertEqual(group.n_free_dofs, model.n_free_dofs)
        group = model.groups[0]

        truncated = CoilParams(free_dofs=params.free_dofs[:-1])
        with self.assertRaises(ValueError):
            eval_coil_group(group, truncated)
        oversized = CoilParams(free_dofs=jnp.zeros(model.n_free_dofs + 1))
        with self.assertRaises(ValueError):
            eval_coil_group(group, oversized)
        with self.assertRaises(ValueError):
            jax.jit(eval_coil_group)(group, truncated)

        # Exact-length params still evaluate under jit and vmap.
        gam, gamd, cur = jax.jit(eval_coil_group)(group, params)
        np.testing.assert_allclose(
            np.asarray(gam[0]), coils[0].curve.gamma(), rtol=1e-13, atol=1e-14
        )
        self.assertAlmostEqual(float(cur[0]), 1.0e4, places=8)
        batched = jax.vmap(eval_coil_group, in_axes=(None, 0))(
            group, CoilParams(free_dofs=params.free_dofs[None, :])
        )
        np.testing.assert_allclose(
            np.asarray(batched[0][0, 0]), np.asarray(gam[0]), rtol=1e-14, atol=1e-15
        )

    def test_unported_curves_and_currents_raise_not_implemented(self) -> None:
        """Unsupported curve and current classes raise NotImplementedError cleanly in put_coils."""
        helical = CurveHelical(12, 2)
        with self.assertRaises(NotImplementedError):
            put_coils([Coil(helical, Current(1.0))])
        with self.assertRaises(NotImplementedError):
            put_coils([Coil(RotatedCurve(helical, 0.2, False), Current(1.0))])

        q = np.linspace(0.0, 1.0, 12, endpoint=False)
        perturbed = CurvePerturbed(
            _make_fourier_curve(q, order=2, seed=71),
            PerturbationSample(GaussianSampler(q, 0.01, 0.2)),
        )
        with self.assertRaises(NotImplementedError):
            put_coils([Coil(perturbed, Current(1.0))])

        valid_curve = _make_fourier_curve(q, order=2, seed=72)
        with self.assertRaises(NotImplementedError):
            put_coils([Coil(valid_curve, _DummyUnsupportedCurrent())])

        class _TranslatedJaxCurve(JaxCurveXYZFourier):
            def gamma_impl(self, gamma, quadpoints):
                super().gamma_impl(gamma, quadpoints)
                gamma[:] += np.array([0.2, 0.0, 0.0])

        class _OffsetCurrent(Current):
            def get_value(self):
                return super().get_value() + 10.0

        class _CustomCoil(Coil):
            pass

        translated = _TranslatedJaxCurve(q, 2)
        translated.x = valid_curve.x
        with self.assertRaises(NotImplementedError):
            put_coils([Coil(translated, Current(1.0))])
        with self.assertRaises(NotImplementedError):
            put_coils([Coil(valid_curve, _OffsetCurrent(1.0))])
        with self.assertRaises(NotImplementedError):
            put_coils([_CustomCoil(valid_curve, Current(1.0))])

    def test_put_coils_rejects_extra_optimizable_dependencies(self) -> None:
        """put_coils rejects free, fixed, empty, or shared extra depends_on Optimizables."""
        q = np.linspace(0.0, 1.0, 12, endpoint=False)
        curve = _make_fourier_curve(q, order=2, seed=101)
        extra_free = Optimizable(x0=[42.0, 99.0, -7.0])
        extra_fixed = Optimizable(x0=[1.0])
        extra_fixed.fix_all()
        extra_empty = Optimizable()
        for label, extra in (
            ("free", extra_free),
            ("fixed", extra_fixed),
            ("empty", extra_empty),
            ("shared", curve),
        ):
            with self.subTest(extra_kind=label):
                current = Current(1.0e5, depends_on=[extra])
                with self.assertRaises(NotImplementedError):
                    put_coils([Coil(curve, current)])
        np.testing.assert_array_equal(
            np.asarray(extra_free.x), np.array([42.0, 99.0, -7.0])
        )

    def test_get_coils_rejects_extra_dependency_without_mutation(self) -> None:
        """get_coils raises ValueError for free, fixed, empty, or shared extra depends_on without mutation."""
        q = np.linspace(0.0, 1.0, 12, endpoint=False)
        curve = _make_fourier_curve(q, order=2, seed=102)
        model, params = put_coils([Coil(curve, Current(1.0e5))])
        extra_free = Optimizable(x0=[42.0, 99.0, -7.0])
        extra_fixed = Optimizable(x0=[1.0])
        extra_fixed.fix_all()
        extra_empty = Optimizable()
        for label, extra in (
            ("free", extra_free),
            ("fixed", extra_fixed),
            ("empty", extra_empty),
            ("shared", curve),
        ):
            with self.subTest(extra_kind=label):
                target_current = Current(1.0e5, depends_on=[extra])
                before_curve = np.array(curve.x, copy=True)
                with self.assertRaises(ValueError):
                    get_coils(model, params, [Coil(curve, target_current)])
                np.testing.assert_array_equal(np.asarray(curve.x), before_curve)
        np.testing.assert_array_equal(
            np.asarray(extra_free.x), np.array([42.0, 99.0, -7.0])
        )

    def test_fixed_cpp_current_preserved_and_divergent_shared_dofs_rejected(self) -> None:
        """get_coils preserves fixed sopp.Current values and put_coils rejects divergent shared-DOF currents."""
        q = np.linspace(0.0, 1.0, 12, endpoint=False)
        curve = _make_fourier_curve(q, order=2, seed=105)
        fixed_curr = Current(10.0)
        fixed_curr.fix_all()
        sopp.Current.set_dofs(fixed_curr, [20.0])
        model, params = put_coils([Coil(curve, fixed_curr)])
        get_coils(model, params, [Coil(curve, fixed_curr)])
        self.assertEqual(float(fixed_curr.get_value()), 20.0)

        c1 = Current(10.0)
        c2 = Current(10.0, dofs=c1.dofs)
        sopp.Current.set_dofs(c2, [20.0])
        with self.assertRaises(ValueError):
            put_coils([Coil(curve, c1), Coil(curve, c2)])

    def test_biot_savart_empty_model_two_device_placement(self) -> None:
        """Empty CoilModel outputs follow the requested second CPU device directly and under outer jax.jit."""
        script = textwrap.dedent(
            """
            import numpy as np
            import jax
            from simsopt.jax.coils import biot_savart_B_coils, put_coils

            dev1 = jax.devices("cpu")[1]
            model, params = put_coils([], device=dev1)
            assert params.free_dofs.device == dev1, (params.free_dofs.device, dev1)
            pts = np.zeros((2, 3), dtype=np.float64)
            b_host = biot_savart_B_coils(pts, model, params)
            assert b_host.device == dev1, (b_host.device, dev1)
            b_dev = biot_savart_B_coils(jax.device_put(pts, dev1), model, params)
            assert b_dev.device == dev1, (b_dev.device, dev1)
            jitted = jax.jit(biot_savart_B_coils)
            for shape in ((0, 3), (2, 3)):
                pts_dev = jax.device_put(np.zeros(shape, dtype=np.float64), dev1)
                b_jit = jitted(pts_dev, model, params)
                assert b_jit.device == dev1, (shape, b_jit.device, dev1)
                np.testing.assert_array_equal(np.asarray(b_jit), np.zeros(shape))
            np.testing.assert_array_equal(np.asarray(b_host), np.zeros((2, 3)))
            np.testing.assert_array_equal(np.asarray(b_dev), np.zeros((2, 3)))
            """
        )
        env = os.environ.copy()
        flags = env.get("XLA_FLAGS", "").strip()
        env["XLA_FLAGS"] = (
            flags + " --xla_force_host_platform_device_count=2"
        ).strip()
        env["JAX_PLATFORMS"] = "cpu"
        result = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_coilparams_aligned_numpy_async_mutation_safety(self) -> None:
        """CoilParams snapshots aligned NumPy free DOFs before asynchronous dispatch reads them."""
        q = np.linspace(0.0, 1.0, 16, endpoint=False)
        coils = [Coil(_make_fourier_curve(q, order=16, seed=103), Current(1.0e5))]
        model, params = put_coils(coils)
        points = _points_away_from_coils(coils, seed=104)
        expected = np.asarray(
            biot_savart_B_coils(
                points,
                model,
                CoilParams(free_dofs=jnp.array(params.free_dofs)),
            )
        )
        # Warm compilation so the measured call only performs the async transfer.
        np.asarray(biot_savart_B_coils(points, model, params))
        n = model.n_free_dofs
        base = np.array(params.free_dofs, copy=True)
        storage = np.empty(2 * n + 8, dtype=np.float64)
        offset = (64 - (storage.ctypes.data % 64)) % 64 // 8
        buf = storage[offset : offset + n]
        buf[:] = base
        self.assertEqual(buf.ctypes.data % 64, 0)
        np_params = CoilParams(free_dofs=buf)
        snapshotted = _copy_numpy_leaves(np_params)
        self.assertIsNot(snapshotted.free_dofs, buf)
        self.assertIs(_copy_numpy_leaves(model), model)
        self.assertIs(_copy_numpy_leaves(params), params)
        result = biot_savart_B_coils(points, model, np_params)
        buf[:] = base + 1.0e7
        np.testing.assert_allclose(
            np.asarray(result), expected, rtol=1e-13, atol=1e-14
        )

    def test_empty_coils_order_zero_device_cpu_and_zero_child_residue(self) -> None:
        """Empty coils, order-0 curves, invalid inputs, and temporary Optimizable child detachment behave cleanly."""
        model_empty, params_empty = put_coils([])
        self.assertEqual(model_empty.num_coils, 0)
        self.assertEqual(model_empty.n_free_dofs, 0)
        self.assertEqual(eval_coils(model_empty, params_empty), ())
        self.assertEqual(eval_coils_in_order(model_empty, params_empty), ())
        pts = np.zeros((5, 3), dtype=np.float64)
        np.testing.assert_array_equal(
            np.asarray(biot_savart_B_coils(pts, model_empty, params_empty)),
            np.zeros((5, 3), dtype=np.float64),
        )
        self.assertEqual(get_coils(model_empty, params_empty, []), [])

        q = np.linspace(0.0, 1.0, 10, endpoint=False)
        c0 = _make_fourier_curve(q, order=0, seed=80)
        coil0 = Coil(c0, Current(500.0))
        model_cpu, params_cpu = put_coils([coil0], device="cpu")
        gam0, gamd0, cur0 = eval_coil_group(model_cpu.groups[0], params_cpu)
        np.testing.assert_allclose(np.asarray(gam0[0]), c0.gamma(), rtol=1e-13)
        np.testing.assert_allclose(np.asarray(gamd0[0]), c0.gammadash(), atol=1e-14)
        self.assertAlmostEqual(float(cur0[0]), 500.0, places=10)
        b_cpu = biot_savart_B_coils(
            np.array([[1.0, 0.5, -0.5]], dtype=np.float64), model_cpu, params_cpu
        )
        np.testing.assert_array_equal(np.asarray(b_cpu), np.zeros((1, 3)))
        vmap_cpu = jax.vmap(biot_savart_B_coils, in_axes=(None, None, 0))(
            np.array([[1.0, 0.5, -0.5]], dtype=np.float64),
            model_cpu,
            CoilParams(free_dofs=params_cpu.free_dofs[None, :]),
        )
        np.testing.assert_array_equal(np.asarray(vmap_cpu), np.zeros((1, 1, 3)))

        with self.assertRaises(ValueError):
            put_coils([coil0], max_deriv_order=0)
        with self.assertRaises(ValueError):
            put_coils([coil0], max_deriv_order=4)
        with self.assertRaises(TypeError):
            put_coils([c0])  # type: ignore[list-item]

        coils = [Coil(_make_fourier_curve(q, order=2, seed=81), Current(1.0e3))]
        gc.collect()
        was_enabled = gc.isenabled()
        gc.disable()
        try:
            before = _live_child_counts(coils)
            model, params = put_coils(coils)
            after_put = _live_child_counts(coils)
            get_coils(model, params, coils)
            after_get = _live_child_counts(coils)
        finally:
            if was_enabled:
                gc.enable()
        self.assertEqual(after_put, before)
        self.assertEqual(after_get, before)

    def test_pytree_round_trip_and_eval_coil_group_direct(self) -> None:
        """CoilModel and CoilParams survive jax.tree_util flatten/unflatten and evaluate accurately via eval_coil_group."""
        q = np.linspace(0.0, 1.0, 12, endpoint=False)
        coils = [Coil(_make_fourier_curve(q, order=2, seed=91), Current(5.0e3))]
        model, params = put_coils(coils)
        self.assertIsInstance(model, CoilModel)
        leaves, treedef = jax.tree_util.tree_flatten((model, params))
        model_rt, params_rt = jax.tree_util.tree_unflatten(treedef, leaves)
        gam, gamd, cur = eval_coil_group(model_rt.groups[0], params_rt)
        np.testing.assert_allclose(
            np.asarray(gam[0]), coils[0].curve.gamma(), rtol=1e-13, atol=1e-14
        )
        np.testing.assert_allclose(
            np.asarray(gamd[0]), coils[0].curve.gammadash(), rtol=1e-13, atol=1e-13
        )
        self.assertAlmostEqual(float(cur[0]), 5.0e3, places=10)


if __name__ == "__main__":
    unittest.main()
