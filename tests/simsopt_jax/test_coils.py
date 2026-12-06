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
from simsopt.jax._device import _copy_numpy_leaves, to_device_bool, to_device_i32
from simsopt.jax.coils import (
    JaxCoilModel,
    JaxCoilParams,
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
        if np.linalg.norm(points[:, None, :] - gamma[None, :, :], axis=-1).min() < 0.05:
            points = points + np.array([0.0, 0.0, 0.25])
    return points


def _current_free_indices(coils: list[Coil]) -> list[int]:
    root = Optimizable(depends_on=list(coils))
    try:
        return [
            idx
            for opt in root.unique_dof_lineage
            if isinstance(opt, Current) and int(opt.local_dof_size) > 0
            for idx in range(*root.dof_indices[opt])
        ]
    finally:
        for parent in dict.fromkeys(root.parents):
            parent._remove_child(root)


def _live_child_counts(coils: list[Coil]) -> list[int]:
    nodes = list({id(obj): obj for coil in coils for obj in [coil] + coil.ancestors}.values())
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
    model: JaxCoilModel,
    params: JaxCoilParams,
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

    def _assert_coils_parity(
        self,
        coils: list[Coil],
        model: JaxCoilModel,
        params: JaxCoilParams,
        *,
        points: np.ndarray | None = None,
        max_deriv_order: int = 1,
    ) -> None:
        """Assert eval_coils_in_order (and optional biot_savart_B_coils) matches native SIMSOPT."""
        self.assertEqual(model.max_deriv_order, max_deriv_order)
        per_coil = eval_coils_in_order(model, params)
        self.assertEqual(len(per_coil), len(coils))
        expected_len = 2 + max_deriv_order
        for coil, item in zip(coils, per_coil):
            self.assertEqual(len(item), expected_len)
            gam, gamd, cur, *higher = item
            np.testing.assert_allclose(np.asarray(gam), coil.curve.gamma(), rtol=1e-13, atol=1e-14)
            np.testing.assert_allclose(np.asarray(gamd), coil.curve.gammadash(), rtol=1e-13, atol=1e-13)
            if max_deriv_order >= 2:
                np.testing.assert_allclose(
                    np.asarray(higher[0]), coil.curve.gammadashdash(), rtol=1e-12, atol=1e-11
                )
            if max_deriv_order >= 3:
                np.testing.assert_allclose(
                    np.asarray(higher[1]), coil.curve.gammadashdashdash(), rtol=1e-11, atol=1e-10
                )
            self.assertAlmostEqual(float(cur), float(coil.current.get_value()), places=10)
        if points is not None:
            bs = BiotSavart(coils).set_points(points)
            np.testing.assert_allclose(
                np.asarray(biot_savart_B_coils(points, model, params)), bs.B(), rtol=1e-13, atol=1e-14
            )

    def test_ncsx_and_w7x_symmetries_parity(self) -> None:
        """NCSX (up to 3rd curve deriv) and W7-X coils built via symmetries match native geometry and B."""
        base_curves, base_currents, ma, nfp, _ = get_data("ncsx", coil_order=8, points_per_period=6)
        points = np.asarray(ma.gamma()[:13], dtype=np.float64) + np.array([0.05, -0.04, 0.03])
        for stellsym in (False, True):
            with self.subTest(config="ncsx", stellsym=stellsym):
                coils = coils_via_symmetries(base_curves, base_currents, nfp, stellsym)
                bs = BiotSavart(coils)
                model, params = put_coils(coils, max_deriv_order=3)
                self.assertEqual(model.num_coils, len(coils))
                self.assertEqual(model.n_free_dofs, bs.dof_size)
                np.testing.assert_array_equal(np.asarray(params.free_dofs), bs.x)
                self._assert_coils_parity(coils, model, params, points=points, max_deriv_order=3)

        with self.subTest(config="w7x", stellsym=True):
            w_curves, w_currents, w_ma, w_nfp, _ = get_data("w7x", coil_order=12, points_per_period=2)
            w_coils = coils_via_symmetries(w_curves, w_currents, w_nfp, True)
            w_pts = np.asarray(w_ma.gamma()[:9], dtype=np.float64) + np.array([0.1, 0.05, -0.08])
            w_model, w_params = put_coils(w_coils)
            np.testing.assert_allclose(
                np.asarray(biot_savart_B_coils(w_pts, w_model, w_params)),
                BiotSavart(w_coils).set_points(w_pts).B(),
                rtol=1e-13,
                atol=1e-14,
            )

    def test_nested_rotated_and_jax_curves(self) -> None:
        """Nested RotatedCurve layers, JaxCurveXYZFourier, and ScaledCurrent match native Biot-Savart."""
        q = np.linspace(0.0, 1.0, 18, endpoint=False)
        c_cpp = _make_fourier_curve(q, order=3, seed=11, cls=CurveXYZFourier)
        c_jax = _make_fourier_curve(q, order=3, seed=12, cls=JaxCurveXYZFourier)
        coils = [
            Coil(c_cpp, Current(2.0e4)),
            Coil(RotatedCurve(RotatedCurve(c_cpp, 0.4, True), -0.25, False), Current(-1.5e4)),
            Coil(RotatedCurve(c_jax, 0.7, True), ScaledCurrent(Current(1.0e4), 2.5)),
        ]

        model, params = put_coils(coils, max_deriv_order=2)
        self.assertEqual(len(model.groups), 1)
        self.assertTrue(model.groups[0].shared_basis)
        self._assert_coils_parity(
            coils, model, params, points=_points_away_from_coils(coils, seed=19), max_deriv_order=2
        )

    def test_shifted_quadpoints_and_distinct_orders_do_not_collide(self) -> None:
        """Coils with equal nquad but shifted quadpoints disable shared basis, and orders stay separate."""
        nquad = 16
        q_base = np.linspace(0.0, 1.0, nquad, endpoint=False)
        q_shift = q_base + 0.5 / nquad
        coils = [
            Coil(_make_fourier_curve(q_base, order=3, seed=21), Current(1.2e4)),
            Coil(_make_fourier_curve(q_base, order=4, seed=23), Current(0.9e4)),
            Coil(_make_fourier_curve(q_shift, order=3, seed=22), Current(-1.1e4)),
        ]

        model, params = put_coils(coils)
        # (order=3, nquad=16) with shifted grids -> shared_basis=False;
        # (order=4, nquad=16) -> separate group with shared_basis=True.
        self.assertEqual(len(model.groups), 2)
        self.assertFalse(model.groups[0].shared_basis)
        self.assertEqual(model.groups[0].coil_indices, (0, 2))
        self.assertEqual(model.groups[0].basis_derivs.shape, (2, 2, 7, nquad))
        self.assertTrue(model.groups[1].shared_basis)
        self.assertEqual(model.groups[1].coil_indices, (1,))
        self.assertEqual(model.groups[1].basis_derivs.shape, (2, 9, nquad))
        self._assert_coils_parity(coils, model, params, points=_points_away_from_coils(coils, seed=24))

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
            Coil(RotatedCurve(c2_same_nq, 0.3, True), ScaledCurrent(shared_curr, -0.5)),
            Coil(c3_diff_nq, ScaledCurrent(shared_curr, 2.0)),
        ]
        points = _points_away_from_coils(coils, seed=33)
        bs = BiotSavart(coils).set_points(points)

        model, params = put_coils(coils)
        self.assertEqual(len(model.groups), 2)
        self.assertEqual(model.n_free_dofs, bs.dof_size)
        self.assertEqual(model.n_free_dofs, c1.dof_size + shared_curr.dof_size)
        np.testing.assert_array_equal(np.asarray(params.free_dofs), bs.x)
        self._assert_coils_parity(coils, model, params, points=points)

        # Perturb all shared DOFs identically in JAX and native SIMSOPT.
        delta = np.linspace(-0.01, 0.02, model.n_free_dofs)
        for idx in _current_free_indices(coils):
            delta[idx] = 350.0
        bs.x = bs.x + delta
        perturbed_params = JaxCoilParams(free_dofs=params.free_dofs + jnp.asarray(delta))
        self._assert_coils_parity(coils, model, perturbed_params, points=points)

        # Round-trip perturbed_params back into the shared-DOF coils via get_coils.
        bs.x = np.asarray(params.free_dofs)
        get_coils(model, perturbed_params, coils)
        np.testing.assert_allclose(
            bs.B(), np.asarray(biot_savart_B_coils(points, model, perturbed_params)), rtol=1e-13, atol=1e-14
        )

    def test_all_fixed_partial_fixed_scaled_and_current_sum(self) -> None:
        """Mixed free/fixed masks, linear current expressions, and all-fixed zero-DOF graphs match native VJPs."""
        q = np.linspace(0.0, 1.0, 16, endpoint=False)
        c1 = _make_fourier_curve(q, order=2, seed=41)
        c2 = _make_fourier_curve(q, order=2, seed=42)
        i_free_a, i_free_b, i_fixed = Current(1.2e4), Current(-0.4e4), Current(0.8e4)
        i_fixed.fix_all()
        c1.fix(0)
        c1.fix("zs(2)")
        c2.fix_all()

        expr_1 = ScaledCurrent(CurrentSum(i_free_a, ScaledCurrent(i_fixed, 1.5)), 0.75) - 0.25 * i_free_b
        expr_2 = i_fixed + ScaledCurrent(i_free_b, -2.0) + (i_free_a - i_free_a)
        coils = [Coil(c1, expr_1), Coil(c2, expr_2)]
        points = _points_away_from_coils(coils, seed=43)
        bs = BiotSavart(coils).set_points(points)

        model, params = put_coils(coils)
        np.testing.assert_array_equal(np.asarray(params.free_dofs), bs.x)
        self._assert_coils_parity(coils, model, params, points=points)

        def loss_for(m: JaxCoilModel, p: JaxCoilParams) -> jax.Array:
            b = biot_savart_B_coils(points, m, p)
            return 0.5 * jnp.sum(b * b)

        loss_val, grad_p = jax.jit(jax.value_and_grad(loss_for, argnums=1))(model, params)
        b_ref = bs.B()
        self.assertAlmostEqual(float(loss_val), 0.5 * float(np.sum(b_ref * b_ref)), places=10)
        np.testing.assert_allclose(np.asarray(grad_p.free_dofs), bs.B_vjp(b_ref)(bs), rtol=1e-12, atol=1e-14)

        # Fix everything so n_free_dofs == 0; grad and get_coils must succeed without IndexError.
        for opt in (c1, i_free_a, i_free_b):
            opt.fix_all()
        model_fixed, params_fixed = put_coils(coils)
        self.assertEqual(model_fixed.n_free_dofs, 0)
        self.assertEqual(params_fixed.free_dofs.shape, (0,))
        np.testing.assert_allclose(
            np.asarray(biot_savart_B_coils(points, model_fixed, params_fixed)), b_ref, rtol=1e-13, atol=1e-14
        )
        self.assertEqual(jax.jit(jax.grad(loss_for, argnums=1))(model_fixed, params_fixed).free_dofs.shape, (0,))
        get_coils(model_fixed, params_fixed, coils)

    def test_put_coils_uses_live_cpp_current_values(self) -> None:
        """put_coils/get_coils preserve live C++ Current.set_dofs values and reject divergent shared DOFs."""
        q = np.linspace(0.0, 1.0, 12, endpoint=False)
        for fix_current, seed in ((False, 171), (True, 173)):
            with self.subTest(fix_current=fix_current):
                curve = _make_fourier_curve(q, order=2, seed=seed)
                curr = Current(1.0e5)
                if fix_current:
                    curr.fix_all()
                curr.set_dofs([2.5e4])
                self.assertAlmostEqual(curr.get_value(), 2.5e4, places=8)
                self.assertAlmostEqual(float(curr.local_full_x[0]), 1.0e5, places=8)
                coil = Coil(curve, curr)
                points = _points_away_from_coils([coil], seed=172)
                model, params = put_coils([coil])
                self._assert_coils_parity([coil], model, params, points=points)
                if fix_current:
                    get_coils(model, params, [coil])
                    self.assertEqual(float(curr.get_value()), 2.5e4)

        # Divergent shared-DOF C++ Current values must be rejected explicitly.
        c_div = _make_fourier_curve(q, order=2, seed=105)
        curr1 = Current(10.0)
        curr2 = Current(10.0, dofs=curr1.dofs)
        sopp.Current.set_dofs(curr2, [20.0])
        with self.assertRaises(ValueError):
            put_coils([Coil(c_div, curr1), Coil(c_div, curr2)])

    def test_eval_coil_group_validation_pytree_and_vmap(self) -> None:
        """eval_coil_group rejects malformed free_dofs and evaluates accurately across PyTree round-trip, jit, and vmap."""
        q = np.linspace(0.0, 1.0, 14, endpoint=False)
        coils = [
            Coil(_make_fourier_curve(q, order=2, seed=161), Current(1.0e4)),
            Coil(_make_fourier_curve(q, order=1, seed=162), Current(-0.5e4)),
        ]
        model, params = put_coils(coils)
        self.assertIsInstance(model, JaxCoilModel)
        self.assertGreater(model.n_free_dofs, 0)
        for group in model.groups:
            self.assertEqual(group.n_free_dofs, model.n_free_dofs)

        # PyTree flatten/unflatten round-trip preserves exact evaluation.
        leaves, treedef = jax.tree_util.tree_flatten((model, params))
        model_rt, params_rt = jax.tree_util.tree_unflatten(treedef, leaves)
        group = model_rt.groups[0]

        truncated = JaxCoilParams(free_dofs=params_rt.free_dofs[:-1])
        oversized = JaxCoilParams(free_dofs=jnp.zeros(model_rt.n_free_dofs + 1))
        for label, fn, bad in (
            ("truncated", eval_coil_group, truncated),
            ("oversized", eval_coil_group, oversized),
            ("jitted_truncated", jax.jit(eval_coil_group), truncated),
        ):
            with self.subTest(bad_case=label), self.assertRaises(ValueError):
                fn(group, bad)

        gam, gamd, cur = jax.jit(eval_coil_group)(group, params_rt)
        np.testing.assert_allclose(np.asarray(gam[0]), coils[0].curve.gamma(), rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(np.asarray(gamd[0]), coils[0].curve.gammadash(), rtol=1e-13, atol=1e-13)
        self.assertAlmostEqual(float(cur[0]), 1.0e4, places=10)
        batched = jax.vmap(eval_coil_group, in_axes=(None, 0))(
            group, JaxCoilParams(free_dofs=params_rt.free_dofs[None, :])
        )
        np.testing.assert_allclose(np.asarray(batched[0][0, 0]), np.asarray(gam[0]), rtol=1e-14, atol=1e-15)

    def test_unported_curves_and_currents_raise_not_implemented(self) -> None:
        """Unsupported curve, current, and coil classes/subclasses raise NotImplementedError cleanly in put_coils."""
        q = np.linspace(0.0, 1.0, 12, endpoint=False)
        helical = CurveHelical(12, 2)
        perturbed = CurvePerturbed(
            _make_fourier_curve(q, order=2, seed=71), PerturbationSample(GaussianSampler(q, 0.01, 0.2))
        )
        valid_curve = _make_fourier_curve(q, order=2, seed=72)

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
        for label, bad_coils in (
            ("helical", [Coil(helical, Current(1.0))]),
            ("rotated_helical", [Coil(RotatedCurve(helical, 0.2, False), Current(1.0))]),
            ("perturbed", [Coil(perturbed, Current(1.0))]),
            ("unsupported_current", [Coil(valid_curve, _DummyUnsupportedCurrent())]),
            ("translated_subclass", [Coil(translated, Current(1.0))]),
            ("offset_current_subclass", [Coil(valid_curve, _OffsetCurrent(1.0))]),
            ("custom_coil_subclass", [_CustomCoil(valid_curve, Current(1.0))]),
        ):
            with self.subTest(case=label), self.assertRaises(NotImplementedError):
                put_coils(bad_coils)

    def test_put_and_get_coils_reject_extra_optimizable_dependencies(self) -> None:
        """put_coils and get_coils reject free, fixed, empty, or shared extra depends_on without mutation."""
        q = np.linspace(0.0, 1.0, 12, endpoint=False)
        curve = _make_fourier_curve(q, order=2, seed=101)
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
                target = [Coil(curve, Current(1.0e5, depends_on=[extra]))]
                with self.assertRaises(NotImplementedError):
                    put_coils(target)
                before_curve = np.array(curve.x, copy=True)
                with self.assertRaises(ValueError):
                    get_coils(model, params, target)
                np.testing.assert_array_equal(np.asarray(curve.x), before_curve)
        np.testing.assert_array_equal(np.asarray(extra_free.x), np.array([42.0, 99.0, -7.0]))

    def test_empty_coils_order_zero_device_cpu_and_zero_child_residue(self) -> None:
        """Empty coils, order-0 curves, invalid inputs, and temporary Optimizable child detachment behave cleanly."""
        model_empty, params_empty = put_coils([])
        self.assertEqual(model_empty.num_coils, 0)
        self.assertEqual(model_empty.n_free_dofs, 0)
        self.assertEqual(eval_coils(model_empty, params_empty), ())
        self.assertEqual(eval_coils_in_order(model_empty, params_empty), ())
        pts = np.zeros((5, 3), dtype=np.float64)
        np.testing.assert_array_equal(
            np.asarray(biot_savart_B_coils(pts, model_empty, params_empty)), np.zeros((5, 3))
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
        one_pt = np.array([[1.0, 0.5, -0.5]], dtype=np.float64)
        np.testing.assert_array_equal(np.asarray(biot_savart_B_coils(one_pt, model_cpu, params_cpu)), np.zeros((1, 3)))
        vmap_cpu = jax.vmap(biot_savart_B_coils, in_axes=(None, None, 0))(
            one_pt, model_cpu, JaxCoilParams(free_dofs=params_cpu.free_dofs[None, :])
        )
        np.testing.assert_array_equal(np.asarray(vmap_cpu), np.zeros((1, 1, 3)))

        for bad_order in (0, 4):
            with self.assertRaises(ValueError):
                put_coils([coil0], max_deriv_order=bad_order)
        with self.assertRaises(TypeError):
            put_coils([c0])  # type: ignore[list-item]

        self.assertEqual(to_device_i32([0, 1, 2], device="cpu").dtype, jnp.int32)
        self.assertEqual(to_device_bool([True, False, True], device="cpu").dtype, jnp.bool_)
        for overflow_val in (2**31, -(2**31) - 1):
            with self.assertRaises(OverflowError):
                to_device_i32([overflow_val])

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

    def test_jit_grad_taylor_convergence_and_vjp_parity(self) -> None:
        """JIT-compiled value_and_grad through biot_savart_B_coils matches native B_vjp and passes 2nd-order Taylor tests."""
        base_curves, base_currents, ma, nfp, _ = get_data("ncsx", coil_order=4, points_per_period=4)
        coils = coils_via_symmetries(base_curves, base_currents, nfp, True)
        points = np.asarray(ma.gamma()[:8], dtype=np.float64) + np.array([0.04, 0.02, -0.03])
        bs = BiotSavart(coils).set_points(points)
        model, params = put_coils(coils)

        def loss_fn(p: JaxCoilParams) -> jax.Array:
            b = biot_savart_B_coils(points, model, p)
            return 0.5 * jnp.sum(b * b)

        val, grad_p = jax.jit(jax.value_and_grad(loss_fn))(params)
        b_ref = bs.B()
        np.testing.assert_allclose(np.asarray(grad_p.free_dofs), bs.B_vjp(b_ref)(bs), rtol=1e-11, atol=1e-12)
        self.assertAlmostEqual(float(val), 0.5 * float(np.sum(b_ref * b_ref)), places=8)

        direction = 0.05 * np.random.default_rng(101).normal(size=model.n_free_dofs)
        for idx in _current_free_indices(coils):
            direction[idx] *= 1e5
        direction_jax = jnp.asarray(direction)
        directional_deriv = float(jnp.dot(grad_p.free_dofs, direction_jax))

        prev_err = np.inf
        for eps in 0.5 ** np.arange(3, 10):
            vp = float(loss_fn(JaxCoilParams(free_dofs=params.free_dofs + eps * direction_jax)))
            vm = float(loss_fn(JaxCoilParams(free_dofs=params.free_dofs - eps * direction_jax)))
            err = abs((vp - vm) / (2.0 * eps) - directional_deriv)
            if np.isfinite(prev_err):
                self.assertLess(err, 0.27 * prev_err)
            prev_err = err
        self.assertLess(prev_err, 1e-6 * abs(directional_deriv))

    def test_biot_savart_B_coils_slicing_vmap_grad_and_hvp(self) -> None:
        """biot_savart_B_coils skips unused >1st curve derivs and composes with vmap, vmap(grad), and rev-over-rev HVP."""
        q = np.linspace(0.0, 1.0, 24, endpoint=False)
        coils = [
            Coil(_make_fourier_curve(q, order=2, seed=201), Current(1.2e4)),
            Coil(RotatedCurve(_make_fourier_curve(q, order=2, seed=205), -0.3, False), Current(0.7e4)),
            Coil(RotatedCurve(_make_fourier_curve(q, order=3, seed=202), 0.5, True), Current(-0.9e4)),
        ]
        points = _points_away_from_coils(coils, seed=203, n_points=9)
        m1, p1 = put_coils(coils, max_deriv_order=1, device="cpu")
        m3, p3 = put_coils(coils, max_deriv_order=3, device="cpu")
        self.assertEqual(len(m3.groups), 2)
        self.assertTrue(m3.groups[0].shared_basis)
        self.assertEqual(len(m3.groups[0].coil_indices), 2)

        # Compiled FLOPs for biot_savart_B_coils must match between max_deriv_order=1 and 3.
        cost1 = jax.jit(lambda p: biot_savart_B_coils(points, m1, p)).lower(p1).compile().cost_analysis()
        cost3 = jax.jit(lambda p: biot_savart_B_coils(points, m3, p)).lower(p3).compile().cost_analysis()
        cost1 = cost1[0] if isinstance(cost1, list) else cost1
        cost3 = cost3[0] if isinstance(cost3, list) else cost3
        self.assertEqual(float(cost3.get("flops", -1.0)), float(cost1.get("flops", -2.0)))
        np.testing.assert_allclose(
            np.asarray(biot_savart_B_coils(points, m3, p3)),
            np.asarray(biot_savart_B_coils(points, m1, p1)),
            rtol=1e-14,
            atol=1e-15,
        )

        # Batched vmap (both lambda and direct in_axes), vmap(grad), and reverse-over-reverse HVP.
        rng = np.random.default_rng(54)
        batch_size = 4
        offsets = rng.normal(scale=0.02, size=(batch_size, m3.n_free_dofs))
        for idx in _current_free_indices(coils):
            offsets[:, idx] *= 1e3
        batched_dofs = p3.free_dofs[None, :] + jnp.asarray(offsets)
        batched_p = JaxCoilParams(free_dofs=batched_dofs)

        batched_b = jax.vmap(lambda p, m: biot_savart_B_coils(points, m, p), in_axes=(0, None))(batched_p, m3)
        batched_b_direct = jax.vmap(biot_savart_B_coils, in_axes=(None, None, 0))(points, m3, batched_p)
        self.assertEqual(batched_b.shape, (batch_size, points.shape[0], 3))
        np.testing.assert_allclose(np.asarray(batched_b_direct), np.asarray(batched_b), rtol=1e-14, atol=1e-15)

        def loss(p: JaxCoilParams) -> jax.Array:
            b = biot_savart_B_coils(points, m3, p)
            return 0.5 * jnp.sum(b * b)

        vg = jax.jit(jax.vmap(jax.grad(loss)))(batched_p)
        for idx in range(batch_size):
            single_p = JaxCoilParams(free_dofs=batched_dofs[idx])
            np.testing.assert_allclose(
                np.asarray(batched_b[idx]), np.asarray(biot_savart_B_coils(points, m3, single_p)), rtol=1e-13, atol=1e-14
            )
            np.testing.assert_allclose(
                np.asarray(vg.free_dofs[idx]), np.asarray(jax.grad(loss)(single_p).free_dofs), rtol=1e-13, atol=1e-14
            )

        tangent = jnp.asarray(0.01 * np.random.default_rng(204).standard_normal(m3.n_free_dofs))
        hvp = jax.jit(jax.grad(lambda p: jnp.dot(jax.grad(loss)(p).free_dofs, tangent)))(p3)
        eps = 1e-6
        fd_hvp = (
            jax.grad(loss)(JaxCoilParams(free_dofs=p3.free_dofs + eps * tangent)).free_dofs
            - jax.grad(loss)(JaxCoilParams(free_dofs=p3.free_dofs - eps * tangent)).free_dofs
        ) / (2.0 * eps)
        np.testing.assert_allclose(
            np.asarray(hvp.free_dofs), np.asarray(fd_hvp), rtol=1e-6, atol=1e-8 * float(jnp.max(jnp.abs(fd_hvp)))
        )

        # Empty model still validates malformed params.free_dofs shape.
        m_empty, _ = put_coils([])
        with self.assertRaises(ValueError):
            biot_savart_B_coils(points, m_empty, JaxCoilParams(free_dofs=jnp.zeros(2)))

    def test_get_coils_round_trip_and_mismatch_validation(self) -> None:
        """put_coils isolates from host mutations and get_coils writes back valid params or raises before mutating."""
        q1 = np.linspace(0.0, 1.0, 14, endpoint=False)
        q2 = np.linspace(0.0, 1.0, 18, endpoint=False)
        c1 = _make_fourier_curve(q1, order=2, seed=61)
        c2 = _make_fourier_curve(q2, order=3, seed=62)
        c1.fix(0)
        i1, i2 = Current(1.0e4), Current(-0.5e4)
        coils = [Coil(c1, i1), Coil(RotatedCurve(c2, 0.2, True), i2)]
        points = _points_away_from_coils(coils, seed=63)

        model, params = put_coils(coils)
        curr_idx_1, curr_idx_2 = _current_free_indices(coils)
        orig_x = _snapshot_root_x(coils)
        orig_gamma_c1 = c1.gamma().copy()
        orig_b = BiotSavart(coils).set_points(points).B().copy()

        # Model/params remain insulated from later native host mutations.
        c1.x = c1.x + 0.05
        i1.x = [2.5e4]
        np.testing.assert_array_equal(np.asarray(params.free_dofs), orig_x)
        np.testing.assert_allclose(
            np.asarray(biot_savart_B_coils(points, model, params)), orig_b, rtol=1e-13, atol=1e-14
        )

        # Apply new params via get_coils and check C++ caches update.
        new_free = orig_x + 0.03 * np.random.default_rng(64).normal(size=orig_x.shape)
        new_free[curr_idx_1], new_free[curr_idx_2] = 1.8e4, -0.9e4
        new_params = JaxCoilParams(free_dofs=jnp.asarray(new_free))
        expected_b = np.asarray(biot_savart_B_coils(points, model, new_params))

        updated_coils = get_coils(model, new_params, coils)
        self.assertEqual(len(updated_coils), 2)
        np.testing.assert_allclose(
            c1.gamma(), np.asarray(eval_coils_in_order(model, new_params)[0][0]), rtol=1e-13, atol=1e-14
        )
        self.assertFalse(np.allclose(c1.gamma(), orig_gamma_c1))
        self.assertAlmostEqual(i1.get_value(), 1.8e4, places=10)
        self.assertAlmostEqual(i2.get_value(), -0.9e4, places=10)
        np.testing.assert_allclose(BiotSavart(coils).set_points(points).B(), expected_b, rtol=1e-13, atol=1e-14)

        # Mismatched free/fixed mask, coil count, or param width must raise ValueError BEFORE mutating coils.
        snapshot_gamma = c1.gamma().copy()
        c1.unfix(0)
        try:
            with self.assertRaises(ValueError):
                get_coils(model, params, coils)
            np.testing.assert_allclose(c1.gamma(), snapshot_gamma, rtol=0.0, atol=0.0)
        finally:
            c1.fix(0)
        with self.assertRaises(ValueError):
            get_coils(model, params, coils[:1])
        with self.assertRaises(ValueError):
            get_coils(model, JaxCoilParams(free_dofs=jnp.zeros(model.n_free_dofs + 1)), coils)

    def test_get_coils_positional_layout_reverse_creation_order(self) -> None:
        """get_coils maps parameters by coil position even when target objects are created in reverse order."""
        q = np.linspace(0.0, 1.0, 14, endpoint=False)
        c_a = _make_fourier_curve(q, order=2, seed=141)
        c_b = _make_fourier_curve(q, order=2, seed=142)
        coeffs_a, coeffs_b = np.array(c_a.local_full_x, copy=True), np.array(c_b.local_full_x, copy=True)
        model, params = put_coils([Coil(c_a, Current(1.2e4)), Coil(c_b, Current(-0.7e4))])

        # Rebuild both coils in reverse creation order: coil_b_new before coil_a_new.
        c_b_new, i_b_new = _make_fourier_curve(q, order=2, seed=999), Current(-0.7e4)
        coil_b_new = Coil(c_b_new, i_b_new)
        c_a_new, i_a_new = _make_fourier_curve(q, order=2, seed=998), Current(1.2e4)
        coil_a_new = Coil(c_a_new, i_a_new)
        target = [coil_a_new, coil_b_new]

        shift = 0.03
        updated = get_coils(model, JaxCoilParams(free_dofs=params.free_dofs + shift), target)
        self.assertEqual(updated, target)
        self.assertIs(updated[0], coil_a_new)
        self.assertIs(updated[1], coil_b_new)
        np.testing.assert_allclose(c_a_new.local_full_x, coeffs_a + shift, rtol=1e-15, atol=1e-15)
        np.testing.assert_allclose(c_b_new.local_full_x, coeffs_b + shift, rtol=1e-15, atol=1e-15)
        self.assertAlmostEqual(i_a_new.get_value(), 1.2e4 + shift, places=8)
        self.assertAlmostEqual(i_b_new.get_value(), -0.7e4 + shift, places=8)

        # Per-slot random perturbations must reproduce native BiotSavart.
        perturbed = JaxCoilParams(
            free_dofs=params.free_dofs + jnp.asarray(0.02 * np.random.default_rng(143).normal(size=model.n_free_dofs))
        )
        get_coils(model, perturbed, target)
        points = _points_away_from_coils(target, seed=144)
        np.testing.assert_allclose(
            np.asarray(biot_savart_B_coils(points, model, perturbed)),
            BiotSavart(target).set_points(points).B(),
            rtol=1e-13,
            atol=1e-14,
        )

    def test_get_coils_rejects_structural_mismatch_without_mutation(self) -> None:
        """get_coils rejects unsupported curves, changed rotations/scales, and shifted quadpoints without mutating targets."""
        q = np.linspace(0.0, 1.0, 16, endpoint=False)
        c_xyz = _make_fourier_curve(q, order=1, seed=151)
        rz = CurveRZFourier(q, 4, 1, True)
        self.assertEqual(int(rz.local_full_dof_size), int(c_xyz.local_full_dof_size))
        self.assertTrue(rz.local_dofs_free_status.all())

        cases = (
            ("rz_same_width", [Coil(c_xyz, Current(1.0e4))], [Coil(rz, Current(1.0e4))]),
            (
                "rot_angle",
                [Coil(RotatedCurve(_make_fourier_curve(q, order=2, seed=152), 0.2, True), Current(1.0e4))],
                [Coil(RotatedCurve(_make_fourier_curve(q, order=2, seed=152), 0.4, True), Current(1.0e4))],
            ),
            (
                "rot_flip",
                [Coil(RotatedCurve(_make_fourier_curve(q, order=2, seed=152), 0.2, True), Current(1.0e4))],
                [Coil(RotatedCurve(_make_fourier_curve(q, order=2, seed=152), 0.2, False), Current(1.0e4))],
            ),
            (
                "current_scale",
                [Coil(_make_fourier_curve(q, order=2, seed=153), ScaledCurrent(Current(1.0e4), 2.0))],
                [Coil(_make_fourier_curve(q, order=2, seed=153), ScaledCurrent(Current(1.0e4), 3.0))],
            ),
            (
                "shifted_quadpoints",
                [Coil(_make_fourier_curve(q, order=2, seed=154), Current(1.0e4))],
                [Coil(_make_fourier_curve(q + 0.3 / q.shape[0], order=2, seed=154), Current(1.0e4))],
            ),
        )
        for label, src_coils, bad_target in cases:
            with self.subTest(mismatch=label):
                model, params = put_coils(src_coils)
                _assert_get_coils_rejected_without_mutation(self, model, params, bad_target)

        # Mutated fixed curve DOFs or fixed currents (Python or C++ set_dofs) must fail BEFORE mutating free DOFs.
        c_free = _make_fourier_curve(q, order=2, seed=155)
        c_fixed = _make_fourier_curve(q, order=2, seed=156)
        c_fixed.fix(0)
        i_free, i_fixed = Current(1.0e4), Current(-2.0e4)
        i_fixed.fix_all()
        fixed_coils = [Coil(c_free, i_free), Coil(c_fixed, i_fixed)]
        m_fix, p_fix = put_coils(fixed_coils)
        shifted_params = JaxCoilParams(free_dofs=p_fix.free_dofs + 0.25)

        orig_fixed_dof = float(c_fixed.get(0))
        c_fixed.set(0, orig_fixed_dof + 0.1)
        try:
            _assert_get_coils_rejected_without_mutation(self, m_fix, shifted_params, fixed_coils)
        finally:
            c_fixed.set(0, orig_fixed_dof)

        i_fixed.set(0, -1.5e4)
        try:
            _assert_get_coils_rejected_without_mutation(self, m_fix, shifted_params, fixed_coils)
        finally:
            i_fixed.set(0, -2.0e4)

        sopp.Current.set_dofs(i_fixed, [-1.2e4])
        try:
            _assert_get_coils_rejected_without_mutation(self, m_fix, shifted_params, fixed_coils)
        finally:
            sopp.Current.set_dofs(i_fixed, [-2.0e4])

    def test_biot_savart_empty_model_two_device_placement(self) -> None:
        """Empty and non-empty JaxCoilModel eval/grad follow explicit device even with locked default device."""
        script = textwrap.dedent(
            """
            import numpy as np
            import jax
            from simsopt.field import Coil, Current
            from simsopt.geo import CurveXYZFourier
            from simsopt.jax.coils import biot_savart_B_coils, get_coils, put_coils

            def check_dev(arr, label):
                if arr.device != dev1:
                    raise AssertionError((label, arr.device, dev1))

            dev0, dev1 = jax.devices("cpu")[:2]
            jax.config.update("jax_default_device", dev0)
            model, params = put_coils([], device=dev1)
            check_dev(params.free_dofs, "params")
            pts = np.zeros((2, 3), dtype=np.float64)
            b_host = biot_savart_B_coils(pts, model, params)
            check_dev(b_host, "host")
            b_dev = biot_savart_B_coils(jax.device_put(pts, dev1), model, params)
            check_dev(b_dev, "dev")
            jitted = jax.jit(biot_savart_B_coils)
            for shape in ((0, 3), (2, 3)):
                pts_dev = jax.device_put(np.zeros(shape, dtype=np.float64), dev1)
                b_jit = jitted(pts_dev, model, params)
                check_dev(b_jit, shape)
                np.testing.assert_array_equal(np.asarray(b_jit), np.zeros(shape))
            np.testing.assert_array_equal(np.asarray(b_host), np.zeros((2, 3)))
            np.testing.assert_array_equal(np.asarray(b_dev), np.zeros((2, 3)))

            c = CurveXYZFourier(16, 1)
            c.set("xc(0)", 1.0)
            c.set("xc(1)", 0.3)
            c.set("zs(1)", 0.3)
            coils = [Coil(c, Current(1e5))]
            m_full, p_full = put_coils(coils, device=dev1)
            surf_pts = np.array([[1.1, 0.0, 0.05], [0.9, 0.1, -0.05]], dtype=np.float64)

            @jax.jit
            def objective(p):
                b = biot_savart_B_coils(surf_pts, m_full, p)
                return jax.numpy.mean(jax.numpy.sum(b**2, axis=-1))

            val, grad = jax.value_and_grad(objective)(p_full)
            check_dev(val, "val")
            check_dev(grad.free_dofs, "grad")
            get_coils(m_full, p_full, coils)
            """
        )
        env = os.environ.copy()
        env["XLA_FLAGS"] = (env.get("XLA_FLAGS", "").strip() + " --xla_force_host_platform_device_count=2").strip()
        env["JAX_PLATFORMS"] = "cpu"
        result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=300)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_coilparams_aligned_numpy_async_mutation_safety(self) -> None:
        """JaxCoilParams snapshots aligned NumPy free DOFs before asynchronous dispatch reads them."""
        q = np.linspace(0.0, 1.0, 16, endpoint=False)
        coils = [Coil(_make_fourier_curve(q, order=16, seed=103), Current(1.0e5))]
        model, params = put_coils(coils)
        points = _points_away_from_coils(coils, seed=104)
        expected = np.asarray(biot_savart_B_coils(points, model, JaxCoilParams(free_dofs=jnp.array(params.free_dofs))))
        # Warm compilation so the measured call only performs the async transfer.
        np.asarray(biot_savart_B_coils(points, model, params))
        n = model.n_free_dofs
        base = np.array(params.free_dofs, copy=True)
        storage = np.empty(2 * n + 8, dtype=np.float64)
        offset = (64 - (storage.ctypes.data % 64)) % 64 // 8
        buf = storage[offset : offset + n]
        buf[:] = base
        self.assertEqual(buf.ctypes.data % 64, 0)
        np_params = JaxCoilParams(free_dofs=buf)
        self.assertIsNot(_copy_numpy_leaves(np_params).free_dofs, buf)
        self.assertIs(_copy_numpy_leaves(model), model)
        self.assertIs(_copy_numpy_leaves(params), params)
        result = biot_savart_B_coils(points, model, np_params)
        buf[:] = base + 1.0e7
        np.testing.assert_allclose(np.asarray(result), expected, rtol=1e-13, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
