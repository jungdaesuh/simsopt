"""Physics and regression tests for ``simsopt.jax.coils`` PyTree packing and evaluation."""

from __future__ import annotations

import gc
import unittest

import jax
import jax.numpy as jnp
import numpy as np

import simsoptpp as sopp
from simsopt._core.optimizable import Optimizable
from simsopt.configs import get_data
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
from simsopt.geo.curvexyzfourier import CurveXYZFourier, JaxCurveXYZFourier
from simsopt.jax._device import to_device_bool, to_device_i32
from simsopt.jax.coils import (
    JaxCoilModel,
    JaxCoilParams,
    eval_coil_group,
    eval_coils,
    eval_coils_in_order,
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


class TestCoilsPyTreeAndParity(unittest.TestCase):
    """Tests for geometry parity, DOF deduplication, and PyTree compatibility."""

    def _assert_coils_parity(
        self,
        coils: list[Coil],
        model: JaxCoilModel,
        params: JaxCoilParams,
        *,
        max_deriv_order: int = 1,
    ) -> None:
        """Assert eval_coils_in_order matches native curve derivatives and currents."""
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

    def test_ncsx_symmetries_flip_modes_parity(self) -> None:
        """NCSX coils built via symmetries match native curve derivatives up to 3rd order."""
        base_curves, base_currents, _, nfp, _ = get_data("ncsx", coil_order=8, points_per_period=6)

        for stellsym in (False, True):
            with self.subTest(stellsym=stellsym):
                coils = coils_via_symmetries(base_curves, base_currents, nfp, stellsym)
                root = Optimizable(depends_on=coils)
                try:
                    expected_x = np.array(root.x, copy=True)
                    expected_dof_size = root.dof_size
                finally:
                    for parent in dict.fromkeys(root.parents):
                        parent._remove_child(root)

                model, params = put_coils(coils, max_deriv_order=3)
                self.assertEqual(model.num_coils, len(coils))
                self.assertEqual(model.n_free_dofs, expected_dof_size)
                np.testing.assert_array_equal(np.asarray(params.free_dofs), expected_x)
                self._assert_coils_parity(coils, model, params, max_deriv_order=3)

    def test_nested_rotated_and_jax_curves(self) -> None:
        """Nested RotatedCurve layers, JaxCurveXYZFourier, and ScaledCurrent match native geometry."""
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
        self._assert_coils_parity(coils, model, params, max_deriv_order=2)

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
        self._assert_coils_parity(coils, model, params)

    def test_shared_current_across_groups_and_shared_curve_dofs(self) -> None:
        """Shared curve and current DOFs propagate consistently across groups."""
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
        root = Optimizable(depends_on=coils)
        try:
            model, params = put_coils(coils)
            self.assertEqual(len(model.groups), 2)
            self.assertEqual(model.n_free_dofs, root.dof_size)
            self.assertEqual(model.n_free_dofs, c1.dof_size + shared_curr.dof_size)
            np.testing.assert_array_equal(np.asarray(params.free_dofs), root.x)

            delta = np.linspace(-0.01, 0.02, model.n_free_dofs)
            for idx in _current_free_indices(coils):
                delta[idx] = 350.0
            root.x = root.x + delta
            perturbed_params = JaxCoilParams(free_dofs=params.free_dofs + jnp.asarray(delta))
            self._assert_coils_parity(coils, model, perturbed_params)
        finally:
            for parent in dict.fromkeys(root.parents):
                parent._remove_child(root)

    def test_all_fixed_partial_fixed_scaled_and_current_sum(self) -> None:
        """Mixed free/fixed masks, linear current expressions, and all-fixed zero-DOF graphs evaluate and differentiate."""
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

        model, params = put_coils(coils)
        self._assert_coils_parity(coils, model, params)

        def geom_obj(m: JaxCoilModel, p: JaxCoilParams) -> jax.Array:
            total = jnp.asarray(0.0, dtype=jnp.float64)
            for gam, _, cur in eval_coils(m, p):
                total = total + 0.5 * jnp.sum(gam * gam) + 1e-6 * jnp.sum(cur * cur)
            return total

        self.assertEqual(jax.jit(jax.grad(geom_obj, argnums=1))(model, params).free_dofs.shape, params.free_dofs.shape)

        # Fix everything so n_free_dofs == 0.
        for opt in (c1, i_free_a, i_free_b):
            opt.fix_all()
        model_fixed, params_fixed = put_coils(coils)
        self.assertEqual(model_fixed.n_free_dofs, 0)
        self.assertEqual(params_fixed.free_dofs.shape, (0,))
        self.assertEqual(jax.jit(jax.grad(geom_obj, argnums=1))(model_fixed, params_fixed).free_dofs.shape, (0,))

    def test_put_coils_uses_live_cpp_current_values(self) -> None:
        """put_coils packs live Current.get_value() after direct C++ set_dofs and rejects divergent shared DOFs."""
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
                model, params = put_coils([Coil(curve, curr)])
                _, _, cur_val = eval_coils_in_order(model, params)[0]
                self.assertAlmostEqual(float(cur_val), 2.5e4, places=8)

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
            with self.subTest(extra_kind=label), self.assertRaises(NotImplementedError):
                put_coils([Coil(curve, Current(1.0e5, depends_on=[extra]))])
        np.testing.assert_array_equal(np.asarray(extra_free.x), np.array([42.0, 99.0, -7.0]))

    def test_empty_coils_order_zero_device_cpu_and_zero_child_residue(self) -> None:
        """Empty coils, order-0 curves, invalid inputs, and temporary Optimizable child detachment behave cleanly."""
        model_empty, params_empty = put_coils([])
        self.assertEqual(model_empty.num_coils, 0)
        self.assertEqual(model_empty.n_free_dofs, 0)
        self.assertEqual(eval_coils(model_empty, params_empty), ())
        self.assertEqual(eval_coils_in_order(model_empty, params_empty), ())

        q = np.linspace(0.0, 1.0, 10, endpoint=False)
        c0 = _make_fourier_curve(q, order=0, seed=80)
        coil0 = Coil(c0, Current(500.0))
        model_cpu, params_cpu = put_coils([coil0], device="cpu")
        gam0, gamd0, cur0 = eval_coil_group(model_cpu.groups[0], params_cpu)
        np.testing.assert_allclose(np.asarray(gam0[0]), c0.gamma(), rtol=1e-13)
        np.testing.assert_allclose(np.asarray(gamd0[0]), c0.gammadash(), atol=1e-14)
        self.assertAlmostEqual(float(cur0[0]), 500.0, places=10)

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
            put_coils(coils)
            after_put = _live_child_counts(coils)
        finally:
            if was_enabled:
                gc.enable()
        self.assertEqual(after_put, before)


if __name__ == "__main__":
    unittest.main()
