"""
Parity and edge-case tests for the faster BoozerLS solve path: the matrix-free
implicit-differentiation VJP, the opt-in Chord-Newton warm start, and the OpenMP
C++ kernels for the Boozer residual, the volume Hessian and Biot-Savart.
"""
import hashlib
import importlib.util
import io
import json
import math
import os
import shutil
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
from scipy import constants
import simsoptpp as sopp

from simsopt.configs.zoo import get_data
from simsopt.field.biotsavart import BiotSavart
from simsopt.field.coil import Coil, Current
from simsopt.field.magneticfield import MagneticFieldSum
from simsopt.geo.boozersurface import CHORD_NEWTON_ABORT_REASONS, BoozerSurface
from simsopt.geo.curvexyzfourier import CurveXYZFourier
from simsopt.geo.surfaceobjectives import (
    Area,
    BoozerResidual,
    Iotas,
    MajorRadius,
    MinorRadius,
    NonQuasiSymmetricRatio,
    Volume,
    VolumeBoozer,
    _boozer_lsqgrad_vjp_from_residual_state,
    _nan_boozer_derivative,
    boozer_lsqgrad_dcoils_vjp,
    boozer_surface_dlsqgrad_dcoils_vjp,
    boozer_surface_residual,
    boozer_surface_residual_dB,
)
from simsopt.geo.surfacexyztensorfourier import SurfaceXYZTensorFourier
from simsopt.objectives.utilities import QuadraticPenalty
from .surface_test_helpers import get_boozer_surface, get_surface


def _make_giuliani_problem(*, optimize_G=True, weight_inv_modB=True, label_name="Volume",
                           chord_newton_warmstart=None, verbose=False):
    """A converged BoozerLS surface on the Giuliani coils; chord_newton_warmstart=None leaves the option at its default."""
    _, _, ma, nfp, bs = get_data("giuliani")
    if not optimize_G:
        for coil in bs.coils:
            coil.current.fix_all()
    s = get_surface("SurfaceXYZTensorFourier", True, nfp=nfp)
    s.fit_to_curve(ma, 0.1)
    label = Volume(s) if label_name == "Volume" else Area(s)
    G0 = None
    if optimize_G:
        # Ampere's law: G = mu_0 * (total current linked by the torus)
        G0 = sum(abs(c.current.get_value()) for c in bs.coils) * constants.mu_0
    options = {"verbose": verbose, "weight_inv_modB": weight_inv_modB, "bfgs_tol": 1e-10, "newton_tol": 1e-11}
    if chord_newton_warmstart is not None:
        options["chord_newton_warmstart"] = chord_newton_warmstart
    booz = BoozerSurface(bs, s, label, label.J(), constraint_weight=1.0, options=options)
    res = booz.run_code(0.4, G=G0)
    if not res["success"]:
        raise RuntimeError(f"Initial Giuliani solve failed: {res}")
    return bs, s, booz, res


def _relative_error(a, ref):
    return float(np.linalg.norm(a - ref)) / max(float(np.linalg.norm(ref)), 1e-30)


class MatrixFreeBoozerVJPParityTests(unittest.TestCase):
    def test_matrix_free_vjp_matches_dense_reference(self):
        rng = np.random.default_rng(12345)
        for optimize_G in (True, False):
            for weight_inv_modB in (True, False):
                with self.subTest(optimize_G=optimize_G, weight_inv_modB=weight_inv_modB):
                    bs, s, booz, res = _make_giuliani_problem(optimize_G=optimize_G,
                                                              weight_inv_modB=weight_inv_modB)
                    iota, G = res["iota"], res["G"]
                    lm = rng.standard_normal(s.get_dofs().size + (2 if optimize_G else 1))

                    # Dense reference, built from the full mixed second-derivative tensors.
                    num_points = 3 * s.quadpoints_phi.size * s.quadpoints_theta.size
                    r, dr_dB, dr_ds, d2r_dsdB, d2r_dsdgradB = boozer_surface_residual_dB(
                        s, iota, G, bs, derivatives=1, weight_inv_modB=weight_inv_modB)
                    ref = _boozer_lsqgrad_vjp_from_residual_state(
                        lm, bs, r, dr_dB, dr_ds, d2r_dsdB, d2r_dsdgradB, np.sqrt(num_points))(bs)

                    fresh = boozer_surface_dlsqgrad_dcoils_vjp(lm, booz, iota, G, weight_inv_modB=weight_inv_modB)(bs)
                    # The field is still evaluated on the surface from the reference call above.
                    ready = boozer_lsqgrad_dcoils_vjp(lm, s, iota, G, bs, weight_inv_modB=weight_inv_modB,
                                                      field_ready=True)(bs)
                    self.assertLess(_relative_error(fresh, ref), 1e-13)
                    self.assertLess(_relative_error(ready, ref), 1e-13)

    def test_matrix_free_vjp_rejects_bad_lm_shape_before_moving_points(self):
        bs, s, booz, res = _make_giuliani_problem()
        nsurfdofs = s.get_dofs().size
        sentinel = np.array([[1.25, 0.0, 0.0]])
        bs.set_points(sentinel)
        for bad_lm in (np.ones(nsurfdofs + 1), np.ones((nsurfdofs + 2, 1))):
            with self.subTest(shape=bad_lm.shape):
                with self.assertRaises(ValueError):
                    boozer_surface_dlsqgrad_dcoils_vjp(bad_lm, booz, res["iota"], res["G"], weight_inv_modB=True)
                np.testing.assert_array_equal(bs.get_points_cart_ref(), sentinel)


class ChordNewtonWarmStartTests(unittest.TestCase):
    def test_chord_newton_is_off_by_default(self):
        bs, s, booz, res0 = _make_giuliani_problem()
        self.assertFalse(booz.options["chord_newton_warmstart"])
        bs.x = bs.x + 1e-4 * np.random.default_rng(101).standard_normal(bs.x.shape)
        with (
            patch.object(booz, "_minimize_boozer_penalty_constraints_chord_newton",
                         wraps=booz._minimize_boozer_penalty_constraints_chord_newton) as chord_spy,
            patch.object(booz, "minimize_boozer_penalty_constraints_LBFGS",
                         wraps=booz.minimize_boozer_penalty_constraints_LBFGS) as lbfgs_spy,
        ):
            res = booz.run_code(res0["iota"], G=res0["G"])
        self.assertTrue(res["success"])
        self.assertEqual(chord_spy.call_count, 0)
        self.assertEqual(lbfgs_spy.call_count, 1)

    def test_non_bool_option_is_rejected(self):
        _, _, ma, nfp, bs = get_data("giuliani")
        s = get_surface("SurfaceXYZTensorFourier", True, nfp=nfp)
        s.fit_to_curve(ma, 0.1)
        label = Volume(s)
        for bad in (1, "yes", None):
            with self.subTest(value=bad):
                with self.assertRaises(ValueError):
                    BoozerSurface(bs, s, label, label.J(), constraint_weight=1.0,
                                  options={"chord_newton_warmstart": bad})

    def test_chord_newton_skips_bfgs_and_matches_cold_solve(self):
        rng = np.random.default_rng(2026)
        for optimize_G in (True, False):
            for weight_inv_modB in (True, False):
                with self.subTest(optimize_G=optimize_G, weight_inv_modB=weight_inv_modB):
                    bs_warm, s_warm, booz_warm, res0 = _make_giuliani_problem(
                        optimize_G=optimize_G, weight_inv_modB=weight_inv_modB, chord_newton_warmstart=True)
                    bs_cold, s_cold, booz_cold, _ = _make_giuliani_problem(
                        optimize_G=optimize_G, weight_inv_modB=weight_inv_modB)

                    delta = 1e-4 * rng.standard_normal(bs_warm.x.shape)
                    bs_warm.x = bs_warm.x + delta
                    bs_cold.x = bs_cold.x + delta
                    res_cold = booz_cold.run_code(res0["iota"], G=res0["G"])
                    self.assertTrue(res_cold["success"])

                    with patch.object(booz_warm, "minimize_boozer_penalty_constraints_LBFGS",
                                      wraps=booz_warm.minimize_boozer_penalty_constraints_LBFGS) as lbfgs_spy:
                        res_warm = booz_warm.run_code(res0["iota"], G=res0["G"])
                    self.assertEqual(lbfgs_spy.call_count, 0)

                    self.assertTrue(res_warm["success"])
                    self.assertLessEqual(res_warm["iter"], 1)
                    self.assertLessEqual(float(np.linalg.norm(res_warm["jacobian"])), 1e-11)
                    self.assertAlmostEqual(res_warm["iota"], res_cold["iota"], places=9)
                    if optimize_G:
                        self.assertAlmostEqual(res_warm["G"], res_cold["G"], places=9)
                    self.assertLess(float(np.linalg.norm(s_warm.x - s_cold.x, ord=np.inf)), 1e-9)

                    for make in (lambda b, f: Iotas(b), NonQuasiSymmetricRatio, BoozerResidual):
                        obj_w, obj_c = make(booz_warm, bs_warm), make(booz_cold, bs_cold)
                        self.assertAlmostEqual(obj_w.J(), obj_c.J(), places=10)
                        gw, gc = obj_w.dJ(), obj_c.dJ()
                        # BoozerResidual vanishes at this surface, so its gradient is compared
                        # against an absolute floor instead of its own size.
                        if float(np.linalg.norm(gc)) < 1e-12:
                            self.assertLess(float(np.linalg.norm(gw - gc)), 1e-12)
                        else:
                            self.assertLess(_relative_error(gw, gc), 1e-8)

    def test_chord_newton_non_descent_factor_falls_back_from_unchanged_surface(self):
        bs, s, booz, res0 = _make_giuliani_problem(chord_newton_warmstart=True)
        bs.x = bs.x + 1e-4 * np.random.default_rng(7).standard_normal(bs.x.shape)
        # With U negated, -H^{-1} grad J points uphill, so the Chord-Newton step is rejected.
        P, L, U = booz.res["PLU"]
        dofs_before = s.get_dofs().copy()

        start_dofs = []
        lbfgs = booz.minimize_boozer_penalty_constraints_LBFGS

        def record_start(*args, **kwargs):
            start_dofs.append(s.get_dofs().copy())
            return lbfgs(*args, **kwargs)

        with (
            patch.object(booz, "_lookup_chord_plu", return_value=(P, L, -U)),
            patch.object(booz, "minimize_boozer_penalty_constraints_LBFGS", side_effect=record_start),
        ):
            res = booz.run_code(res0["iota"], G=res0["G"])
        self.assertTrue(res["success"])
        self.assertEqual(len(start_dofs), 1)
        np.testing.assert_array_equal(start_dofs[0], dofs_before)

    def test_chord_newton_keeps_the_accepted_factor_across_rejected_trials(self):
        bs, s, booz, res0 = _make_giuliani_problem(chord_newton_warmstart=True)
        accepted_coils, accepted_dofs = bs.x.copy(), s.x.copy()
        iota0, G0 = res0["iota"], res0["G"]
        accepted = booz._chord_cache[0]

        def fingerprint(entry):
            return [hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest() for a in (entry.x, *entry.PLU)]

        accepted_hashes = fingerprint(accepted)
        rng = np.random.default_rng(5150)

        # A collapsed trial fails and leaves a result without a factorization.
        bs.x = accepted_coils + 1e-4 * rng.standard_normal(accepted_coils.shape)
        failed = booz.run_code(iota0, G=G0, iota_collapse_fraction=0.3, iota_reference=10.0)
        self.assertFalse(failed["success"])
        self.assertNotIn("PLU", booz.res)
        # A Newton solve stopped before convergence keeps its improved iterate and factor, but
        # files nothing in the cache.
        bs.x = accepted_coils + 1e-4 * rng.standard_normal(accepted_coils.shape)
        unconverged = booz.minimize_boozer_penalty_constraints_newton(
            tol=1e-30, maxiter=1, constraint_weight=booz.constraint_weight, iota=iota0, G=G0)
        self.assertFalse(unconverged["success"])
        self.assertIsNotNone(unconverged["PLU"])
        self.assertEqual(len(booz._chord_cache), 1)

        # Trials that converge but are rejected by the caller, who restores the accepted surface,
        # iota and G before each new coil step.
        used = []
        chord = booz._minimize_boozer_penalty_constraints_chord_newton

        def record_factor(*args, **kwargs):
            used.append(kwargs["PLU"])
            return chord(*args, **kwargs)

        with (
            patch.object(booz, "_minimize_boozer_penalty_constraints_chord_newton", side_effect=record_factor),
            patch.object(booz, "minimize_boozer_penalty_constraints_LBFGS",
                         wraps=booz.minimize_boozer_penalty_constraints_LBFGS) as lbfgs_spy,
        ):
            for trial in range(5):
                s.x = accepted_dofs.copy()
                bs.x = accepted_coils + 2e-4 * (trial + 1) * rng.standard_normal(accepted_coils.shape)
                self.assertTrue(booz.run_code(iota0, G=G0)["success"])

        self.assertEqual(lbfgs_spy.call_count, 0)
        self.assertEqual(len(used), 5)
        for PLU in used:
            for M, M_accepted in zip(PLU, accepted.PLU):
                np.testing.assert_array_equal(M, M_accepted)
        self.assertEqual(fingerprint(accepted), accepted_hashes)

    def test_chord_newton_refreshes_a_stale_factor_once_and_reaches_cold_accuracy(self):
        bs, s_warm, booz_warm, res0 = _make_giuliani_problem(optimize_G=False, chord_newton_warmstart=True)
        s_cold = get_surface("SurfaceXYZTensorFourier", True, nfp=s_warm.nfp)
        s_cold.x = s_warm.x.copy()
        booz_cold = BoozerSurface(bs, s_cold, Volume(s_cold), booz_warm.targetlabel,
                                  constraint_weight=booz_warm.constraint_weight,
                                  options={"verbose": False, "bfgs_tol": 1e-10, "newton_tol": 1e-11})
        bs.x = bs.x + 5e-4 * np.random.default_rng(2026).standard_normal(bs.x.shape)
        res_cold = booz_cold.run_code(res0["iota"], G=res0["G"])
        self.assertTrue(res_cold["success"])

        # A factor scaled by 3 still gives descent steps, but each removes only about a third of
        # the gradient, so the 30 chord iterations end above the tolerance. One refresh to the
        # exact Hessian then converges in the extra iterations; without it BFGS would take over.
        P, L, U = booz_warm.res["PLU"]
        with (
            patch.object(booz_warm, "_lookup_chord_plu", return_value=(P, L, 3.0 * U)),
            patch.object(booz_warm, "minimize_boozer_penalty_constraints_LBFGS",
                         wraps=booz_warm.minimize_boozer_penalty_constraints_LBFGS) as lbfgs_spy,
        ):
            res_warm = booz_warm.run_code(res0["iota"], G=res0["G"])
        self.assertTrue(res_warm["success"])
        self.assertEqual(lbfgs_spy.call_count, 0)
        self.assertLess(float(np.linalg.norm(res_warm["jacobian"])), 1e-13)
        self.assertLess(float(np.linalg.norm(s_warm.x - s_cold.x, ord=np.inf)), 1e-10)

    def test_chord_newton_does_not_refresh_at_the_hard_iteration_limit(self):
        bs, s, booz, res0 = _make_giuliani_problem(chord_newton_warmstart=True)
        bs.x = bs.x + 1e-4 * np.random.default_rng(77).standard_normal(bs.x.shape)
        P, L, U = booz.res["PLU"]
        derivative_orders = []
        evaluate = booz.boozer_penalty_constraints_vectorized

        def record_order(x, derivatives=0, **kwargs):
            derivative_orders.append(derivatives)
            return evaluate(x, derivatives=derivatives, **kwargs)

        # The first step is not a descent step and no iteration is left after it, so a
        # refresh could not be used; the solve ends on accept_tol without a Hessian.
        with patch.object(booz, "boozer_penalty_constraints_vectorized", side_effect=record_order):
            ok, _, _ = booz._minimize_boozer_penalty_constraints_chord_newton(
                tol=1e-13, accept_tol=1e6, maxiter=1, max_total_iters=1, constraint_weight=booz.constraint_weight,
                iota=res0["iota"], G=res0["G"], PLU=(P, L, -U), weight_inv_modB=True)
        self.assertTrue(ok)
        self.assertNotIn(2, derivative_orders)

    def test_chord_newton_prints_its_abort_reason_only_when_verbose(self):
        bs, s, booz, res0 = _make_giuliani_problem(chord_newton_warmstart=True)
        bs.x = bs.x + 1e-4 * np.random.default_rng(4242).standard_normal(bs.x.shape)
        P, L, U = booz.res["PLU"]
        n = P.shape[0]
        base = dict(tol=1e-13, accept_tol=1e-10, maxiter=5, constraint_weight=booz.constraint_weight,
                    iota=res0["iota"], G=res0["G"], weight_inv_modB=True)

        def chord(verbose, **kwargs):
            buf = io.StringIO()
            with redirect_stdout(buf):
                ok, _, reason = booz._minimize_boozer_penalty_constraints_chord_newton(**{**base, **kwargs}, verbose=verbose)
            return ok, reason, buf.getvalue()

        ok, reason, out = chord(False, PLU=(P, L, -U))
        self.assertEqual((ok, reason, out), (False, "not_descent", ""))

        cases = [
            ("invalid_plu", {"PLU": None}),
            ("plu_shape_mismatch", {"PLU": (np.eye(n - 1),) * 3}),
            ("iota_floor", {"PLU": (P, L, U), "iota_collapse_fraction": 0.5, "iota_reference": 10.0}),
            ("not_descent", {"PLU": (P, L, -U)}),
            ("iter_limit", {"PLU": (P, L, U), "maxiter": 1, "max_total_iters": 1, "accept_tol": 0.0}),
        ]
        for expected, kwargs in cases:
            with self.subTest(reason=expected):
                ok, reason, out = chord(True, **kwargs)
                self.assertFalse(ok)
                self.assertEqual(reason, expected)
                self.assertRegex(out.strip(), rf"^CHORD-NEWTON warm-start - False  reason={expected}, iter=\d+, "
                                 r"iota=-?\d+\.\d{16}, \|\|grad\|\|_2 = \S+, refreshes=\d$")

        with patch.object(booz, "boozer_penalty_constraints_vectorized", return_value=(np.nan, np.full(n, np.nan))):
            ok, reason, out = chord(True, PLU=(P, L, U))
        self.assertEqual((ok, reason), (False, "nonfinite_start"))
        self.assertIn("reason=nonfinite_start,", out)

        # run_code reports a missing factor on a cold start and on a cache miss, only when verbose
        for verbose in (True, False):
            for cold in (True, False):
                with self.subTest(verbose=verbose, cold=cold):
                    booz.options["verbose"] = verbose
                    booz._chord_cache = []
                    booz.res = None if cold else {"iota": res0["iota"], "G": res0["G"]}
                    booz.need_to_run_code = True
                    buf = io.StringIO()
                    with redirect_stdout(buf):
                        self.assertTrue(booz.run_code(res0["iota"], G=res0["G"])["success"])
                    line = "CHORD-NEWTON warm-start - False  reason=no_cached_plu, iter=0, "
                    self.assertEqual(line in buf.getvalue(), verbose)
                    if not verbose:
                        self.assertEqual(buf.getvalue(), "")

    def test_cache_keeps_four_factors_ranked_by_coil_distance(self):
        bs, s, booz, res0 = _make_giuliani_problem(chord_newton_warmstart=True)
        c0 = bs.x.copy()
        iota0, G0 = res0["iota"], res0["G"]
        direction = np.random.default_rng(7711).standard_normal(c0.shape)
        step = 2e-4 * direction / np.linalg.norm(direction)
        coils_by_step = {0: bs.full_x.copy()}
        for k in range(1, 5):
            bs.x = c0 + k * step
            self.assertTrue(booz.run_code(iota0, G=G0)["success"])
            coils_by_step[k] = bs.full_x.copy()

        # the oldest of five factors is gone; the one from step 1 is now the least recent
        self.assertEqual(len(booz._chord_cache), 4)
        cached = [e.coil_dofs for e in booz._chord_cache]
        self.assertFalse(any(np.array_equal(c, coils_by_step[0]) for c in cached))
        np.testing.assert_array_equal(cached[-1], coils_by_step[1])

        # back at the coils of step 1 but starting from the step-4 solution: the coil distance,
        # not the distance to the start, picks the step-1 factor, which becomes the most recent
        bs.x = c0 + step
        key = booz._chord_cache_key(optimize_G=True, weight_inv_modB=True, constraint_weight=booz.constraint_weight)
        x_start = booz._chord_cache[0].x.copy()
        chosen = booz._lookup_chord_plu(key, x_start)
        np.testing.assert_array_equal(booz._chord_cache[0].coil_dofs, coils_by_step[1])
        self.assertIs(chosen, booz._chord_cache[0].PLU)

        # at equal coil distance the surface distance decides
        entry = booz._chord_cache[0]
        far = entry._replace(x=x_start + 1.0, PLU=("far",) * 3)
        near = entry._replace(x=x_start + 1e-3, PLU=("near",) * 3)
        booz._chord_cache = [far, near]
        self.assertEqual(booz._lookup_chord_plu(key, x_start), ("near",) * 3)

    def test_factor_promotion_refuses_coils_that_moved_during_the_solve(self):
        bs, s, booz, res0 = _make_giuliani_problem(chord_newton_warmstart=True)
        evaluate = booz.boozer_penalty_constraints_vectorized
        calls = []

        def move_coils_once(*args, **kwargs):
            if not calls:
                bs.x = bs.x + 1e-6
            calls.append(1)
            return evaluate(*args, **kwargs)

        booz.need_to_run_code = True
        with patch.object(booz, "boozer_penalty_constraints_vectorized", side_effect=move_coils_once):
            with self.assertRaises(RuntimeError):
                booz.minimize_boozer_penalty_constraints_newton(
                    constraint_weight=booz.constraint_weight, iota=res0["iota"], G=res0["G"], tol=1e-11, maxiter=40)

    def test_objectives_raise_on_a_failed_solve_without_factorization(self):
        bs, s, booz, res0 = _make_giuliani_problem(chord_newton_warmstart=True)
        bs.x = bs.x + 1e-4 * np.random.default_rng(31).standard_normal(bs.x.shape)
        evaluate = booz.boozer_penalty_constraints_vectorized

        # after the start, the penalty is either not finite or has a ten times larger gradient
        # with a finite Hessian, so the solve fails and is rolled back
        for nonfinite in (True, False):
            with self.subTest(nonfinite=nonfinite):
                first = []

                def spoiled(x, derivatives=0, **kwargs):
                    if not first:
                        first.append(evaluate(x, derivatives=derivatives, **kwargs))
                        return first[0]
                    val, dval, d2val = first[0]
                    if nonfinite:
                        return np.nan, np.full_like(dval, np.nan), np.full_like(d2val, np.nan)
                    return val, 10.0 * dval, d2val

                booz.need_to_run_code = True
                with patch.object(booz, "boozer_penalty_constraints_vectorized", side_effect=spoiled):
                    res = booz.minimize_boozer_penalty_constraints_newton(
                        constraint_weight=booz.constraint_weight, iota=res0["iota"], G=res0["G"], tol=1e-11, maxiter=5)
                self.assertFalse(res["success"])
                self.assertIsNone(res["PLU"])
                iota_obj = Iotas(booz)
                self.assertTrue(math.isnan(iota_obj.J()))
                grad = iota_obj.dJ()
                self.assertEqual(grad.shape, booz.x.shape)
                self.assertTrue(np.all(np.isnan(grad)))
                self.assertIsNone(iota_obj._J)
                self.assertIsNone(iota_obj._dJ)

    def test_factor_reuse_needs_an_equal_compatibility_key(self):
        bs, s, booz, res0 = _make_giuliani_problem(chord_newton_warmstart=True)
        x_start = np.concatenate((s.get_dofs(), [res0["iota"], res0["G"]]))
        key = booz._chord_cache_key(optimize_G=True, weight_inv_modB=True, constraint_weight=booz.constraint_weight)
        self.assertIsNotNone(booz._lookup_chord_plu(key, x_start))
        # same shapes and the same point, but a different label target or settings
        booz.targetlabel = 1.01 * booz.targetlabel
        changed = booz._chord_cache_key(optimize_G=True, weight_inv_modB=True, constraint_weight=booz.constraint_weight)
        self.assertIsNone(booz._lookup_chord_plu(changed, x_start))
        for other in (dict(optimize_G=True, weight_inv_modB=False, constraint_weight=booz.constraint_weight),
                      dict(optimize_G=True, weight_inv_modB=True, constraint_weight=2 * booz.constraint_weight)):
            self.assertIsNone(booz._lookup_chord_plu(booz._chord_cache_key(**other), x_start))

        # the option gates both storing and using a factor
        bs_off, s_off, booz_off, res_off = _make_giuliani_problem()
        self.assertEqual(booz_off._chord_cache, [])
        booz_off.options["chord_newton_warmstart"] = True
        bs_off.x = bs_off.x + 1e-4
        with patch.object(booz_off, "_minimize_boozer_penalty_constraints_chord_newton") as chord_spy:
            self.assertTrue(booz_off.run_code(res_off["iota"], G=res_off["G"])["success"])
        self.assertEqual(chord_spy.call_count, 0)
        self.assertEqual(len(booz_off._chord_cache), 1)
        booz_off.options["chord_newton_warmstart"] = False
        bs_off.x = bs_off.x + 1e-4
        with patch.object(booz_off, "_minimize_boozer_penalty_constraints_chord_newton") as chord_spy:
            self.assertTrue(booz_off.run_code(res_off["iota"], G=res_off["G"])["success"])
        self.assertEqual(chord_spy.call_count, 0)

    def test_rejected_solve_forgets_only_the_factors_at_its_coils(self):
        bs, s, booz, res0 = _make_giuliani_problem(chord_newton_warmstart=True)
        coils_x, dofs_x = bs.x.copy(), s.x.copy()
        full_x = bs.full_x.copy()
        bs.x = coils_x + 1e-4 * np.random.default_rng(3).standard_normal(coils_x.shape)
        self.assertTrue(booz.run_code(res0["iota"], G=res0["G"])["success"])
        full_y = bs.full_x.copy()
        bs.x = coils_x
        stored = [e.coil_dofs for e in booz._chord_cache]
        self.assertTrue(any(np.array_equal(c, full_x) for c in stored))
        self.assertTrue(any(np.array_equal(c, full_y) for c in stored))

        # from a perturbed surface, so that BFGS iterates and the collapse guard stops it
        s.x = dofs_x + 1e-4 * np.random.default_rng(4).standard_normal(dofs_x.shape)
        rejected = booz.run_code(res0["iota"], G=res0["G"], iota_collapse_fraction=0.3, iota_reference=10.0)
        self.assertFalse(rejected["success"])
        stored = [e.coil_dofs for e in booz._chord_cache]
        self.assertFalse(any(np.array_equal(c, full_x) for c in stored))
        self.assertTrue(any(np.array_equal(c, full_y) for c in stored))

    def test_stored_factors_are_copies(self):
        bs, s, booz, res0 = _make_giuliani_problem(chord_newton_warmstart=True)
        entry = booz._chord_cache[0]
        for M, M_res in zip(entry.PLU, res0["PLU"]):
            self.assertFalse(np.shares_memory(M, M_res))
        before = [M.copy() for M in entry.PLU]
        for M_res in res0["PLU"]:
            M_res *= 2.
        for M, M_before in zip(entry.PLU, before):
            np.testing.assert_array_equal(M, M_before)

    def test_chord_newton_respects_iota_collapse_guard(self):
        bs, s, booz, res0 = _make_giuliani_problem(chord_newton_warmstart=True)
        bs.x = bs.x + 1e-4 * np.random.default_rng(9).standard_normal(bs.x.shape)
        # floor = 0.3 * 10 = 3, far above the true iota of about 0.4
        res = booz.run_code(res0["iota"], G=res0["G"], iota_collapse_fraction=0.3, iota_reference=10.0)
        self.assertFalse(res["success"])
        self.assertTrue(res["iota_collapsed"])

    def test_chord_newton_skipped_when_bfgs_maxiter_zero(self):
        bs, _, booz, res0 = _make_giuliani_problem(chord_newton_warmstart=True)
        booz.options["bfgs_maxiter"] = 0
        bs.x = bs.x + 1e-4 * np.random.default_rng(11).standard_normal(bs.x.shape)
        with patch.object(booz, "_minimize_boozer_penalty_constraints_chord_newton",
                          wraps=booz._minimize_boozer_penalty_constraints_chord_newton) as chord_spy:
            res = booz.run_code(res0["iota"], G=res0["G"])
        self.assertTrue(res["success"])
        self.assertEqual(chord_spy.call_count, 0)

    def test_cleared_result_starts_a_new_factor_cache(self):
        bs, s, booz, res0 = _make_giuliani_problem(chord_newton_warmstart=True)
        old_x = booz._chord_cache[0].x.copy()
        bs.x = bs.x + 1e-4 * np.random.default_rng(31).standard_normal(bs.x.shape)
        # callers clear res to force a cold start
        booz.res = None
        self.assertTrue(booz.run_code(res0["iota"], G=res0["G"])["success"])
        self.assertEqual(len(booz._chord_cache), 1)
        self.assertFalse(np.array_equal(booz._chord_cache[0].x, old_x))


def _counts(booz):
    stats = booz.chord_newton_stats
    return stats.chord_hits, stats.lbfgs_fallbacks, sum(stats.abort_reasons.values())


# FP1 coil step: a fixed random direction with this norm. Five steps of 0.5x, 1x and 2x this
# size all stay on the Chord-Newton path.
FP1_STEP_NORM = 1e-3


def _fp1_step(bs, scale=1.0):
    direction = np.random.default_rng(1729).standard_normal(bs.x.shape)
    return scale * FP1_STEP_NORM * direction / np.linalg.norm(direction)


def _advance_coils(bs, s, booz, iota, G, step, nsteps=5):
    """Move the free coil dofs by ``step`` ``nsteps`` times, restarting every solve from the same surface."""
    s0 = s.x.copy()
    results = []
    for _ in range(nsteps):
        bs.x = bs.x + step
        s.x = s0
        results.append(booz.run_code(iota, G=G))
    return results


class ChordNewtonStatsTests(unittest.TestCase):
    def test_fp1_chord_newton_replaces_bfgs_on_every_coil_step(self):
        for scale in (1.0, 0.5, 2.0):
            with self.subTest(step_scale=scale):
                bs, s, booz, res0 = _make_giuliani_problem(chord_newton_warmstart=True)
                stats = booz.chord_newton_stats
                self.assertEqual((stats.chord_hits, stats.lbfgs_fallbacks), (0, 1))
                self.assertEqual(stats.abort_reasons["no_cached_plu"], 1)
                before = _counts(booz)
                results = _advance_coils(bs, s, booz, res0["iota"], res0["G"], _fp1_step(bs, scale))
                self.assertTrue(all(r["success"] for r in results))
                hits, fallbacks, reasons = (a - b for a, b in zip(_counts(booz), before))
                self.assertEqual((hits, fallbacks, reasons), (5, 0, 0))

    def test_counters_stay_zero_with_the_option_off(self):
        bs, s, booz, res0 = _make_giuliani_problem()
        results = _advance_coils(bs, s, booz, res0["iota"], res0["G"], _fp1_step(bs))
        self.assertTrue(all(r["success"] for r in results))
        self.assertEqual(_counts(booz), (0, 0, 0))
        self.assertEqual(dict(booz.chord_newton_stats.abort_reasons), dict.fromkeys(CHORD_NEWTON_ABORT_REASONS, 0))

    def test_counters_do_not_depend_on_verbose(self):
        counts = {}
        for verbose in (True, False):
            buf = io.StringIO()
            with redirect_stdout(buf):
                bs, s, booz, res0 = _make_giuliani_problem(chord_newton_warmstart=True, verbose=verbose)
                _advance_coils(bs, s, booz, res0["iota"], res0["G"], _fp1_step(bs))
                # an iota floor above the start aborts the warm start, and a new label target
                # misses the cache
                bs.x = bs.x + _fp1_step(bs)
                booz.run_code(res0["iota"], G=res0["G"], iota_collapse_fraction=0.5, iota_reference=4 * res0["iota"])
                booz.targetlabel = 1.001 * booz.targetlabel
                bs.x = bs.x + _fp1_step(bs)
                booz.run_code(res0["iota"], G=res0["G"])
            stats = booz.chord_newton_stats
            counts[verbose] = (stats.chord_hits, stats.lbfgs_fallbacks, dict(stats.abort_reasons))
            self.assertEqual("CHORD-NEWTON warm-start" in buf.getvalue(), verbose)
        self.assertEqual(counts[True], counts[False])
        expected = dict.fromkeys(CHORD_NEWTON_ABORT_REASONS, 0) | {"no_cached_plu": 2, "iota_floor": 1}
        self.assertEqual(counts[False], (5, 3, expected))

    def test_invariants_hold_over_hits_and_fallbacks(self):
        bs, s, booz, res0 = _make_giuliani_problem(chord_newton_warmstart=True)
        eligible = 1
        _advance_coils(bs, s, booz, res0["iota"], res0["G"], _fp1_step(bs), nsteps=2)
        eligible += 2
        # an iota floor above the start iota forces a fallback; the guarded BFGS solve then fails
        before = booz.chord_newton_stats
        bs.x = bs.x + _fp1_step(bs)
        booz.run_code(res0["iota"], G=res0["G"], iota_collapse_fraction=0.5, iota_reference=4 * res0["iota"])
        eligible += 1
        after = booz.chord_newton_stats
        self.assertEqual(after.lbfgs_fallbacks - before.lbfgs_fallbacks, 1)
        changed = [k for k in CHORD_NEWTON_ABORT_REASONS if after.abort_reasons[k] != before.abort_reasons[k]]
        self.assertEqual(changed, ["iota_floor"])
        _advance_coils(bs, s, booz, res0["iota"], res0["G"], _fp1_step(bs), nsteps=2)
        eligible += 2
        # neither an early return nor an ineligible solve is counted
        booz.run_code(booz.res["iota"], G=booz.res["G"])
        booz.options["bfgs_maxiter"] = 0
        bs.x = bs.x + _fp1_step(bs)
        booz.run_code(booz.res["iota"], G=booz.res["G"])
        stats = booz.chord_newton_stats
        self.assertEqual(stats.chord_hits + stats.lbfgs_fallbacks, eligible)
        self.assertEqual(stats.lbfgs_fallbacks, sum(stats.abort_reasons.values()))
        self.assertGreater(stats.chord_hits, 0)
        self.assertEqual(tuple(stats.abort_reasons), CHORD_NEWTON_ABORT_REASONS)
        for value in (stats.chord_hits, stats.lbfgs_fallbacks, *stats.abort_reasons.values()):
            self.assertIs(type(value), int)
            self.assertGreaterEqual(value, 0)

    def test_snapshot_does_not_change(self):
        bs, s, booz, res0 = _make_giuliani_problem(chord_newton_warmstart=True)
        snapshot = booz.chord_newton_stats
        frozen = (snapshot.chord_hits, snapshot.lbfgs_fallbacks, dict(snapshot.abort_reasons))
        _advance_coils(bs, s, booz, res0["iota"], res0["G"], _fp1_step(bs), nsteps=2)
        booz.res = None
        booz.need_to_run_code = True
        booz.run_code(res0["iota"], G=res0["G"])
        self.assertEqual((snapshot.chord_hits, snapshot.lbfgs_fallbacks, dict(snapshot.abort_reasons)), frozen)
        self.assertEqual(_counts(booz), (2, 2, 2))
        with self.assertRaises(TypeError):
            snapshot.abort_reasons["no_cached_plu"] = 0
        with self.assertRaises(AttributeError):
            snapshot.chord_hits = 0


class CppKernelParityTests(unittest.TestCase):
    def test_boozer_residual_cpp_matches_python_reference_and_strided_inputs(self):
        bs, s, booz, res = _make_giuliani_problem()
        iota, G = res["iota"], res["G"]
        converged = s.x.copy()
        perturbed = converged + 1e-2 * np.random.default_rng(314).standard_normal(converged.shape)

        for state, dofs in (("perturbed", perturbed), ("converged", converged)):
            s.x = dofs.copy()
            x, xphi, xtheta = s.gamma(), s.gammadash1(), s.gammadash2()
            dx_dc, dxphi_dc, dxtheta_dc = s.dgamma_by_dcoeff(), s.dgammadash1_by_dcoeff(), s.dgammadash2_by_dcoeff()
            nphi, ntheta = x.shape[0], x.shape[1]
            bs.set_points(x.reshape((-1, 3)).copy())
            bs.compute(2)
            B = bs.B().reshape((nphi, ntheta, 3))
            dB_dx = bs.dB_by_dX().reshape((nphi, ntheta, 3, 3))
            d2B_dx2 = bs.d2B_by_dXdX().reshape((nphi, ntheta, 3, 3, 3))
            # column-major copies take the kernel's strided path
            dx_f, dxphi_f, dxtheta_f = (np.asfortranarray(a) for a in (dx_dc, dxphi_dc, dxtheta_dc))

            for weight_inv_modB in (True, False):
                with self.subTest(state=state, weight_inv_modB=weight_inv_modB):
                    r, J, H = boozer_surface_residual(s, iota, G, bs, derivatives=2, weight_inv_modB=weight_inv_modB)
                    val_ref = 0.5 * float(np.sum(r**2))
                    grad_ref = J.T @ r
                    hess_ref = J.T @ J + np.sum(r[:, None, None] * H, axis=0)

                    val0 = sopp.boozer_residual(G, iota, xphi, xtheta, B, weight_inv_modB)
                    val1, grad1 = sopp.boozer_residual_ds(G, iota, B, dB_dx, xphi, xtheta, dx_dc, dxphi_dc, dxtheta_dc,
                                                          weight_inv_modB)
                    val1_f, grad1_f = sopp.boozer_residual_ds(G, iota, B, dB_dx, xphi, xtheta, dx_f, dxphi_f, dxtheta_f,
                                                              weight_inv_modB)
                    val2, grad2, hess2 = sopp.boozer_residual_ds2(G, iota, B, dB_dx, d2B_dx2, xphi, xtheta,
                                                                  dx_dc, dxphi_dc, dxtheta_dc, weight_inv_modB)
                    for val in (val0, val1, val1_f, val2):
                        self.assertAlmostEqual(val, val_ref, delta=1e-13 * max(1.0, abs(val_ref)))

                    # r = G B - |B|^2 tang cancels terms of size |G B|, so rounding differences
                    # (fused or not) scale with |J| * max(|r|, |G B|), not with |grad|.
                    scale = max(float(np.linalg.norm(grad_ref)),
                                float(np.linalg.norm(J)) * max(float(np.linalg.norm(r)), float(np.linalg.norm(G * B))),
                                1e-30)
                    for grad in (grad1, grad1_f, grad2):
                        self.assertLess(float(np.linalg.norm(grad - grad_ref)) / scale, 1e-13)
                    self.assertLess(float(np.linalg.norm(grad1 - grad2)) / scale, 1e-15)
                    if state == "perturbed":
                        for grad in (grad1, grad1_f, grad2):
                            self.assertLess(_relative_error(grad, grad_ref), 1e-13)
                    self.assertLess(_relative_error(hess2, hess_ref), 1e-12)
                    np.testing.assert_array_equal(hess2, hess2.T)

    def test_d2volume_by_dcoeffdcoeff_matches_fd_and_is_symmetric(self):
        _, s, _, _ = _make_giuliani_problem()
        H = s.d2volume_by_dcoeffdcoeff()
        np.testing.assert_array_equal(H, H.T)

        x0 = s.x.copy()
        eps = 1e-6
        rng = np.random.default_rng(42)
        for _ in range(5):
            v = rng.standard_normal(x0.size)
            v /= np.linalg.norm(v)
            s.x = x0 + eps * v
            gp = s.dvolume_by_dcoeff().copy()
            s.x = x0 - eps * v
            gm = s.dvolume_by_dcoeff().copy()
            s.x = x0
            # central differences: truncation error O(eps^2), rounding O(u / eps)
            self.assertLess(_relative_error(H @ v, (gp - gm) / (2.0 * eps)), 1e-7)

    def test_biotsavart_point_partition_edge_sizes_and_uneven_coils(self):
        # coils with 15 and 128 quadrature points give threads uneven work per point
        coils = []
        for idx, nq in enumerate([15, 15, 128, 15, 128]):
            c = CurveXYZFourier(nq, 1)
            phi0 = 0.4 * idx
            c.set("xc(0)", np.cos(phi0))
            c.set("yc(0)", np.sin(phi0))
            c.set("xc(1)", 0.25 * np.cos(phi0))
            c.set("yc(1)", 0.25 * np.sin(phi0))
            c.set("zs(1)", 0.25)
            coils.append(Coil(c, Current(1e4 * (1.0 + 0.1 * idx))))
        bs = BiotSavart(coils)
        rng = np.random.default_rng(99)

        # SIMD tails, both sides of the 64-point threading threshold, and a single point
        for npts in (1, 3, 4, 7, 63, 64, 65, 131):
            with self.subTest(npts=npts):
                pts = rng.uniform(low=-0.3, high=0.3, size=(npts, 3))
                pts[:, 0] += 0.9

                # Biot-Savart law with the same uniform quadrature, written out in numpy
                B_ref = np.zeros((npts, 3))
                for coil in coils:
                    g, gp = coil.curve.gamma(), coil.curve.gammadash()
                    diff = pts[:, None, :] - g[None, :, :]
                    r3 = np.sum(diff**2, axis=2) ** 1.5
                    integrand = np.cross(gp[None, :, :], diff) / r3[:, :, None]
                    B_ref += coil.current.get_value() * constants.mu_0 / (4 * np.pi) / g.shape[0] * np.sum(integrand, axis=1)

                bs.set_points(pts)
                bs.compute(2)
                B_c, dB_c, ddB_c = bs.B().copy(), bs.dB_by_dX().copy(), bs.d2B_by_dXdX().copy()
                self.assertLess(_relative_error(B_c, B_ref), 1e-13)

                # a fresh set_points makes B(), dB_by_dX() and d2B_by_dXdX() take the total-field path
                bs.set_points(pts)
                B_t = bs.B().copy()
                bs.set_points(pts)
                dB_t = bs.dB_by_dX().copy()
                bs.set_points(pts)
                ddB_t = bs.d2B_by_dXdX().copy()
                np.testing.assert_allclose(B_t, B_c, rtol=1e-14, atol=1e-15)
                np.testing.assert_allclose(dB_t, dB_c, rtol=1e-14, atol=1e-15)
                np.testing.assert_allclose(ddB_t, ddB_c, rtol=1e-14, atol=1e-15)

    def test_boozer_residual_cpp_with_no_surface_dofs(self):
        bs, s, _, res = _make_giuliani_problem()
        x, xphi, xtheta = s.gamma(), s.gammadash1(), s.gammadash2()
        nphi, ntheta = x.shape[0], x.shape[1]
        bs.set_points(x.reshape((-1, 3)).copy())
        bs.compute(2)
        B = bs.B().reshape((nphi, ntheta, 3))
        dB_dx = bs.dB_by_dX().reshape((nphi, ntheta, 3, 3))
        d2B_dx2 = bs.d2B_by_dXdX().reshape((nphi, ntheta, 3, 3, 3))
        empty = np.zeros((nphi, ntheta, 3, 0))

        for weight_inv_modB in (True, False):
            with self.subTest(weight_inv_modB=weight_inv_modB):
                v1, g1 = sopp.boozer_residual_ds(res["G"], res["iota"], B, dB_dx, xphi, xtheta,
                                                 empty, empty, empty, weight_inv_modB)
                v2, g2, H2 = sopp.boozer_residual_ds2(res["G"], res["iota"], B, dB_dx, d2B_dx2, xphi, xtheta,
                                                      empty, empty, empty, weight_inv_modB)
                self.assertEqual(g1.shape, (2,))
                self.assertEqual(g2.shape, (2,))
                self.assertEqual(H2.shape, (2, 2))
                self.assertTrue(np.isfinite(v1))
                self.assertTrue(np.all(np.isfinite(g1)))
                self.assertTrue(np.all(np.isfinite(H2)))
                np.testing.assert_allclose(v1, v2, rtol=1e-14, atol=1e-15)
                np.testing.assert_allclose(g1, g2, rtol=1e-14, atol=1e-15)

    def test_biotsavart_without_coils_and_invalid_derivatives(self):
        bs = BiotSavart([])
        pts = np.array([[1.0, 0.0, 0.0], [1.1, 0.2, -0.1]])
        bs.set_points(pts)
        for deriv in (0, 1, 2):
            bs.compute(deriv)
        np.testing.assert_array_equal(bs.B(), np.zeros((2, 3)))
        np.testing.assert_array_equal(bs.dB_by_dX(), np.zeros((2, 3, 3)))
        np.testing.assert_array_equal(bs.d2B_by_dXdX(), np.zeros((2, 3, 3, 3)))

        bs.set_points(pts)
        np.testing.assert_array_equal(bs.B(), np.zeros((2, 3)))
        bs.set_points(pts)
        np.testing.assert_array_equal(bs.dB_by_dX(), np.zeros((2, 3, 3)))
        bs.set_points(pts)
        np.testing.assert_array_equal(bs.d2B_by_dXdX(), np.zeros((2, 3, 3, 3)))

        for bad in (-1, 3):
            with self.subTest(derivatives=bad):
                with self.assertRaises(RuntimeError):
                    bs.compute(bad)

    def test_cpp_kernels_bit_identical_across_omp_thread_counts(self):
        probe = """
import hashlib, json
import numpy as np
from scipy import constants
import simsoptpp as sopp
from simsopt.configs.zoo import get_data
from simsopt.geo.surfacexyztensorfourier import SurfaceXYZTensorFourier

_, _, ma, nfp, bs = get_data("giuliani")
phis = np.linspace(0, 1.0 / nfp, 17, endpoint=False)
thetas = np.linspace(0, 1.0, 13, endpoint=False)
s = SurfaceXYZTensorFourier(mpol=3, ntor=3, stellsym=True, nfp=nfp, quadpoints_phi=phis, quadpoints_theta=thetas)
s.fit_to_curve(ma, 0.1)
s.x = s.x + 1e-3 * np.random.default_rng(20261205).standard_normal(s.x.shape)
x, xphi, xtheta = s.gamma(), s.gammadash1(), s.gammadash2()
dx_dc, dxphi_dc, dxtheta_dc = s.dgamma_by_dcoeff(), s.dgammadash1_by_dcoeff(), s.dgammadash2_by_dcoeff()
nphi, ntheta = x.shape[0], x.shape[1]
bs.set_points(x.reshape((-1, 3)).copy())
bs.compute(2)
B = bs.B().reshape((nphi, ntheta, 3))
dB_dx = bs.dB_by_dX().reshape((nphi, ntheta, 3, 3))
d2B_dx2 = bs.d2B_by_dXdX().reshape((nphi, ntheta, 3, 3, 3))
G = sum(abs(c.current.get_value()) for c in bs.coils) * constants.mu_0
iota = 0.41

def digest(*arrays):
    return hashlib.sha256(b"".join(np.ascontiguousarray(np.float64(a)).tobytes() for a in arrays)).hexdigest()

h = {}
for w in (True, False):
    h[f"br0_{w}"] = digest(sopp.boozer_residual(G, iota, xphi, xtheta, B, w))
    h[f"br1_{w}"] = digest(*sopp.boozer_residual_ds(G, iota, B, dB_dx, xphi, xtheta, dx_dc, dxphi_dc, dxtheta_dc, w))
    h[f"br2_{w}"] = digest(*sopp.boozer_residual_ds2(G, iota, B, dB_dx, d2B_dx2, xphi, xtheta, dx_dc, dxphi_dc, dxtheta_dc, w))
h["d2vol"] = digest(s.d2volume_by_dcoeffdcoeff())
h["bs"] = digest(B, dB_dx, d2B_dx2)
print(json.dumps(h, sort_keys=True))
"""
        digests = {}
        for nthreads in ("1", "2", "4", "8"):
            env = dict(os.environ, OMP_NUM_THREADS=nthreads, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
            proc = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, check=True)
            digests[nthreads] = proc.stdout.strip()
        for nthreads in ("2", "4", "8"):
            with self.subTest(OMP_NUM_THREADS=nthreads):
                self.assertEqual(digests[nthreads], digests["1"])

    def test_failed_boozer_rollback_never_caches_stale_objectives_and_recovers(self):
        """Finding 5: failed Boozer solve never caches partial J() and recovery invalidates caches."""
        bs, s, booz, orig_res = _make_giuliani_problem(optimize_G=True)
        objs = [
            Iotas(booz),
            VolumeBoozer(booz),
            MinorRadius(booz),
            MajorRadius(booz),
            NonQuasiSymmetricRatio(booz, bs),
            BoozerResidual(booz, bs),
        ]
        # Warm caches at the original converged state and record exact Derivative keysets.
        converged_partials = [obj.dJ(partials=True) for obj in objs]
        _ = [obj.J() for obj in objs]

        # Perturb coils and trigger a 1-step Newton rollback (PLU cleared).
        bs.x = bs.x + 1e-3 * np.random.default_rng(8).standard_normal(bs.x.shape)
        bad_res = booz.minimize_boozer_penalty_constraints_newton(
            constraint_weight=1.0, tol=1e-11, maxiter=1, iota=orig_res["iota"], G=orig_res["G"]
        )
        self.assertFalse(bad_res["success"])
        self.assertIsNone(bad_res["PLU"])

        # Repeated J()/dJ() calls must return NaN without caching stale finite values,
        # preserving exact Derivative keysets/order for MPI sum_across_comm parity.
        for obj, ref_partial in zip(objs, converged_partials):
            with self.subTest(objective=type(obj).__name__, phase="rollback"):
                self.assertTrue(math.isnan(obj.J()))
                self.assertTrue(math.isnan(obj.J()))
                d_partial = obj.dJ(partials=True)
                self.assertEqual(list(d_partial.data.keys()), list(ref_partial.data.keys()))
                for k, ref_arr in ref_partial.data.items():
                    self.assertEqual(d_partial.data[k].shape, ref_arr.shape)
                    self.assertTrue(np.all(np.isnan(d_partial.data[k])))
                grad = obj.dJ()
                self.assertEqual(grad.shape, obj.x.shape)
                self.assertTrue(np.all(np.isnan(grad)))
                self.assertIsNone(obj._J)
                self.assertIsNone(obj._dJ)

        # Calling dJ() before J() on a fresh objective must also return NaN cleanly,
        # and QuadraticPenalty must propagate NaN in every mode.
        fresh_dJ_first = NonQuasiSymmetricRatio(booz, bs)
        self.assertTrue(np.all(np.isnan(fresh_dJ_first.dJ())))
        self.assertTrue(math.isnan(fresh_dJ_first.J()))
        for mode in ("identity", "max", "min"):
            qp = QuadraticPenalty(Iotas(booz), orig_res["iota"], mode)
            self.assertTrue(math.isnan(qp.J()))
            self.assertTrue(np.all(np.isnan(qp.dJ())))

        # Recover with a converged solve at the SAME perturbed coils (bs.x unchanged).
        booz.need_to_run_code = True
        ok_res = booz.run_code(orig_res["iota"], G=orig_res["G"])
        self.assertTrue(ok_res["success"])
        fresh_objs = [
            Iotas(booz),
            VolumeBoozer(booz),
            MinorRadius(booz),
            MajorRadius(booz),
            NonQuasiSymmetricRatio(booz, bs),
            BoozerResidual(booz, bs),
        ]
        for existing, fresh in zip(objs, fresh_objs):
            with self.subTest(objective=type(existing).__name__, phase="recovered"):
                self.assertEqual(existing.J(), fresh.J())
                np.testing.assert_allclose(existing.dJ(), fresh.dJ(), rtol=1e-14, atol=1e-15)

    def test_missing_plu_contract_iota_collapse_exact_nonfinite_and_successful_lbfgs(self):
        """Missing PLU returns NaN on failed solves (iota collapse, nonfinite exact) and raises on successful solves."""
        # 1. Iota-collapse abort omits 'PLU' with success=False.
        bs, _s, booz, res0 = _make_giuliani_problem(optimize_G=True)
        objs = [
            Iotas(booz),
            VolumeBoozer(booz),
            MinorRadius(booz),
            MajorRadius(booz),
            NonQuasiSymmetricRatio(booz, bs),
            BoozerResidual(booz, bs),
        ]
        # Perturb coils so BFGS takes >= 1 step and triggers the iota-collapse callback.
        bs_x0 = bs.x.copy()
        s_x0 = _s.x.copy()
        bs.x = bs_x0 + 1e-3 * np.random.default_rng(11).standard_normal(bs_x0.shape)
        res_collapse = booz.run_code(
            res0["iota"],
            G=res0["G"],
            iota_collapse_fraction=0.5,
            iota_reference=10.0,
        )
        self.assertTrue(res_collapse["iota_collapsed"])
        self.assertFalse(res_collapse["success"])
        self.assertNotIn("PLU", res_collapse)
        for obj in objs:
            with self.subTest(case="iota_collapse", objective=type(obj).__name__):
                self.assertTrue(math.isnan(obj.J()))
                self.assertTrue(np.all(np.isnan(obj.dJ())))

        # 2. Successful L-BFGS-only solve (no 'PLU' key) or success=True with PLU=None must raise RuntimeError.
        bs.x = bs_x0
        _s.x = s_x0
        booz.need_to_run_code = True
        res_lbfgs = booz.minimize_boozer_penalty_constraints_LBFGS(
            tol=1e-10,
            maxiter=50,
            constraint_weight=booz.constraint_weight,
            iota=res0["iota"],
            G=res0["G"],
            limited_memory=False,
            weight_inv_modB=True,
            verbose=False,
        )
        self.assertTrue(res_lbfgs["success"])
        self.assertNotIn("PLU", res_lbfgs)
        for obj in objs:
            with self.subTest(case="successful_lbfgs_no_plu", objective=type(obj).__name__):
                with self.assertRaises(RuntimeError):
                    obj.J()
                with self.assertRaises(RuntimeError):
                    obj.dJ()

        # 3. BoozerExact with non-finite Jacobian (PLU=None, success=False) returns NaN with exact keyset parity.
        bs_ex, booz_ex = get_boozer_surface(boozer_type="exact", stellsym=True, converge=True)
        exact_objs = [
            Iotas(booz_ex),
            VolumeBoozer(booz_ex),
            MinorRadius(booz_ex),
            MajorRadius(booz_ex),
            NonQuasiSymmetricRatio(booz_ex, bs_ex),
        ]
        exact_refs = [obj.dJ(partials=True) for obj in exact_objs]

        def nonfinite_res(surface, iota, G, biotsavart, derivatives=1):
            nres = 3 * surface.quadpoints_phi.size * surface.quadpoints_theta.size
            return np.ones(nres), np.full((nres, surface.get_dofs().size + 2), np.inf)

        booz_ex.need_to_run_code = True
        with patch("simsopt.geo.boozersurface.boozer_surface_residual", side_effect=nonfinite_res):
            bad_ex = booz_ex.solve_residual_equation_exactly_newton(
                iota=booz_ex.res["iota"], G=booz_ex.res["G"], tol=1e-12, maxiter=2
            )
        self.assertFalse(bad_ex["success"])
        self.assertIsNone(bad_ex["PLU"])
        for obj, ref in zip(exact_objs, exact_refs):
            with self.subTest(case="exact_nonfinite", objective=type(obj).__name__):
                self.assertTrue(math.isnan(obj.J()))
                dp = obj.dJ(partials=True)
                self.assertEqual(list(dp.data.keys()), list(ref.data.keys()))
                self.assertTrue(np.all(np.isnan(obj.dJ())))

    def test_upstream_boozer_rejection_pattern_backtracks_without_typeerror(self):
        """Upstream JF.J()/JF.dJ() followed by res['success'] check reaches backtracking on failed Newton."""
        bs, s, booz, res0 = _make_giuliani_problem(optimize_G=True)
        mr = MajorRadius(booz)
        jf = (
            NonQuasiSymmetricRatio(booz, BiotSavart(bs.coils))
            + 1e4 * BoozerResidual(booz, BiotSavart(bs.coils))
            + QuadraticPenalty(Iotas(booz), res0["iota"], "identity")
            + QuadraticPenalty(mr, mr.J(), "identity")
        )
        x_good = jf.x.copy()
        s_good = s.x.copy()
        j_good = float(jf.J())
        g_good = jf.dJ().copy()
        self.assertTrue(np.isfinite(j_good) and np.all(np.isfinite(g_good)))

        # Real upstream boozerQA / boozerQA_ls_mpi trial where Newton diverges and clears PLU.
        orig_bfgs_maxiter = booz.options["bfgs_maxiter"]
        orig_newton_maxiter = booz.options["newton_maxiter"]
        booz.options["bfgs_maxiter"] = 0
        booz.options["newton_maxiter"] = 1
        x_trial = x_good + 1e-3 * np.random.default_rng(8).standard_normal(x_good.shape)
        jf.x = x_trial
        j_trial = float(jf.J())
        g_trial = jf.dJ()
        self.assertFalse(booz.res["success"])
        self.assertIsNone(booz.res["PLU"])
        self.assertTrue(math.isnan(j_trial))
        self.assertEqual(g_trial.shape, x_good.shape)
        self.assertTrue(np.all(np.isnan(g_trial)))

        # Upstream caller restores accepted state and backtracks to x_good.
        booz.options["bfgs_maxiter"] = orig_bfgs_maxiter
        booz.options["newton_maxiter"] = orig_newton_maxiter
        s.x = s_good
        booz.res["iota"] = res0["iota"]
        booz.res["G"] = res0["G"]
        jf.x = x_good
        self.assertTrue(np.isfinite(jf.J()) and np.all(np.isfinite(jf.dJ())))
        self.assertTrue(booz.res["success"])
        np.testing.assert_allclose(jf.J(), j_good, rtol=1e-12, atol=1e-14)

    def test_boozer_exact_volume_and_minor_radius_adjoint_stellsym_true_and_false(self):
        """Finding 6: VolumeBoozer and MinorRadius adjoints match FD for stellsym=True and False."""
        rng = np.random.default_rng(20261215)
        vals_by_sym: dict[tuple[str, bool], tuple[float, float]] = {}
        for label_kind in ("Volume", "Area"):
            for stellsym in (True, False):
                with self.subTest(label=label_kind, stellsym=stellsym):
                    bs, booz = get_boozer_surface(
                        boozer_type="exact", stellsym=stellsym, converge=False
                    )
                    if label_kind == "Area":
                        area = Area(booz.surface)
                        booz = BoozerSurface(
                            bs,
                            booz.surface,
                            area,
                            area.J(),
                            options={"newton_tol": 1e-12, "verbose": False},
                        )
                    else:
                        booz.options["newton_tol"] = 1e-12
                        booz.options["verbose"] = False
                    G0 = (
                        None
                        if all(c.current.dofs.all_fixed() for c in bs.coils)
                        else sum(abs(c.current.get_value()) for c in bs.coils) * constants.mu_0
                    )
                    res = booz.run_code(-0.406, G=G0)
                    self.assertTrue(res["success"], res)
                    vb = VolumeBoozer(booz)
                    mr = MinorRadius(booz)
                    v0, dv0 = float(vb.J()), np.array(vb.dJ(), dtype=float)
                    r0, dr0 = float(mr.J()), np.array(mr.dJ(), dtype=float)
                    self.assertTrue(np.isfinite(v0) and np.all(np.isfinite(dv0)))
                    self.assertTrue(np.isfinite(r0) and np.all(np.isfinite(dr0)))
                    vals_by_sym[(label_kind, stellsym)] = (v0, r0)

                    # Centered finite difference along one random coil perturbation direction.
                    x_base = bs.x.copy()
                    direction = rng.standard_normal(x_base.shape)
                    direction /= np.linalg.norm(direction)
                    eps = 1e-6
                    bs.x = x_base + eps * direction
                    booz.need_to_run_code = True
                    rp = booz.run_code(res["iota"], G=res["G"])
                    self.assertTrue(rp["success"])
                    vp, mrp = float(vb.J()), float(mr.J())

                    bs.x = x_base - eps * direction
                    booz.need_to_run_code = True
                    rm = booz.run_code(res["iota"], G=res["G"])
                    self.assertTrue(rm["success"])
                    vm, mrm = float(vb.J()), float(mr.J())
                    bs.x = x_base

                    fd_v = (vp - vm) / (2.0 * eps)
                    fd_r = (mrp - mrm) / (2.0 * eps)
                    np.testing.assert_allclose(
                        float(dv0 @ direction), fd_v, rtol=1e-4, atol=1e-6
                    )
                    np.testing.assert_allclose(
                        float(dr0 @ direction), fd_r, rtol=1e-4, atol=1e-6
                    )
            np.testing.assert_allclose(
                vals_by_sym[(label_kind, True)][0],
                vals_by_sym[(label_kind, False)][0],
                rtol=1e-9,
            )
            np.testing.assert_allclose(
                vals_by_sym[(label_kind, True)][1],
                vals_by_sym[(label_kind, False)][1],
                rtol=1e-9,
            )

    def test_nan_boozer_derivative_matches_converged_keyset_and_order_across_fields_and_modes(self):
        """Missing-PLU NaN derivatives match converged keyset, insertion order, and shapes across all modes."""
        # 1. Heterogeneous coil orders (9-DOF fixed coil + 99-DOF coils) with reordered/subset fields in LS mode.
        _, _, ma, nfp, bs_base = get_data("giuliani")
        tf_curve = CurveXYZFourier(16, 1)
        tf_curve.set("xc(0)", 1.0)
        tf_curve.set("xc(1)", 0.5)
        tf_curve.set("zs(1)", 0.5)
        tf_curve.fix_all()
        tf_curr = Current(0.0)
        tf_curr.fix_all()
        coils = [Coil(tf_curve, tf_curr)] + list(bs_base.coils)
        bs = BiotSavart(coils)
        rev_bs = BiotSavart(list(reversed(coils)))
        sub_bs = BiotSavart(list(coils[:3]))

        phis = np.linspace(0, 1 / (2 * nfp), 8, endpoint=False)
        thetas = np.linspace(0, 1, 8, endpoint=False)
        s = SurfaceXYZTensorFourier(
            mpol=3, ntor=3, stellsym=True, nfp=nfp, quadpoints_phi=phis, quadpoints_theta=thetas
        )
        s.fit_to_curve(ma, 0.1, flip_theta=True)
        vol = Volume(s)
        booz = BoozerSurface(
            bs, s, vol, vol.J(), constraint_weight=1.0,
            options={"verbose": False, "bfgs_tol": 1e-10, "newton_tol": 1e-11},
        )
        G0 = sum(abs(c.current.get_value()) for c in bs.coils) * constants.mu_0
        res0 = booz.run_code(0.4, G=G0)
        self.assertTrue(res0["success"])

        # Disjoint free and fixed BiotSavart instances for MagneticFieldSum tests.
        _, _, _, _, bs_extra_free = get_data("giuliani")
        _, _, _, _, bs_extra_fixed = get_data("giuliani")
        bs_extra_fixed.fix_all()
        field_sum_mixed = MagneticFieldSum([bs_extra_fixed, bs_extra_free, rev_bs])

        ls_cases = [
            ("nqs_reordered_hetero", NonQuasiSymmetricRatio(booz, rev_bs, sDIM=6)),
            ("nqs_subset_hetero", NonQuasiSymmetricRatio(booz, sub_bs, sDIM=6)),
            ("br_reordered_hetero", BoozerResidual(booz, rev_bs)),
            ("br_subset_hetero", BoozerResidual(booz, sub_bs)),
            ("nqs_magnetic_field_sum", NonQuasiSymmetricRatio(booz, field_sum_mixed, sDIM=6)),
        ]
        full_n_keys = len(Iotas(booz).dJ(partials=True).data)
        conv_partials = {}
        for name, obj in ls_cases:
            conv_partials[name] = obj.dJ(partials=True)

        booz.res = dict(res0, success=False, PLU=None)
        booz.need_to_run_code = False
        for name, obj in ls_cases:
            with self.subTest(case=name):
                obj.recompute_bell()
                self.assertTrue(math.isnan(obj.J()))
                fail_d = obj.dJ(partials=True)
                conv_d = conv_partials[name]
                self.assertEqual(list(fail_d.data.keys()), list(conv_d.data.keys()))
                for k, ref_arr in conv_d.data.items():
                    self.assertEqual(fail_d.data[k].shape, ref_arr.shape)
                    self.assertTrue(np.all(np.isnan(fail_d.data[k])))

        # Non-vacuity checks: subset BR drops extra surface coils; MagneticFieldSum keeps free and skips fixed.
        self.assertLess(len(conv_partials["br_subset_hetero"].data), full_n_keys)
        self.assertEqual(len(conv_partials["nqs_subset_hetero"].data), full_n_keys)
        self.assertIs(next(iter(conv_partials["nqs_reordered_hetero"].data.keys())), coils[-1].curve.curve)
        self.assertIs(next(iter(conv_partials["br_reordered_hetero"].data.keys())), coils[-1].curve.curve)
        sum_keys = list(conv_partials["nqs_magnetic_field_sum"].data.keys())
        extra_free_curves = {c.curve.curve if hasattr(c.curve, "curve") else c.curve for c in bs_extra_free.coils}
        extra_fixed_curves = {c.curve.curve if hasattr(c.curve, "curve") else c.curve for c in bs_extra_fixed.coils}
        self.assertTrue(extra_free_curves.issubset(sum_keys))
        self.assertTrue(extra_fixed_curves.isdisjoint(sum_keys))

        # Direct _nan_boozer_derivative call on non-_coils MagneticFieldSum without a .res attribute.
        class _MinimalFieldSumBooz:
            biotsavart = MagneticFieldSum([bs])
            boozer_type = "ls"

        d_direct = _nan_boozer_derivative(
            _MinimalFieldSumBooz(), extra_biotsavart=MagneticFieldSum([bs_extra_free])
        )
        direct_keys = list(d_direct.data.keys())
        self.assertTrue(extra_free_curves.issubset(direct_keys))
        self.assertIn(tf_curve, direct_keys)
        self.assertLess(direct_keys.index(next(iter(extra_free_curves))), direct_keys.index(tf_curve))
        for arr in d_direct.data.values():
            self.assertTrue(np.all(np.isnan(arr)))

        # 2. Mixed solver mode A: constraint_weight != None (boozer_type='ls') solved via exact Newton (res['type']=='exact').
        _, _, ma_n, nfp_n, bs_n = get_data("ncsx")
        mpol, ntor = 2, 2
        phis_n = np.linspace(0, 1 / nfp_n, 2 * ntor + 1, endpoint=False)
        thetas_n = np.linspace(0, 1, 2 * mpol + 1, endpoint=False)
        s_n = SurfaceXYZTensorFourier(
            mpol=mpol, ntor=ntor, stellsym=True, nfp=nfp_n, quadpoints_phi=phis_n, quadpoints_theta=thetas_n
        )
        s_n.fit_to_curve(ma_n, 0.1, flip_theta=True)
        base_curve0 = bs_n.coils[0].curve.curve if hasattr(bs_n.coils[0].curve, "curve") else bs_n.coils[0].curve
        alias_curve = CurveXYZFourier(base_curve0.quadpoints, base_curve0.order, dofs=base_curve0.dofs)
        vol_n = Volume(s_n)
        booz_mixed = BoozerSurface(bs_n, s_n, vol_n, vol_n.J(), constraint_weight=1.0)
        self.assertEqual(booz_mixed.boozer_type, "ls")
        G0_n = sum(abs(c.current.get_value()) for c in bs_n.coils) * constants.mu_0
        res_ex = booz_mixed.solve_residual_equation_exactly_newton(tol=1e-12, maxiter=20, iota=-0.406, G=G0_n)
        self.assertTrue(res_ex["success"])
        self.assertEqual(res_ex["type"], "exact")

        rev_bs_n = BiotSavart(list(reversed(bs_n.coils)))
        sub_bs_n = BiotSavart(list(bs_n.coils[:1]))
        # BoozerResidual.compute() reads res['weight_inv_modB'] before branching on res['type'] == 'ls'.
        booz_mixed.res = dict(res_ex, weight_inv_modB=False)
        mixed_exact_objs = [
            ("major_radius", MajorRadius(booz_mixed)),
            ("iotas", Iotas(booz_mixed)),
            ("volume_boozer", VolumeBoozer(booz_mixed)),
            ("minor_radius", MinorRadius(booz_mixed)),
            ("nqs_reordered", NonQuasiSymmetricRatio(booz_mixed, rev_bs_n, sDIM=4)),
            ("nqs_subset", NonQuasiSymmetricRatio(booz_mixed, sub_bs_n, sDIM=4)),
            ("nqs_field_sum", NonQuasiSymmetricRatio(booz_mixed, MagneticFieldSum([sub_bs_n]), sDIM=4)),
            ("br_exact_subset", BoozerResidual(booz_mixed, sub_bs_n)),
        ]
        mixed_conv = {name: obj.dJ(partials=True) for name, obj in mixed_exact_objs}
        booz_mixed.res = dict(res_ex, weight_inv_modB=False, success=False, PLU=None)
        booz_mixed.need_to_run_code = False
        for name, obj in mixed_exact_objs:
            with self.subTest(mixed_exact=name):
                obj.recompute_bell()
                fail_d = obj.dJ(partials=True)
                conv_d = mixed_conv[name]
                self.assertIn(alias_curve, conv_d.data)
                self.assertEqual(list(fail_d.data.keys()), list(conv_d.data.keys()))
                for k, ref_arr in conv_d.data.items():
                    self.assertEqual(fail_d.data[k].shape, ref_arr.shape)
                    self.assertTrue(np.all(np.isnan(fail_d.data[k])))

        # 3. Reverse mixed solver mode B: boozer_type='exact' (constraint_weight=None) solved via LS Newton (res['type']=='ls').
        _, _, ma_b, nfp_b, bs_b = get_data("giuliani")
        base_b0 = bs_b.coils[0].curve.curve if hasattr(bs_b.coils[0].curve, "curve") else bs_b.coils[0].curve
        alias_b = CurveXYZFourier(base_b0.quadpoints, base_b0.order, dofs=base_b0.dofs)
        s_b = SurfaceXYZTensorFourier(
            mpol=3, ntor=3, stellsym=True, nfp=nfp_b, quadpoints_phi=phis, quadpoints_theta=thetas
        )
        s_b.fit_to_curve(ma_b, 0.1, flip_theta=True)
        vol_b = Volume(s_b)
        booz_ls_on_exact = BoozerSurface(bs_b, s_b, vol_b, vol_b.J(), constraint_weight=None)
        self.assertEqual(booz_ls_on_exact.boozer_type, "exact")
        G0_b = sum(abs(c.current.get_value()) for c in bs_b.coils) * constants.mu_0
        booz_ls_on_exact.minimize_boozer_penalty_constraints_LBFGS(
            tol=1e-10, maxiter=500, constraint_weight=1.0, iota=0.4, G=G0_b, limited_memory=False
        )
        booz_ls_on_exact.need_to_run_code = True
        res_ls_b = booz_ls_on_exact.minimize_boozer_penalty_constraints_newton(
            tol=1e-11, maxiter=40, constraint_weight=1.0, iota=booz_ls_on_exact.res["iota"], G=booz_ls_on_exact.res["G"]
        )
        self.assertTrue(res_ls_b["success"])
        self.assertEqual(res_ls_b["type"], "ls")
        mr_b = MajorRadius(booz_ls_on_exact)
        conv_b = mr_b.dJ(partials=True)
        self.assertNotIn(alias_b, conv_b.data)
        booz_ls_on_exact.res = dict(res_ls_b, success=False, PLU=None)
        booz_ls_on_exact.need_to_run_code = False
        mr_b.recompute_bell()
        fail_b = mr_b.dJ(partials=True)
        self.assertNotIn(alias_b, fail_b.data)
        self.assertEqual(list(fail_b.data.keys()), list(conv_b.data.keys()))

    def test_mpi_boozer_mixed_converged_and_failed_plu_parity(self):
        """Real 2-rank MPI sum_across_comm completes without deadlock or shape crash on mixed converged/PLU=None ranks."""
        mpirun = shutil.which("mpirun")
        if mpirun is None or importlib.util.find_spec("mpi4py") is None:
            self.skipTest("mpirun or mpi4py unavailable")

        mpi_script = """
import json
import math
import numpy as np
from mpi4py import MPI
from scipy import constants

from simsopt.configs.zoo import get_data
from simsopt.field import BiotSavart, Coil, Current
from simsopt.field.magneticfield import MagneticFieldSum
from simsopt.geo import (
    BoozerResidual,
    BoozerSurface,
    CurveXYZFourier,
    MajorRadius,
    NonQuasiSymmetricRatio,
    SurfaceXYZTensorFourier,
    Volume,
)
from simsopt.objectives import MPIObjective

comm = MPI.COMM_WORLD
rank = comm.rank
size = comm.size
if size != 2:
    raise RuntimeError(f"Expected 2 MPI ranks, got {size}")

_, _, ma, nfp, bs_base = get_data("giuliani")
tf_curve = CurveXYZFourier(16, 1)
tf_curve.set("xc(0)", 1.0)
tf_curve.set("xc(1)", 0.5)
tf_curve.set("zs(1)", 0.5)
tf_curve.fix_all()
tf_curr = Current(0.0)
tf_curr.fix_all()
coils = [Coil(tf_curve, tf_curr)] + list(bs_base.coils)
bs = BiotSavart(coils)
rev_bs = BiotSavart(list(reversed(coils)))
sub_bs = BiotSavart(list(coils[:3]))

_, _, _, _, bs_fixed_disjoint = get_data("giuliani")
bs_fixed_disjoint.fix_all()
field_sum = MagneticFieldSum([bs_fixed_disjoint, rev_bs])

booz_list = []
for k in range(2):
    phis = np.linspace(0, 1 / (2 * nfp), 8, endpoint=False)
    thetas = np.linspace(0, 1, 8, endpoint=False)
    s = SurfaceXYZTensorFourier(
        mpol=3, ntor=3, stellsym=True, nfp=nfp, quadpoints_phi=phis, quadpoints_theta=thetas
    )
    s.fit_to_curve(ma, 0.1 + 0.01 * k, flip_theta=True)
    vol = Volume(s)
    booz = BoozerSurface(
        bs, s, vol, vol.J(), constraint_weight=1.0,
        options={"verbose": False, "bfgs_tol": 1e-10, "newton_tol": 1e-11},
    )
    G0 = sum(abs(c.current.get_value()) for c in bs.coils) * constants.mu_0
    res = booz.run_code(0.4, G=G0)
    if not res["success"]:
        raise RuntimeError(f"Initial LS solve failed on rank {rank}")
    booz_list.append(booz)

# Mixed-mode exact Newton solve on constraint_weight=1.0 surfaces with a shared-DOF alias.
_, _, ma_n, nfp_n, bs_n = get_data("ncsx")
base_c0 = bs_n.coils[0].curve.curve if hasattr(bs_n.coils[0].curve, "curve") else bs_n.coils[0].curve
alias_c0 = CurveXYZFourier(base_c0.quadpoints, base_c0.order, dofs=base_c0.dofs)
exact_booz_list = []
for k in range(2):
    phis_n = np.linspace(0, 1 / nfp_n, 5, endpoint=False)
    thetas_n = np.linspace(0, 1, 5, endpoint=False)
    s_n = SurfaceXYZTensorFourier(
        mpol=2, ntor=2, stellsym=True, nfp=nfp_n, quadpoints_phi=phis_n, quadpoints_theta=thetas_n
    )
    s_n.fit_to_curve(ma_n, 0.1 + 0.005 * k, flip_theta=True)
    vol_n = Volume(s_n)
    b_ex = BoozerSurface(bs_n, s_n, vol_n, vol_n.J(), constraint_weight=1.0)
    G0_n = sum(abs(c.current.get_value()) for c in bs_n.coils) * constants.mu_0
    r_ex = b_ex.solve_residual_equation_exactly_newton(tol=1e-12, maxiter=20, iota=-0.406, G=G0_n)
    if not r_ex["success"]:
        raise RuntimeError(f"Initial exact solve failed on rank {rank}")
    exact_booz_list.append(b_ex)

cases = [
    ("br_subset", MPIObjective([BoozerResidual(b, sub_bs) for b in booz_list], comm, needs_splitting=True)),
    ("nqs_reordered_hetero", MPIObjective([NonQuasiSymmetricRatio(b, rev_bs, sDIM=6) for b in booz_list], comm, needs_splitting=True)),
    ("nqs_field_sum", MPIObjective([NonQuasiSymmetricRatio(b, field_sum, sDIM=6) for b in booz_list], comm, needs_splitting=True)),
    ("mixed_exact_mr", MPIObjective([MajorRadius(b) for b in exact_booz_list], comm, needs_splitting=True)),
]

# Rank 1 fails with PLU=None; Rank 0 stays converged.
if rank == 1:
    booz_list[1].res = dict(booz_list[1].res, success=False, PLU=None)
    booz_list[1].need_to_run_code = False
    booz_list[1]._invalidate_children()
    exact_booz_list[1].res = dict(exact_booz_list[1].res, success=False, PLU=None)
    exact_booz_list[1].need_to_run_code = False
    exact_booz_list[1]._invalidate_children()

out = {"size": size, "cases": {}}
for label, mpi_obj in cases:
    j_val = float(mpi_obj.J())
    d_part = mpi_obj.dJ(partials=True)
    g_val = np.asarray(mpi_obj.dJ(), dtype=float)
    out["cases"][label] = {
        "j_is_nan": math.isnan(j_val),
        "n_keys": len(d_part.data),
        "grad_len": int(g_val.size),
        "expected_grad_len": int(mpi_obj.x.size),
        "all_nan_grad": bool(np.all(np.isnan(g_val))),
        "any_nan_grad": bool(np.any(np.isnan(g_val))),
        "has_alias": alias_c0 in d_part.data,
    }

comm.Barrier()
if rank == 0:
    print(json.dumps(out, sort_keys=True))
"""
        env = dict(os.environ)
        env.setdefault("OMPI_MCA_rmaps_base_oversubscribe", "1")
        env.setdefault("OMPI_MCA_btl_vader_single_copy_mechanism", "none")
        env.setdefault("PMIX_MCA_gds", "hash")
        env.setdefault("HWLOC_COMPONENTS", "-gl")
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        proc = subprocess.run(
            [mpirun, "-np", "2", sys.executable, "-c", mpi_script],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"2-rank MPI probe failed (rc={proc.returncode}):\\nSTDOUT:\\n{proc.stdout}\\nSTDERR:\\n{proc.stderr}",
        )
        lines = [line.strip() for line in proc.stdout.splitlines() if line.strip().startswith("{")]
        self.assertEqual(len(lines), 1, f"Unexpected MPI output: {proc.stdout!r}")
        summary = json.loads(lines[0])
        self.assertEqual(summary["size"], 2)
        cases = summary["cases"]

        self.assertTrue(cases["br_subset"]["j_is_nan"])
        self.assertEqual(cases["br_subset"]["n_keys"], 6)
        self.assertEqual(cases["br_subset"]["grad_len"], cases["br_subset"]["expected_grad_len"])
        self.assertTrue(cases["br_subset"]["any_nan_grad"])

        for label in ("nqs_reordered_hetero", "nqs_field_sum"):
            self.assertTrue(cases[label]["j_is_nan"], label)
            self.assertEqual(cases[label]["n_keys"], 10, label)
            self.assertEqual(cases[label]["grad_len"], cases[label]["expected_grad_len"], label)
            self.assertTrue(cases[label]["all_nan_grad"], label)

        self.assertTrue(cases["mixed_exact_mr"]["j_is_nan"])
        self.assertTrue(cases["mixed_exact_mr"]["has_alias"])
        self.assertEqual(cases["mixed_exact_mr"]["n_keys"], 7)
        self.assertEqual(cases["mixed_exact_mr"]["grad_len"], cases["mixed_exact_mr"]["expected_grad_len"])
        self.assertTrue(cases["mixed_exact_mr"]["all_nan_grad"])


if __name__ == "__main__":
    unittest.main()
