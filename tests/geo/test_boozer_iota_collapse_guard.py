import unittest

import numpy as np
from scipy import constants
from scipy.optimize import minimize

from simsopt.configs.zoo import get_data
from simsopt.geo.boozersurface import BoozerSurface
from simsopt.geo.surfaceobjectives import Area
from .surface_test_helpers import get_surface

# Fraction of the reference iota below which a BFGS iterate counts as collapsed.
IOTA_COLLAPSE_FRACTION = 0.3
# Starting iota for the solves below; the converged surface has iota near 0.4.
IOTA_GUESS = 0.4
BFGS_MAXITER = 700


def _giuliani_boozer_ls_surface():
    """A small BoozerLS problem on the Giuliani coils, with G started from Ampere's law."""
    _, _, ma, nfp, bs = get_data("giuliani")
    current_sum = sum(abs(c.current.get_value()) for c in bs.coils)
    G0 = current_sum * constants.mu_0
    s = get_surface("SurfaceXYZTensorFourier", True, nfp=nfp)
    s.fit_to_curve(ma, 0.1)
    area = Area(s)
    npoints = s.quadpoints_phi.size * s.quadpoints_theta.size * 3
    boozer_surface = BoozerSurface(bs, s, area, area.J(), constraint_weight=100. / npoints,
                                   options={"verbose": False})
    return boozer_surface, G0


def _bfgs(boozer_surface, G0, **kwargs):
    return boozer_surface.minimize_boozer_penalty_constraints_LBFGS(
        tol=1e-10, maxiter=BFGS_MAXITER, constraint_weight=boozer_surface.constraint_weight,
        iota=IOTA_GUESS, G=G0, limited_memory=False, **kwargs)


class ScipyStopIterationContractTest(unittest.TestCase):
    def test_bfgs_callback_stopiteration_marks_unsuccessful_status_99(self):
        """
        The guard relies on scipy ending a BFGS solve with status 99 and
        success False when the callback raises StopIteration.
        """
        def fun(x):
            return float(np.sum((x - 3.)**2)), 2. * (x - 3.)

        calls = [0]

        def callback(intermediate_result):
            calls[0] += 1
            self.assertEqual(intermediate_result.x.shape, (2,))
            if calls[0] >= 2:
                raise StopIteration

        res = minimize(fun, np.array([-10., -10.]), jac=True, method="BFGS", callback=callback,
                       options={"maxiter": 1500, "gtol": 1e-12})
        self.assertFalse(res.success)
        self.assertEqual(res.status, 99)
        self.assertLessEqual(res.nit, 2)


class BoozerLBFGSIotaCollapseGuardTest(unittest.TestCase):
    def test_guard_none_is_byte_identical_to_legacy(self):
        """
        Passing None for both guard arguments takes the same trajectory as
        omitting them.
        """
        boozer_a, G0 = _giuliani_boozer_ls_surface()
        res_a = _bfgs(boozer_a, G0)
        boozer_b, G0 = _giuliani_boozer_ls_surface()
        res_b = _bfgs(boozer_b, G0, iota_collapse_fraction=None, iota_reference=None)
        self.assertEqual(res_a["iter"], res_b["iter"])
        self.assertEqual(res_a["iota"], res_b["iota"])
        self.assertEqual(res_a["fun"], res_b["fun"])
        self.assertFalse(res_a["iota_collapsed"])
        self.assertFalse(res_b["iota_collapsed"])

    def test_healthy_solve_with_guard_enabled_is_unaffected(self):
        """
        A solve that stays near its reference iota converges with the guard on.
        """
        boozer_surface, G0 = _giuliani_boozer_ls_surface()
        res = _bfgs(boozer_surface, G0, iota_collapse_fraction=IOTA_COLLAPSE_FRACTION, iota_reference=IOTA_GUESS)
        self.assertFalse(res["iota_collapsed"])
        self.assertTrue(res["success"])
        self.assertGreater(abs(res["iota"]), IOTA_COLLAPSE_FRACTION * IOTA_GUESS)

    def test_guard_trips_early_when_iota_below_floor(self):
        """
        A floor above the reachable iota stops the solve after fewer iterations
        than the unguarded solve and reports failure.
        """
        boozer_full, G0 = _giuliani_boozer_ls_surface()
        res_full = _bfgs(boozer_full, G0)
        boozer_guard, G0 = _giuliani_boozer_ls_surface()
        # The floor 0.3 * 10 = 3 lies far above the converged iota.
        res_guard = _bfgs(boozer_guard, G0, iota_collapse_fraction=IOTA_COLLAPSE_FRACTION, iota_reference=10.)
        self.assertFalse(res_full["iota_collapsed"])
        self.assertTrue(res_guard["iota_collapsed"])
        self.assertFalse(res_guard["success"])
        self.assertLess(res_guard["iter"], res_full["iter"])

    def test_run_code_returns_collapsed_result_without_newton_polish(self):
        """
        run_code returns the failed BFGS result of a collapsed solve and skips
        the Newton polish, whose result would carry a Hessian factorization.
        """
        boozer_surface, G0 = _giuliani_boozer_ls_surface()
        res = boozer_surface.run_code(IOTA_GUESS, G=G0, iota_collapse_fraction=IOTA_COLLAPSE_FRACTION,
                                      iota_reference=10.)
        self.assertTrue(res["iota_collapsed"])
        self.assertFalse(res["success"])
        self.assertNotIn("PLU", res)

    def test_invalid_guard_arguments_raise_before_any_dof_change(self):
        """
        Out-of-range or non-numeric guard arguments raise ValueError naming the
        argument, and leave the surface untouched.
        """
        boozer_surface, G0 = _giuliani_boozer_ls_surface()
        dofs0 = boozer_surface.surface.get_dofs().copy()
        bad_fraction = [0., 1., -0.2, 1.5, np.nan, np.inf, True, "0.3"]
        bad_reference = [0., np.nan, -np.inf, False, "0.4"]
        for value in bad_fraction:
            with self.subTest(iota_collapse_fraction=value):
                with self.assertRaisesRegex(ValueError, "iota_collapse_fraction"):
                    boozer_surface.run_code(IOTA_GUESS, G=G0, iota_collapse_fraction=value)
                with self.assertRaisesRegex(ValueError, "iota_collapse_fraction"):
                    _bfgs(boozer_surface, G0, iota_collapse_fraction=value)
        for value in bad_reference:
            with self.subTest(iota_reference=value):
                with self.assertRaisesRegex(ValueError, "iota_reference"):
                    boozer_surface.run_code(IOTA_GUESS, G=G0, iota_collapse_fraction=IOTA_COLLAPSE_FRACTION,
                                            iota_reference=value)
                with self.assertRaisesRegex(ValueError, "iota_reference"):
                    _bfgs(boozer_surface, G0, iota_reference=value)
        np.testing.assert_array_equal(boozer_surface.surface.get_dofs(), dofs0)
        self.assertTrue(boozer_surface.need_to_run_code)


if __name__ == "__main__":
    unittest.main()
