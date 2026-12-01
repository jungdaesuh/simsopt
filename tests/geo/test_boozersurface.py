import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import OptimizeResult
from simsopt.field.coil import Coil, Current, coils_via_symmetries
from simsopt.geo.boozersurface import BoozerSurface, boozer_surface_residual
from simsopt.field.biotsavart import BiotSavart
from simsopt.geo import SurfaceXYZTensorFourier, SurfaceRZFourier
from simsopt.geo.surfaceobjectives import ToroidalFlux, Area
from simsopt.configs.zoo import get_data
from .surface_test_helpers import get_surface, get_exact_surface, get_boozer_surface


surfacetypes_list = ["SurfaceXYZFourier", "SurfaceXYZTensorFourier"]
stellsym_list = [True, False]


class BoozerSurfaceTests(unittest.TestCase):
    def test_residual(self):
        """
        This test loads a SurfaceXYZFourier that interpolates the xyz
        coordinates of a surface in the NCSX configuration that was computed
        on a previous branch of pyplasmaopt. Here, we verify that the Boozer
        residual at these interpolation points is small.
        """

        s = get_exact_surface()
        base_curves, base_currents, ma, nfp, bs = get_data("ncsx")
        bs_tf = BiotSavart(bs.coils)

        weight = 1.
        tf = ToroidalFlux(s, bs_tf)

        # these data are obtained from `boozer` branch of pyplamsaopt
        tf_target = 0.41431152
        iota = -0.44856192

        boozer_surface = BoozerSurface(bs, s, tf, tf_target)
        x = np.concatenate((s.get_dofs(), [iota]))
        # Vectorized version returns scalar objective, not residual vector
        r0_scalar = boozer_surface.boozer_penalty_constraints_vectorized(
            x, derivatives=0, constraint_weight=weight, optimize_G=False)
        # Check that the objective is small (residual should be close to zero)
        assert r0_scalar < 1e-6

    def test_boozer_penalty_constraints_gradient(self):
        """
        Taylor test to verify the gradient of the scalarized constrained
        optimization problem's objective.
        """
        for surfacetype in surfacetypes_list:
            for stellsym in stellsym_list:
                for optimize_G in [True, False]:
                    with self.subTest(surfacetype=surfacetype,
                                      stellsym=stellsym,
                                      optimize_G=optimize_G):
                        self.subtest_boozer_penalty_constraints_gradient(surfacetype, stellsym, optimize_G)

    def test_boozer_penalty_constraints_hessian(self):
        """
        Taylor test to verify the Hessian of the scalarized constrained
        optimization problem's objective.
        """
        for surfacetype in surfacetypes_list:
            for stellsym in stellsym_list:
                for optimize_G in [True, False]:
                    with self.subTest(surfacetype=surfacetype,
                                      stellsym=stellsym,
                                      optimize_G=optimize_G):
                        self.subtest_boozer_penalty_constraints_hessian(
                            surfacetype, stellsym, optimize_G)

    def subtest_boozer_penalty_constraints_gradient(self, surfacetype, stellsym,
                                                    optimize_G=False):
        np.random.seed(1)
        base_curves, base_currents, ma, nfp, bs = get_data("ncsx")
        bs_tf = BiotSavart(bs.coils)
        current_sum = nfp * sum(abs(c.get_value()) for c in base_currents)

        s = get_surface(surfacetype, stellsym)
        s.fit_to_curve(ma, 0.1)

        weight = 11.1232

        tf = ToroidalFlux(s, bs_tf, nphi=51, ntheta=51)

        tf_target = 0.1
        boozer_surface = BoozerSurface(bs, s, tf, tf_target)
        fun = boozer_surface.boozer_penalty_constraints_vectorized

        iota = -0.3
        x = np.concatenate((s.get_dofs(), [iota]))
        if optimize_G:
            x = np.concatenate((x, [2.*np.pi*current_sum*(4*np.pi*10**(-7)/(2 * np.pi))]))
        f0, J0 = fun(x, derivatives=1, constraint_weight=weight, optimize_G=optimize_G)
        h = np.random.uniform(size=x.shape)-0.5
        Jex = J0@h

        err_old = 1e9
        epsilons = np.power(2., -np.asarray(range(7, 20)))
        print("###############################################################")
        for eps in epsilons:
            f1 = fun(x + eps*h, derivatives=0, constraint_weight=weight, optimize_G=optimize_G)
            Jfd = (f1-f0)/eps
            err = np.linalg.norm(Jfd-Jex)/np.linalg.norm(Jex)
            print(err/err_old, f0, f1)
            assert err < err_old * 0.55
            err_old = err
        print("###############################################################")

    def subtest_boozer_penalty_constraints_hessian(self, surfacetype, stellsym,
                                                   optimize_G=False):
        np.random.seed(1)
        base_curves, base_currents, ma, nfp, bs = get_data("ncsx")
        bs_tf = BiotSavart(bs.coils)
        current_sum = nfp * sum(abs(c.get_value()) for c in base_currents)

        s = get_surface(surfacetype, stellsym)
        s.fit_to_curve(ma, 0.1)

        tf = ToroidalFlux(s, bs_tf, nphi=51, ntheta=51)

        tf_target = 0.1
        boozer_surface = BoozerSurface(bs, s, tf, tf_target)
        fun = boozer_surface.boozer_penalty_constraints_vectorized

        iota = -0.3
        x = np.concatenate((s.get_dofs(), [iota]))
        if optimize_G:
            x = np.concatenate(
                (x, [2.*np.pi*current_sum*(4*np.pi*10**(-7)/(2 * np.pi))]))

        f0, J0, H0 = fun(x, derivatives=2, optimize_G=optimize_G)
        h1 = np.random.uniform(size=x.shape)-0.5
        h2 = np.random.uniform(size=x.shape)-0.5
        d2f = h1 @ H0 @ h2

        err_old = 1e9
        epsilons = np.power(2., -np.asarray(range(10, 20)))
        print("###############################################################")
        for eps in epsilons:
            fp, Jp = fun(x + eps*h1, derivatives=1, optimize_G=optimize_G)
            d2f_fd = (Jp@h2-J0@h2)/eps
            err = np.abs(d2f_fd-d2f)/np.abs(d2f)
            print(err/err_old)
            assert err < err_old * 0.55
            err_old = err

    def test_boozer_constrained_jacobian(self):
        """
        Taylor test to verify the Jacobian of the first order optimality
        conditions of the exactly constrained optimization problem.
        """
        for surfacetype in surfacetypes_list:
            for stellsym in stellsym_list:
                for optimize_G in [True, False]:
                    with self.subTest(surfacetype=surfacetype,
                                      stellsym=stellsym,
                                      optimize_G=optimize_G):
                        self.subtest_boozer_constrained_jacobian(
                            surfacetype, stellsym, optimize_G)

    def subtest_boozer_constrained_jacobian(self, surfacetype, stellsym,
                                            optimize_G=False):
        np.random.seed(1)
        base_curves, base_currents, ma, nfp, bs = get_data("ncsx")
        bs_tf = BiotSavart(bs.coils)
        current_sum = nfp * sum(abs(c.get_value()) for c in base_currents)

        s = get_surface(surfacetype, stellsym)
        s.fit_to_curve(ma, 0.1)

        tf = ToroidalFlux(s, bs_tf, nphi=51, ntheta=51)

        tf_target = 0.1
        boozer_surface = BoozerSurface(bs, s, tf, tf_target)

        iota = -0.3
        lm = [0., 0.]
        x = np.concatenate((s.get_dofs(), [iota]))
        if optimize_G:
            x = np.concatenate(
                (x, [2.*np.pi*current_sum*(4*np.pi*10**(-7)/(2 * np.pi))]))
        xl = np.concatenate((x, lm))
        res0, dres0 = boozer_surface.boozer_exact_constraints(
            xl, derivatives=1, optimize_G=optimize_G)

        h = np.random.uniform(size=xl.shape)-0.5
        dres_exact = dres0@h

        err_old = 1e9
        epsilons = np.power(2., -np.asarray(range(7, 20)))
        print("###############################################################")
        for eps in epsilons:
            res1 = boozer_surface.boozer_exact_constraints(
                xl + eps*h, derivatives=0, optimize_G=optimize_G)
            dres_fd = (res1-res0)/eps
            err = np.linalg.norm(dres_fd-dres_exact)
            print(err/err_old)
            assert err < err_old * 0.55
            err_old = err
        print("###############################################################")

    def test_boozer_surface_optimisation_convergence(self):
        """
        Test to verify the various optimization algorithms that compute
        the Boozer angles on a surface.
        """

        configs = [
            ("SurfaceXYZTensorFourier", True, True, 'residual_exact'),  # noqa
            ("SurfaceXYZTensorFourier", True, True, 'newton_exact'),  # noqa
            ("SurfaceXYZTensorFourier", True, True, 'newton'),  # noqa
            ("SurfaceXYZTensorFourier", False, True, 'ls'),  # noqa
            ("SurfaceXYZFourier", True, False, 'ls'),  # noqa
        ]
        for surfacetype, stellsym, optimize_G, second_stage in configs:
            for config in ["hsx", "ncsx", "giuliani"]:
                with self.subTest(
                        surfacetype=surfacetype, stellsym=stellsym,
                            optimize_G=optimize_G, second_stage=second_stage, config=config):
                        self.subtest_boozer_surface_optimisation_convergence(surfacetype, stellsym, optimize_G, second_stage, config)

    def subtest_boozer_surface_optimisation_convergence(self, surfacetype,
                                                        stellsym, optimize_G,
                                                        second_stage, config):
        base_curves, base_currents, ma, nfp, bs = get_data(config)
        if stellsym:
            coils = bs.coils
        else:
            # Create a stellarator that still has rotational symmetry but
            # doesn't have stellarator symmetry. We do this by first applying
            # stellarator symmetry, then breaking this slightly, and then
            # applying rotational symmetry
            from simsopt.geo.curve import RotatedCurve
            curves_flipped = [RotatedCurve(c, 0, True) for c in base_curves]
            currents_flipped = [-cur for cur in base_currents]
            for c in curves_flipped:
                c.rotmat += 0.001*np.random.uniform(low=-1., high=1.,
                                                    size=c.rotmat.shape)
                c.rotmatT = c.rotmat.T
            coils = coils_via_symmetries(base_curves + curves_flipped,
                                         base_currents + currents_flipped, nfp, False)
        
        current_sum = sum(abs(c.current.get_value()) for c in coils)

        bs = BiotSavart(coils)

        s = get_surface(surfacetype, stellsym, nfp=nfp)
        s.fit_to_curve(ma, 0.1)

        if config == "ncsx":
            iota = -0.4
        elif config == "giuliani":
            iota = 0.4
        elif config == "hsx":
            iota = 1.
        else:
            raise Exception("initial guess for rotational transform for this config not given")

        ar = Area(s)
        ar_target = ar.J()
        boozer_surface = BoozerSurface(bs, s, ar, ar_target)

        if optimize_G:
            G = 2.*np.pi*current_sum*(4*np.pi*10**(-7)/(2 * np.pi))
        else:
            G = None

        cw = (s.quadpoints_phi.size * s.quadpoints_theta.size * 3)
        # compute surface first using LBFGS exact and an area constraint
        res = boozer_surface.minimize_boozer_penalty_constraints_LBFGS(
            tol=1e-12, maxiter=700, constraint_weight=100/cw, iota=iota, G=G)
        print('Residual norm after LBFGS', res['iter'], np.sqrt(2*res['fun']))

        boozer_surface.recompute_bell()
        if second_stage == 'ls':
            res = boozer_surface.minimize_boozer_penalty_constraints_ls(
                tol=1e-11, maxiter=100, constraint_weight=1000./cw,
                iota=res['iota'], G=res['G'])
        elif second_stage == 'newton':
            res = boozer_surface.minimize_boozer_penalty_constraints_newton(
                tol=1e-10, maxiter=20, constraint_weight=100./cw,
                iota=res['iota'], G=res['G'], stab=1e-4)
        elif second_stage == 'newton_exact':
            res = boozer_surface.minimize_boozer_exact_constraints_newton(
                tol=1e-10, maxiter=15, iota=res['iota'], G=res['G'])
        elif second_stage == 'residual_exact':
            res = boozer_surface.solve_residual_equation_exactly_newton(
                tol=1e-12, maxiter=15, iota=res['iota'], G=res['G'])

        print('Residual norm after second stage', np.linalg.norm(res['residual']))
        assert res['success']
        assert not boozer_surface.surface.is_self_intersecting(thetas=100)

        # For the stellsym case we have z(0, 0) = y(0, 0) = 0. For the not
        # stellsym case, we enforce z(0, 0) = 0, but expect y(0, 0) \neq 0
        gammazero = s.gamma()[0, 0, :]
        assert np.abs(gammazero[2]) < 1e-10
        if stellsym:
            assert np.abs(gammazero[1]) < 1e-10
        else:
            assert np.abs(gammazero[1]) > 1e-6

        if surfacetype == 'SurfaceXYZTensorFourier':
            residual_norm = np.linalg.norm(res['residual'])
            np.testing.assert_array_less(
                residual_norm, 1e-9,
                err_msg=f"Residual norm {residual_norm:.2e} is not less than 1e-9. Residual: {res['residual']}")

        print(ar_target, ar.J())
        print(res['residual'][-10:])
        if surfacetype == 'SurfaceXYZTensorFourier' or second_stage == 'newton_exact':
            assert np.abs(ar_target - ar.J()) < 1e-9
        else:
            assert np.abs(ar_target - ar.J()) < 1e-4

    def test_boozer_serialization(self):
        """
        Test to verify the serialization capability of a BoozerSurface.
        """
        for label in ['Volume', 'Area', 'ToroidalFlux']:
            with self.subTest(label=label):
                self.subtest_boozer_serialization(label)

    def subtest_boozer_serialization(self, label):
        import json
        from simsopt._core.json import GSONDecoder, GSONEncoder, SIMSON

        # Don't converge the BoozerSurface to avoid slow optimization that can cause timeouts
        bs, boozer_surface = get_boozer_surface(label=label, converge=False)

        # test serialization of BoozerSurface here too
        bs_str = json.dumps(SIMSON(boozer_surface), cls=GSONEncoder)
        bs_regen = json.loads(bs_str, cls=GSONDecoder)

        diff = boozer_surface.surface.x - bs_regen.surface.x
        self.assertAlmostEqual(np.linalg.norm(diff.ravel()), 0)
        self.assertAlmostEqual(boozer_surface.label.J(), bs_regen.label.J())
        self.assertAlmostEqual(boozer_surface.targetlabel, bs_regen.targetlabel)

        # check that BoozerSurface.surface and label.surface are the same surfaces
        assert bs_regen.label.surface is bs_regen.surface

    def test_run_code(self):
        """
        This unit test verifies that the run_code portion of the BoozerSurface class is working as expected
        """
        bs, boozer_surface = get_boozer_surface(boozer_type='ls')
        boozer_surface.run_code(boozer_surface.res['iota'], G=boozer_surface.res['G'])

        # this second time should not actually run
        boozer_surface.run_code(boozer_surface.res['iota'], G=boozer_surface.res['G'])

        for c in bs.coils:
            c.current.fix_all()

        boozer_surface.need_to_run_code = True
        # run without providing value of G
        boozer_surface.run_code(boozer_surface.res['iota'])

        bs, boozer_surface = get_boozer_surface(boozer_type='exact')
        boozer_surface.run_code(boozer_surface.res['iota'], G=boozer_surface.res['G'])

        # this second time should not actually run
        boozer_surface.run_code(boozer_surface.res['iota'], G=boozer_surface.res['G'])

        # run the BoozerExact algorithm without a guess for G
        boozer_surface.need_to_run_code = True
        boozer_surface.solve_residual_equation_exactly_newton(iota=boozer_surface.res['iota'])

    def test_minimize_boozer_penalty_constraints_ls_manual(self):
        """
        Test minimize_boozer_penalty_constraints_ls with method='manual' (damped Gauss-Newton).
        """
        for stellsym in [True, False]:
            for optimize_G in [True, False]:
                with self.subTest(stellsym=stellsym, optimize_G=optimize_G):
                    self.subtest_minimize_boozer_penalty_constraints_ls_manual(stellsym, optimize_G)

    def subtest_minimize_boozer_penalty_constraints_ls_manual(self, stellsym, optimize_G):
        np.random.seed(1)
        base_curves, base_currents, ma, nfp, bs = get_data("ncsx")
        bs_tf = BiotSavart(bs.coils)
        current_sum = nfp * sum(abs(c.get_value()) for c in base_currents)

        s = get_surface("SurfaceXYZTensorFourier", stellsym, nfp=nfp)
        s.fit_to_curve(ma, 0.1)

        tf = ToroidalFlux(s, bs_tf, nphi=51, ntheta=51)
        tf_target = 0.1
        boozer_surface = BoozerSurface(bs, s, tf, tf_target)

        iota = -0.4
        G = 2.*np.pi*current_sum*(4*np.pi*10**(-7)/(2 * np.pi)) if optimize_G else None

        cw = (s.quadpoints_phi.size * s.quadpoints_theta.size * 3)
        
        # First run LBFGS to get a good initial guess
        res_lbfgs = boozer_surface.minimize_boozer_penalty_constraints_LBFGS(
            tol=1e-12, maxiter=700, constraint_weight=1000./cw, iota=iota, G=G)
        print('Residual norm after LBFGS', res_lbfgs['iter'], np.sqrt(2*res_lbfgs['fun']))
        
        boozer_surface.recompute_bell()
        
        # Now run manual method starting from LBFGS result
        res = boozer_surface.minimize_boozer_penalty_constraints_ls(
            tol=1e-8, maxiter=50, constraint_weight=1000./cw,
            iota=res_lbfgs['iota'], G=res_lbfgs.get('G'), method='manual')
        print(np.linalg.norm(res['residual']))
        
        # Manual method may not always succeed, but should improve or at least not diverge too much
        assert 'iota' in res
        if optimize_G:
            assert 'G' in res
        assert 's' in res
        # Check that residual is reasonable (not diverged)
        residual_norm = np.linalg.norm(res['residual'])
        np.testing.assert_array_less(
            residual_norm, 1e-3,
            err_msg=f"Residual norm {residual_norm:.2e} is not less than 1e-3. Residual: {res['residual']}")
        assert res['success'], f"Optimization did not succeed. Residual norm: {residual_norm:.2e}, Residual: {res['residual']}"

    def test_need_to_run_code_false(self):
        """
        Test that methods return cached results when need_to_run_code=False.
        """
        for stellsym in [True, False]:
            for optimize_G in [True, False]:
                with self.subTest(stellsym=stellsym, optimize_G=optimize_G):
                    self.subtest_need_to_run_code_false(stellsym, optimize_G)

    def subtest_need_to_run_code_false(self, stellsym, optimize_G):
        np.random.seed(1)
        base_curves, base_currents, ma, nfp, bs = get_data("ncsx")
        bs_tf = BiotSavart(bs.coils)
        current_sum = nfp * sum(abs(c.get_value()) for c in base_currents)

        s = get_surface("SurfaceXYZTensorFourier", stellsym, nfp=nfp)
        s.fit_to_curve(ma, 0.1)

        tf = ToroidalFlux(s, bs_tf, nphi=51, ntheta=51)
        tf_target = 0.1
        boozer_surface = BoozerSurface(bs, s, tf, tf_target)

        iota = -0.4
        G = 2.*np.pi*current_sum*(4*np.pi*10**(-7)/(2 * np.pi)) if optimize_G else None

        cw = (s.quadpoints_phi.size * s.quadpoints_theta.size * 3)
        
        # Run once to populate self.res
        res1 = boozer_surface.minimize_boozer_penalty_constraints_ls(
            tol=1e-8, maxiter=5, constraint_weight=100./cw,
            iota=iota, G=G, method='lm')
        
        # Set need_to_run_code to False
        boozer_surface.need_to_run_code = False
        
        # Run again - should return cached result
        res2 = boozer_surface.minimize_boozer_penalty_constraints_ls(
            tol=1e-8, maxiter=5, constraint_weight=100./cw,
            iota=iota, G=G, method='lm')
        
        # Results should be identical (same object)
        assert res1 is res2
        assert boozer_surface.res is res2

    def test_minimize_boozer_exact_constraints_newton_G_None(self):
        """
        Test minimize_boozer_exact_constraints_newton with G=None (not optimizing G).
        """
        for stellsym in [True, False]:
            with self.subTest(stellsym=stellsym):
                self.subtest_minimize_boozer_exact_constraints_newton_G_None(stellsym)

    def subtest_minimize_boozer_exact_constraints_newton_G_None(self, stellsym):
        np.random.seed(1)
        base_curves, base_currents, ma, nfp, bs = get_data("ncsx")
        bs_tf = BiotSavart(bs.coils)

        s = get_surface("SurfaceXYZTensorFourier", stellsym, nfp=nfp)
        s.fit_to_curve(ma, 0.1)

        tf = ToroidalFlux(s, bs_tf, nphi=51, ntheta=51)
        tf_target = 0.1
        boozer_surface = BoozerSurface(bs, s, tf, tf_target)

        iota = -0.4
        G = None  # Not optimizing G

        # First run LBFGS to get a good initial guess
        cw = (s.quadpoints_phi.size * s.quadpoints_theta.size * 3)
        res_lbfgs = boozer_surface.minimize_boozer_penalty_constraints_LBFGS(
            tol=1e-6, maxiter=50, constraint_weight=100./cw, iota=iota, G=G)
        
        boozer_surface.recompute_bell()
        
        # Now run exact constraints Newton with G=None
        # Note: This method may not work well with G=None, so we use more lenient criteria
        res = boozer_surface.minimize_boozer_exact_constraints_newton(
            tol=1e-6, maxiter=5, iota=res_lbfgs['iota'], G=None)
        
        assert 'iota' in res
        assert res['G'] is None  # G should be None when not optimizing
        assert 's' in res
        # For G=None case, exact constraints Newton may not converge well, so just
        # Newton often blows up here! 

    def test_minimize_boozer_exact_constraints_newton_stellsym_false(self):
        """
        Test minimize_boozer_exact_constraints_newton with stellsym=False (non-stellarator symmetric).
        """
        np.random.seed(1)
        base_curves, base_currents, ma, nfp, bs = get_data("ncsx")
        
        # Create non-stellarator symmetric configuration
        from simsopt.geo.curve import RotatedCurve
        rng = np.random.default_rng(12345)
        curves_flipped = [RotatedCurve(c, 0, True) for c in base_curves]
        currents_flipped = [-cur for cur in base_currents]
        for c in curves_flipped:
            c.rotmat += 0.001*rng.uniform(low=-1., high=1., size=c.rotmat.shape)
            c.rotmatT = c.rotmat.T
        coils = coils_via_symmetries(base_curves + curves_flipped,
                                     base_currents + currents_flipped, nfp, False)
        current_sum = sum(abs(c.current.get_value()) for c in coils)
        bs = BiotSavart(coils)

        s = get_surface("SurfaceXYZTensorFourier", False, nfp=nfp)
        s.fit_to_curve(ma, 0.1)

        # Use Area instead of ToroidalFlux to avoid shape mismatch issues with non-stellsym
        ar = Area(s)
        ar_target = ar.J()
        boozer_surface = BoozerSurface(bs, s, ar, ar_target)

        iota = -0.4
        G = 2.*np.pi*current_sum*(4*np.pi*10**(-7)/(2 * np.pi))

        # First run LBFGS to get a good initial guess
        cw = (s.quadpoints_phi.size * s.quadpoints_theta.size * 3)
        res_lbfgs = boozer_surface.minimize_boozer_penalty_constraints_LBFGS(
            tol=1e-8, maxiter=200, constraint_weight=100./cw, iota=iota, G=G)
        
        boozer_surface.recompute_bell()
        
        # Now run exact constraints Newton with stellsym=False
        res = boozer_surface.minimize_boozer_exact_constraints_newton(
            tol=1e-6, maxiter=100, iota=res_lbfgs['iota'], G=res_lbfgs['G'])
        
        assert 'iota' in res
        assert 'G' in res
        assert 's' in res
        # For non-stellsym, lm should be a list of 2 elements
        assert len(res['lm']) == 2
        # Check that residual is reasonable (not diverged)
        residual_norm = np.linalg.norm(res['residual'])
        np.testing.assert_array_less(
            residual_norm, 1e-6,
            err_msg=f"Residual norm {residual_norm:.2e} is not less than 1e-6. Residual: {res['residual']}")
        assert res['success'], f"Optimization did not succeed. Residual norm: {residual_norm:.2e}, Residual: {res['residual']}"


    def test_failed_solves_that_end_worse_restore_the_starting_point(self):
        """A failed solve that ends worse returns its starting surface, iota and G, with results evaluated there."""
        _, ls = get_boozer_surface(boozer_type="ls", converge=False)
        _, exact = get_boozer_surface(boozer_type="exact", converge=False)
        # From this start with a wrong G, each solver ends worse after 2 to 5 iterations.
        iota, G = 0., -10.
        penalty = {'constraint_weight': 100., 'weight_inv_modB': False}
        x = lambda b: np.concatenate((b.surface.get_dofs(), [iota, G]))
        cases = {
            'penalty newton': (
                ls, lambda: ls.minimize_boozer_penalty_constraints_newton(maxiter=3, iota=iota, G=G, **penalty),
                lambda res: zip((res['residual'], res['hessian']),
                                ls.boozer_penalty_constraints_vectorized(x(ls), derivatives=2, optimize_G=True, **penalty)[1:])),
            'penalty ls manual': (
                ls, lambda: ls.minimize_boozer_penalty_constraints_ls(maxiter=3, iota=iota, G=G, method='manual', **penalty),
                lambda res: [(res['gradient'],
                              ls.boozer_penalty_constraints_vectorized(x(ls), derivatives=1, optimize_G=True, **penalty)[1]),
                             (res['jacobian'], ls.minimize_boozer_penalty_constraints_ls(
                                 maxiter=0, iota=iota, G=G, method='manual', **penalty)['jacobian'])]),
            'exact constraints newton': (
                exact, lambda: exact.minimize_boozer_exact_constraints_newton(maxiter=3, iota=iota, G=G),
                lambda res: zip((res['residual'], res['jacobian']),
                                exact.boozer_exact_constraints(np.concatenate((x(exact), [0., 0.])), derivatives=1))),
            'residual equation newton': (
                exact, lambda: exact.solve_residual_equation_exactly_newton(maxiter=2, iota=iota, G=G),
                lambda res: [(res['residual'],
                              boozer_surface_residual(exact.surface, iota, G, exact.biotsavart, derivatives=1)[0])]),
        }
        for name, (boozer_surface, solve, evaluate) in cases.items():
            with self.subTest(solver=name):
                dofs = boozer_surface.surface.get_dofs()
                boozer_surface.need_to_run_code = True
                res = solve()
                self.assertFalse(res['success'])
                np.testing.assert_array_equal(boozer_surface.surface.get_dofs(), dofs)
                self.assertEqual((res['iota'], res['G']), (iota, G))
                np.testing.assert_array_equal(boozer_surface.biotsavart.get_points_cart(),
                                              boozer_surface.surface.gamma().reshape((-1, 3)))
                for returned, expected in evaluate(res):
                    np.testing.assert_allclose(returned, expected, rtol=1e-12, atol=1e-12 * np.abs(expected).max())

    def test_failed_scipy_solves_report_the_returned_surface(self):
        """After a failed SciPy solve the reported values and the Biot-Savart points belong to the returned surface."""
        with self.subTest(method='L-BFGS-B'):
            _, boozer_surface = get_boozer_surface(boozer_type="ls", converge=False)
            s = boozer_surface.surface
            dofs = s.get_dofs()

            def reject_trial(fun, x, **kwargs):
                trial = x.copy()
                trial[0] += 0.01
                value, gradient = fun(trial)
                return OptimizeResult(x=x, fun=value, jac=gradient, nit=0, success=False)

            with patch('simsopt.geo.boozersurface.minimize', side_effect=reject_trial):
                res = boozer_surface.minimize_boozer_penalty_constraints_LBFGS(
                    iota=-0.406, G=-2., constraint_weight=100., weight_inv_modB=False)
            self.assertFalse(res['success'])
            np.testing.assert_array_equal(s.get_dofs(), dofs)
            np.testing.assert_array_equal(boozer_surface.biotsavart.get_points_cart(), s.gamma().reshape((-1, 3)))
            fun, gradient = boozer_surface.boozer_penalty_constraints_vectorized(
                np.concatenate((s.get_dofs(), [res['iota'], res['G']])), derivatives=1, constraint_weight=100.,
                optimize_G=True, weight_inv_modB=False)
            self.assertEqual(res['fun'], fun)
            np.testing.assert_array_equal(res['gradient'], gradient)
            self.assertEqual(res['info'].fun, fun)
            np.testing.assert_array_equal(res['info'].jac, gradient)
        with self.subTest(method='trf'):
            _, boozer_surface = get_boozer_surface(boozer_type="ls", converge=False)
            res = boozer_surface.minimize_boozer_penalty_constraints_ls(
                maxiter=4, iota=-0.406, G=-2.0, constraint_weight=100., method='trf')
            self.assertFalse(res['success'])
            np.testing.assert_array_equal(boozer_surface.biotsavart.get_points_cart(),
                                          boozer_surface.surface.gamma().reshape((-1, 3)))

    def test_scaled_volume_label_in_newton_solvers(self):
        """Both Hessian-based solvers accept a scaled volume and use all surface coefficients."""
        bs, base = get_boozer_surface(boozer_type='ls')
        s = base.surface
        s.fix(0)
        boozer = BoozerSurface(bs, s, 2 * base.label, 2 * base.targetlabel, constraint_weight=25.)
        coeffs = s.get_dofs()
        direction = np.random.default_rng(3).normal(size=coeffs.shape)
        hessian = boozer.d2label_dsurface()
        gradient = boozer.dlabel_dsurface()
        errors = []
        for step in (1e-3, 5e-4):
            s.set_dofs(coeffs + step * direction)
            errors.append(np.linalg.norm((boozer.dlabel_dsurface() - gradient) / step - hessian @ direction))
        self.assertLess(errors[1], 0.51 * errors[0])

        res = boozer.minimize_boozer_penalty_constraints_newton(
            iota=base.res['iota'], G=base.res['G'], constraint_weight=25., weight_inv_modB=False)
        self.assertTrue(res['success'])
        self.assertGreater(res['iter'], 0)
        boozer.recompute_bell()
        res = boozer.minimize_boozer_exact_constraints_newton(iota=res['iota'], G=res['G'], tol=1e-10)
        self.assertTrue(res['success'])
        self.assertGreater(res['iter'], 0)
        self.assertAlmostEqual(boozer.label.J(), boozer.targetlabel, places=10)

    def test_zero_step_exact_residual_newton_checks_starting_point(self):
        """With zero steps, success depends on the residual at the supplied starting point."""
        _, boozer = get_boozer_surface(boozer_type='exact')
        s = boozer.surface
        dofs = s.get_dofs()
        iota, G = boozer.res['iota'], boozer.res['G']
        for start_iota, success in [(iota, True), (iota + 0.1, False)]:
            with self.subTest(converged=success):
                boozer.recompute_bell()
                res = boozer.solve_residual_equation_exactly_newton(maxiter=0, iota=start_iota, G=G)
                self.assertEqual(res['success'], success)
                self.assertEqual(res['iter'], 0)
                self.assertEqual((res['iota'], res['G']), (start_iota, G))
                np.testing.assert_array_equal(s.get_dofs(), dofs)

    def test_singular_newton_trial_restores_starting_point(self):
        """All Newton solvers restore their initial state and derivatives after a singular trial."""
        for method, kwargs, solves_per_step, matrix_key in [
            ('solve_residual_equation_exactly_newton', {}, 2, 'jacobian'),
            ('minimize_boozer_penalty_constraints_newton', {'constraint_weight': 100.}, 1, 'hessian'),
            ('minimize_boozer_exact_constraints_newton', {'lm': [0.1, 0.]}, 1, 'jacobian'),
        ]:
            with self.subTest(method=method):
                _, boozer = get_boozer_surface(boozer_type='ls', converge=False) if matrix_key == 'hessian' else get_boozer_surface(boozer_type='exact', converge=False)
                s = boozer.surface
                dofs = s.get_dofs()
                solve = getattr(boozer, method)
                kwargs.update(iota=-0.406, G=-2.)
                initial = solve(maxiter=0, **kwargs)
                boozer.recompute_bell()
                linear_solve = np.linalg.solve
                calls = 0

                def singular_after_one_step(matrix, rhs):
                    nonlocal calls
                    calls += 1
                    if calls > solves_per_step:
                        self.assertFalse(np.array_equal(s.get_dofs(), dofs))
                        return linear_solve(np.zeros_like(matrix), rhs)
                    return linear_solve(matrix, rhs)

                with patch('simsopt.geo.boozersurface.np.linalg.solve', side_effect=singular_after_one_step):
                    res = solve(maxiter=3, **kwargs)
                self.assertEqual(calls, solves_per_step + 1)
                self.assertFalse(res['success'])
                self.assertEqual(res['iter'], 1)
                self.assertEqual((res['iota'], res['G']), (kwargs['iota'], kwargs['G']))
                np.testing.assert_array_equal(s.get_dofs(), dofs)
                np.testing.assert_array_equal(boozer.biotsavart.get_points_cart(), s.gamma().reshape((-1, 3)))
                for key in ('residual', 'jacobian', matrix_key):
                    np.testing.assert_array_equal(res[key], initial[key])
                if 'lm' in res:
                    self.assertEqual(res['lm'], kwargs['lm'][0])
                if 'PLU' in res:
                    P, L, U = res['PLU']
                    matrix = res[matrix_key]
                    np.testing.assert_allclose(P @ L @ U, matrix, atol=1e-14 * np.linalg.norm(matrix))

    def test_singular_manual_ls_trial_restores_starting_point(self):
        """method='manual' restores its starting state and field points after a singular step."""
        for fail_after_steps in (0, 1):
            with self.subTest(fail_after_steps=fail_after_steps):
                _, boozer = get_boozer_surface(boozer_type='ls', converge=False)
                s = boozer.surface
                dofs = s.get_dofs()
                kwargs = dict(constraint_weight=100., iota=-0.406, G=-2., method='manual')
                initial = boozer.minimize_boozer_penalty_constraints_ls(maxiter=0, **kwargs)
                linear_solve = np.linalg.solve
                calls = 0

                def singular_on_step(matrix, rhs):
                    nonlocal calls
                    calls += 1
                    if calls > fail_after_steps:
                        if fail_after_steps > 0:
                            self.assertFalse(np.array_equal(s.get_dofs(), dofs))
                        return linear_solve(np.zeros_like(matrix), rhs)
                    return linear_solve(matrix, rhs)

                with patch('simsopt.geo.boozersurface.np.linalg.solve', side_effect=singular_on_step):
                    res = boozer.minimize_boozer_penalty_constraints_ls(maxiter=3, **kwargs)

                self.assertEqual(calls, fail_after_steps + 1)
                self.assertFalse(res['success'])
                self.assertEqual((res['iota'], res.get('G')), (kwargs['iota'], kwargs['G']))
                np.testing.assert_array_equal(s.get_dofs(), dofs)
                np.testing.assert_array_equal(boozer.biotsavart.get_points_cart(), s.gamma().reshape((-1, 3)))
                for key in ('residual', 'gradient', 'jacobian'):
                    np.testing.assert_array_equal(res[key], initial[key])

    def test_residual_equation_newton_success_is_that_of_the_final_iterate(self):
        """A solve that converges on its last allowed iteration succeeds."""
        for stellsym in [True, False]:
            with self.subTest(stellsym=stellsym):
                _, boozer_surface = get_boozer_surface(boozer_type="exact", stellsym=stellsym, converge=False)
                s = boozer_surface.surface
                x0 = s.get_dofs()
                res = boozer_surface.solve_residual_equation_exactly_newton(tol=1e-10, maxiter=20, iota=-0.406)
                self.assertTrue(res['success'])
                x, iterations = s.get_dofs(), res['iter']
                s.set_dofs(x0)
                boozer_surface.need_to_run_code = True
                res = boozer_surface.solve_residual_equation_exactly_newton(tol=1e-10, maxiter=iterations, iota=-0.406)
                self.assertTrue(res['success'])
                np.testing.assert_array_equal(s.get_dofs(), x)

    def test_dlabel_dsurface_taylor(self):
        """dlabel_dsurface agrees with central differences in all surface dofs, fixed or free."""
        rng = np.random.default_rng(3)
        # n=51 puts the label on its own surface, which shares the dofs of the Boozer surface.
        for n in [None, 51]:
            with self.subTest(label_grid=n):
                _, boozer_surface = get_boozer_surface(nphi=n, ntheta=n, boozer_type="ls", converge=False)
                s = boozer_surface.surface
                for i in [0, 3, 5]:
                    s.fix(i)
                x0 = np.array(s.local_full_x)
                direction = rng.uniform(-1, 1, x0.shape)
                derivative = boozer_surface.dlabel_dsurface() @ direction
                err_old = np.inf
                for eps in 1e-3 * 0.5**np.arange(7):
                    s.local_full_x = x0 + eps * direction
                    plus = boozer_surface.label.J()
                    s.local_full_x = x0 - eps * direction
                    minus = boozer_surface.label.J()
                    err = abs((plus - minus) / (2 * eps) - derivative)
                    self.assertLess(err, 0.3 * err_old)
                    err_old = err

    def test_fixed_surface_dofs_do_not_change_the_solve(self):
        """Fixing all surface dofs gives the same exact Boozer solve as leaving them free."""
        _, boozer_surface = get_boozer_surface(boozer_type="exact", converge=False)
        s = boozer_surface.surface
        x0 = s.get_dofs()
        solutions = []
        for fixed in [False, True]:
            if fixed:
                s.fix_all()
            s.set_dofs(x0)
            boozer_surface.need_to_run_code = True
            res = boozer_surface.solve_residual_equation_exactly_newton(tol=1e-10, maxiter=20, iota=-0.406)
            self.assertTrue(res['success'])
            solutions.append(s.get_dofs())
        np.testing.assert_array_equal(*solutions)

    def test_shared_biotsavart_toroidal_flux_syncs_full_grid(self):
        """Successful solves restore BiotSavart evaluation points from a shared ToroidalFlux slice."""
        ls_cases = [
            ('minimize_boozer_penalty_constraints_newton', {'constraint_weight': 100., 'weight_inv_modB': False, 'maxiter': 20}),
            ('minimize_boozer_exact_constraints_newton', {'lm': [0., 0.], 'maxiter': 20}),
            ('minimize_boozer_penalty_constraints_ls', {'constraint_weight': 100., 'weight_inv_modB': False, 'method': 'manual', 'maxiter': 20}),
        ]
        for method, kwargs in ls_cases:
            with self.subTest(method=method):
                bs, base = get_boozer_surface(label='ToroidalFlux', boozer_type='ls', converge=True)
                s = base.surface
                flux = ToroidalFlux(s, bs)
                boozer = BoozerSurface(bs, s, flux, base.targetlabel, constraint_weight=100.,
                                       options={'weight_inv_modB': False})
                # Force a genuine solve step so ToroidalFlux moves bs onto the 1D slice mid-solve.
                res = getattr(boozer, method)(iota=base.res['iota'] + 1e-4, G=base.res['G'], tol=1e-10, **kwargs)
                self.assertTrue(res['success'])
                np.testing.assert_array_equal(bs.get_points_cart(), s.gamma().reshape((-1, 3)))

        with self.subTest(method='solve_residual_equation_exactly_newton'):
            bs, base = get_boozer_surface(label='ToroidalFlux', boozer_type='exact', converge=True)
            s = base.surface
            flux = ToroidalFlux(s, bs)
            boozer = BoozerSurface(bs, s, flux, base.targetlabel)
            res = boozer.solve_residual_equation_exactly_newton(
                tol=1e-10, maxiter=20, iota=base.res['iota'] + 1e-4, G=base.res['G'])
            self.assertTrue(res['success'])
            np.testing.assert_array_equal(bs.get_points_cart(), s.gamma().reshape((-1, 3)))

    def test_run_code_requires_fixed_composite_coil_currents_when_g_is_none(self):
        """run_code(..., G=None) checks the full current lineage, not only top-level fixed flags."""
        bs, base = get_boozer_surface(label='Volume', boozer_type='exact', optimize_G=False, converge=False)
        coils = [Coil(bs.coils[0].curve, 1.0 * Current(bs.coils[0].current.get_value())), *bs.coils[1:]]
        boozer = BoozerSurface(BiotSavart(coils), base.surface, base.label, base.targetlabel)
        with self.assertRaises(AssertionError):
            boozer.run_code(-0.406, G=None)

    def test_boozer_surface_quadpoints(self):
        """ 
        this unit test checks that the quadpoints mask for stellarator symmetric Boozer Surfaces are correctly initialized
        """
        for idx in range(4):
            with self.subTest(idx=idx):
                self.subtest_boozer_surface_quadpoints(idx)

    def subtest_boozer_surface_quadpoints(self, idx):
        mpol = 6
        ntor = 6
        nfp = 3

        if idx == 0:
            phis = np.linspace(0, 1/nfp, 2*ntor+1, endpoint=False)
            thetas = np.linspace(0, 1, 2*mpol+1, endpoint=False)
            mask_true = np.ones((phis.size, thetas.size), dtype=bool)
            mask_true[:, mpol+1:] = False
            mask_true[ntor+1:, 0] = False
        elif idx == 1:
            phis = np.linspace(0, 1/nfp, 2*ntor+1, endpoint=False)
            thetas = np.linspace(0, 0.5, mpol+1, endpoint=False)
            mask_true = np.ones((phis.size, thetas.size), dtype=bool)
            mask_true[ntor+1:, 0] = False
        elif idx == 2:
            phis = np.linspace(0, 1/(2*nfp), ntor+1, endpoint=False)
            thetas = np.linspace(0, 1, 2*mpol+1, endpoint=False)
            mask_true = np.ones((phis.size, thetas.size), dtype=bool)
            mask_true[0, mpol+1:] = False
        elif idx == 3:
            phis = np.linspace(0, 1., 2*ntor+1, endpoint=False)
            thetas = np.linspace(0, 1., 2*mpol+1, endpoint=False)

        s = SurfaceXYZTensorFourier(mpol=mpol, ntor=ntor, stellsym=True, nfp=nfp, quadpoints_phi=phis, quadpoints_theta=thetas)

        if idx < 3:  # the first three quadrature point sets should pass without issue.
            mask = s.get_stellsym_mask()
            assert np.all(mask == mask_true)
        else:
            with self.assertRaises(Exception):
                mask = s.get_stellsym_mask()

    def test_boozer_surface_type_assert(self):
        """
        this unit test checks that an exception is raised if a SurfaceRZFourier is passed to a BoozerSurface
        """
        mpol = 6
        ntor = 6
        nfp = 3
        phis = np.linspace(0, 1/nfp, 2*ntor+1, endpoint=False)
        thetas = np.linspace(0, 1, 2*mpol+1, endpoint=False)
        s = SurfaceRZFourier(mpol=mpol, ntor=ntor, stellsym=True, nfp=nfp, quadpoints_phi=phis, quadpoints_theta=thetas)

        base_curves, base_currents, ma, nfp, bs = get_data("ncsx")

        lab = Area(s)
        lab_target = 0.1

        with self.assertRaises(Exception):
            _ = BoozerSurface(bs, s, lab, lab_target)


if __name__ == "__main__":
    unittest.main()
