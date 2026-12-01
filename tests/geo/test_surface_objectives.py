import unittest
import numpy as np
from simsopt.field.biotsavart import BiotSavart
from simsopt.field.coil import Coil, Current
from simsopt.geo.surfaceobjectives import ToroidalFlux, QfmResidual, parameter_derivatives, Volume, PrincipalCurvature, MajorRadius, Iotas, NonQuasiSymmetricRatio, BoozerResidual
from simsopt.configs.zoo import get_data
from simsopt.geo.boozersurface import BoozerSurface
from .surface_test_helpers import get_surface, get_exact_surface, get_boozer_surface


surfacetypes_list = ["SurfaceXYZFourier", "SurfaceRZFourier",
                     "SurfaceXYZTensorFourier"]
stellsym_list = [True, False]


def taylor_test1(f, df, x, epsilons=None, direction=None, atol=1e-9):
    np.random.seed(1)
    f(x)
    if direction is None:
        direction = np.random.rand(*(x.shape))-0.5
    dfx = df(x)@direction
    if epsilons is None:
        epsilons = np.power(2., -np.asarray(range(10, 20)))
    print("###################################################################")
    err_old = 1e9
    for eps in epsilons:
        fpluseps = f(x + eps * direction)
        fminuseps = f(x - eps * direction)
        dfest = (fpluseps-fminuseps)/(2*eps)
        err = np.linalg.norm(dfest - dfx)
        print("taylor test1: ", err, err/err_old)
        np.testing.assert_array_less(err, max(atol, 0.35 * err_old),
                                     err_msg=f"Taylor test failed: err={err:.2e}, threshold={max(atol, 0.35 * err_old):.2e}, "
                                             f"err_old={err_old:.2e}, ratio={err/err_old:.4f}")
        err_old = err
    print("###################################################################")


def taylor_test2(f, df, d2f, x, epsilons=None, direction1=None, direction2=None):
    np.random.seed(1)
    if direction1 is None:
        direction1 = np.random.rand(*(x.shape))-0.5
    if direction2 is None:
        direction2 = np.random.rand(*(x.shape))-0.5

    f(x)
    df0 = df(x) @ direction1
    d2fval = direction2.T @ d2f(x) @ direction1
    if epsilons is None:
        epsilons = np.power(2., -np.asarray(range(7, 20)))
    print("###################################################################")
    err_old = 1e9
    for eps in epsilons:
        fpluseps = df(x + eps * direction2) @ direction1
        d2fest = (fpluseps-df0)/eps
        err = np.abs(d2fest - d2fval)
        print('taylor test2: ', err, err/err_old)
        assert err < 0.6 * err_old
        err_old = err
    print("###################################################################")


class ToroidalFluxTests(unittest.TestCase):
    def test_toroidal_flux_is_constant(self):
        """
        this test ensures that the toroidal flux does not change, regardless
        of the cross section (varphi = constant) across which it is computed
        """
        s = get_exact_surface()
        base_curves, base_currents, ma, nfp, bs= get_data("ncsx")
        bs_tf = BiotSavart(bs.coils)

        gamma = s.gamma()
        num_phi = gamma.shape[0]

        tf_list = np.zeros((num_phi,))
        for idx in range(num_phi):
            tf = ToroidalFlux(s, bs_tf, idx=idx)
            tf_list[idx] = tf.J()
        mean_tf = np.mean(tf_list)

        max_err = np.max(np.abs(mean_tf - tf_list)) / mean_tf
        assert max_err < 1e-2

    def test_toroidal_flux_first_derivative(self):
        """
        Taylor test for partial derivatives of toroidal flux with respect to surface coefficients
        """

        for surfacetype in surfacetypes_list:
            for stellsym in stellsym_list:
                with self.subTest(surfacetype=surfacetype, stellsym=stellsym):
                    self.subtest_toroidal_flux1(surfacetype, stellsym)

    def test_toroidal_flux_second_derivative(self):
        """
        Taylor test for Hessian of toroidal flux with respect to surface coefficients
        """

        for surfacetype in surfacetypes_list:
            for stellsym in stellsym_list:
                with self.subTest(surfacetype=surfacetype, stellsym=stellsym):
                    self.subtest_toroidal_flux2(surfacetype, stellsym)

    def test_toroidal_flux_partial_derivatives_wrt_coils(self):
        """
        Taylor test for partial derivative of toroidal flux with respect to surface coefficients
        """

        for surfacetype in surfacetypes_list:
            for stellsym in stellsym_list:
                with self.subTest(surfacetype=surfacetype, stellsym=stellsym):
                    self.subtest_toroidal_flux3(surfacetype, stellsym)

    def subtest_toroidal_flux1(self, surfacetype, stellsym):
        base_curves, base_currents, ma, nfp, bs = get_data("ncsx")
        bs_tf = BiotSavart(bs.coils)
        s = get_surface(surfacetype, stellsym)

        tf = ToroidalFlux(s, bs_tf)
        coeffs = s.x

        def f(dofs):
            s.x = dofs
            return tf.J()

        def df(dofs):
            s.x = dofs
            return tf.dJ_by_dsurfacecoefficients()
        taylor_test1(f, df, coeffs)

    def subtest_toroidal_flux2(self, surfacetype, stellsym):
        base_curves, base_currents, ma, nfp, bs = get_data("ncsx")
        s = get_surface(surfacetype, stellsym)

        tf = ToroidalFlux(s, bs)
        coeffs = s.x

        def f(dofs):
            s.x = dofs
            return tf.J()

        def df(dofs):
            s.x = dofs
            return tf.dJ_by_dsurfacecoefficients()

        def d2f(dofs):
            s.x = dofs
            return tf.d2J_by_dsurfacecoefficientsdsurfacecoefficients()

        taylor_test2(f, df, d2f, coeffs)

    def subtest_toroidal_flux3(self, surfacetype, stellsym):
        base_curves, base_currents, ma, nfp, bs = get_data("ncsx")
        bs_tf = BiotSavart(bs.coils)
        s = get_surface(surfacetype, stellsym)

        tf = ToroidalFlux(s, bs_tf)
        coeffs = bs_tf.x

        def f(dofs):
            bs_tf.x = dofs
            return tf.J()

        def df(dofs):
            bs_tf.x = dofs
            return tf.dJ_by_dcoils()(bs_tf)
        taylor_test1(f, df, coeffs)


class PrincipalCurvatureTests(unittest.TestCase):
    def test_principal_curvature_first_derivative(self):
        """
        Taylor test for gradient of principal curvature metric.
        """
        for surfacetype in surfacetypes_list:
            for stellsym in stellsym_list:
                with self.subTest(surfacetype=surfacetype, stellsym=stellsym):
                    self.subtest_principal_curvature(surfacetype, stellsym)

    def subtest_principal_curvature(self, surfacetype, stellsym):
        s = get_surface(surfacetype, stellsym)

        pc = PrincipalCurvature(s, kappamax1=1, kappamax2=2.2, weight1=1, weight2=2.)
        coeffs = s.x

        def f(dofs):
            s.x = dofs
            return pc.J()

        def df(dofs):
            s.x = dofs
            return pc.dJ()

        taylor_test1(f, df, coeffs, epsilons=np.power(2., -np.asarray(range(13, 22))))


class ParameterDerivativesTest(unittest.TestCase):
    def test_parameter_derivatives_volume(self):
        """
        Test that parameter derivatives of volume (shape_gradient = 1) match
        parameter derivatives computed from Volume class.
        """
        for surfacetype in surfacetypes_list:
            for stellsym in stellsym_list:
                with self.subTest(surfacetype=surfacetype, stellsym=stellsym):
                    self.subtest_volume(surfacetype, stellsym)

    def subtest_volume(self, surfacetype, stellsym):
        from simsopt.geo import Surface
        s = get_surface(surfacetype, stellsym, mpol=7, ntor=6,
                        ntheta=32, nphi=31, full=True)
        dofs = s.get_dofs()
        vol = Volume(s, range=Surface.RANGE_FIELD_PERIOD)
        dvol_sg = parameter_derivatives(s, np.ones_like(s.gamma()[:, :, 0]))
        dvol = vol.dJ_by_dsurfacecoefficients()
        for i in range(len(dofs)):
            self.assertAlmostEqual(dvol_sg[i], dvol[i], places=10)


class QfmTests(unittest.TestCase):
    def test_qfm_surface_derivative(self):
        """
        Taylor test for derivative of qfm metric wrt surface parameters
        """
        for surfacetype in surfacetypes_list:
            for stellsym in stellsym_list:
                with self.subTest(surfacetype=surfacetype, stellsym=stellsym):
                    self.subtest_qfm1(surfacetype, stellsym)

    def subtest_qfm1(self, surfacetype, stellsym):
        base_curves, base_currents, ma, nfp, bs = get_data("ncsx")
        s = get_surface(surfacetype, stellsym)
        coeffs = s.x
        qfm = QfmResidual(s, bs)

        def f(dofs):
            s.x = dofs
            return qfm.J()

        def df(dofs):
            s.x = dofs
            return qfm.dJ_by_dsurfacecoefficients()
        taylor_test1(f, df, coeffs,
                     epsilons=np.power(2., -np.asarray(range(13, 22))))


class MajorRadiusTests(unittest.TestCase):
    def test_major_radius_derivative(self):
        """
        Taylor test for derivative of surface major radius wrt coil parameters
        """
        for boozer_type in ['exact', 'ls']:
            for label in ["Volume", "ToroidalFlux"]:
                for optimize_G in [True, False]:
                    for weight_inv_modB in [True, False]:
                        with self.subTest(label=label, boozer_type=boozer_type, optimize_G=optimize_G):
                            if boozer_type == 'ls' and label == 'ToroidalFlux':
                                continue
                            if boozer_type == 'exact' and optimize_G is False:
                                continue
                            if boozer_type == 'exact' and weight_inv_modB:
                                continue
                            self.subtest_major_radius_surface_derivative(label, boozer_type, optimize_G, weight_inv_modB)

    def subtest_major_radius_surface_derivative(self, label, boozer_type, optimize_G, weight_inv_modB):
        bs, boozer_surface = get_boozer_surface(label=label, nphi=51, ntheta=51, boozer_type=boozer_type, optimize_G=optimize_G, weight_inv_modB=weight_inv_modB)
        coeffs = bs.x
        mr = MajorRadius(boozer_surface)

        def f(dofs):
            bs.x = dofs
            return mr.J()

        def df(dofs):
            bs.x = dofs
            return mr.dJ()
        taylor_test1(f, df, coeffs,
                     epsilons=np.power(2., -np.asarray(range(13, 18))))


class IotasTests(unittest.TestCase):
    def test_iotas_derivative(self):
        """
        Taylor test for derivative of surface rotational transform wrt coil parameters
        """

        for boozer_type in ['exact', 'ls']:
            for label in ["Volume", "ToroidalFlux"]:
                for optimize_G in [True, False]:
                    for weight_inv_modB in [True, False]:
                        if boozer_type == 'ls' and label == 'ToroidalFlux':
                            continue
                        if boozer_type == 'exact' and optimize_G is False:
                            continue
                        if boozer_type == 'exact' and weight_inv_modB:
                            continue
                        with self.subTest(label=label, boozer_type=boozer_type, optimize_G=optimize_G, weight_inv_modB=weight_inv_modB):
                            self.subtest_iotas_derivative(label, boozer_type, optimize_G, weight_inv_modB)

    def subtest_iotas_derivative(self, label, boozer_type, optimize_G, weight_inv_modB):
        """
        Taylor test for derivative of surface rotational transform wrt coil parameters
        """
        np.random.seed(1)  # Fixed seed for reproducibility across platforms

        bs, boozer_surface = get_boozer_surface(label=label, boozer_type=boozer_type, optimize_G=optimize_G, weight_inv_modB=weight_inv_modB)
        coeffs = bs.x
        io = Iotas(boozer_surface)

        def f(dofs):
            bs.x = dofs
            return io.J()

        def df(dofs):
            bs.x = dofs
            return io.dJ()

        taylor_test1(f, df, coeffs,
                     epsilons=np.power(2., -np.asarray(range(13, 19))), atol=2e-8)


class NonQSRatioTests(unittest.TestCase):
    def test_nonQSratio_derivative(self):
        """
        Taylor test for derivative of surface non QS ratio wrt coil parameters
        """
        for boozer_type in ['exact', 'ls']:
            for label in ["Volume", "ToroidalFlux"]:
                for weight_inv_modB in [True, False]:
                    for optimize_G in [True, False]:
                        for fix_coil_dof in [True, False]:
                            if boozer_type == 'ls' and label == 'ToroidalFlux':
                                continue
                            if boozer_type == 'exact' and optimize_G is False:
                                continue
                            if boozer_type == 'exact' and weight_inv_modB:
                                continue
                            for axis in [False, True]:
                                with self.subTest(label=label, axis=axis, boozer_type=boozer_type, optimize_G=optimize_G, weight_inv_modB=weight_inv_modB, fix_coil_dof=fix_coil_dof):
                                    self.subtest_nonQSratio_derivative(label, axis, boozer_type, optimize_G, weight_inv_modB, fix_coil_dof)

    def subtest_nonQSratio_derivative(self, label, axis, boozer_type, optimize_G, weight_inv_modB, fix_coil_dof):
        bs, boozer_surface = get_boozer_surface(label=label, boozer_type=boozer_type, optimize_G=optimize_G, weight_inv_modB=weight_inv_modB)

        if fix_coil_dof:
            bs.coils[0].curve.fix('xc(0)')

        coeffs = bs.x
        io = NonQuasiSymmetricRatio(boozer_surface, bs, quasi_poloidal=axis)

        def f(dofs):
            bs.x = dofs
            return io.J()

        def df(dofs):
            bs.x = dofs
            return io.dJ()

        taylor_test1(f, df, coeffs,
                     epsilons=np.power(2., -np.asarray(range(13, 19))))


class BoozerResidualTests(unittest.TestCase):
    def test_distinct_evaluation_current(self):
        """A current unique to the evaluation field invalidates both cached objective and gradient."""
        bs, boozer = get_boozer_surface(boozer_type='ls')
        coil = bs.coils[0]
        current = Current(coil.current.get_value() / 1e6)
        eval_bs = BiotSavart([Coil(coil.curve, 1e6 * current), *bs.coils[1:]])
        residual = BoozerResidual(boozer, eval_bs)
        value, gradient = residual.J(), residual.dJ().copy()
        x0 = current.x
        current.x = x0 + 0.01
        self.assertFalse(boozer.need_to_run_code)
        self.assertNotEqual(residual.J(), value)
        self.assertFalse(np.array_equal(residual.dJ(), gradient))
        self.assertEqual(residual.dJ().size, bs.x.size + 1)

        def f(dofs):
            current.x = dofs
            return residual.J()

        def df(dofs):
            current.x = dofs
            return residual.dJ(partials=True)(current)

        self.assertGreater(abs(df(x0)[0]), 1e-8)
        taylor_test1(f, df, x0, direction=np.ones_like(x0))

    def test_toroidal_flux_penalty_coil_derivatives(self):
        """A nonzero flux mismatch contributes directly and through the BoozerLS adjoint."""
        for composed in (False, True):
            with self.subTest(composed=composed):
                bs, base = get_boozer_surface(label='ToroidalFlux', boozer_type='ls', converge=False)
                s = base.surface
                if composed:
                    # This current drives the label alone, so its effect on iota is entirely implicit.
                    coil = bs.coils[0]
                    current = Current(coil.current.get_value() / 1e6)
                    flux_field = BiotSavart([Coil(coil.curve, 1e6 * current), *bs.coils[1:]])
                    flux = ToroidalFlux(s, flux_field)
                    label = 0.7 * flux + 0.3 * base.label
                else:
                    # Share the same field object on the full Boozer grid and the flux slice.
                    label = ToroidalFlux(s, bs)
                boozer = BoozerSurface(bs, s, label, label.J(), constraint_weight=100.)
                weight = 1.
                G = 4 * np.pi * 1e-7 * sum(abs(c.current.get_value()) for c in bs.coils)
                boozer.minimize_boozer_penalty_constraints_LBFGS(
                    iota=-0.406, G=G, constraint_weight=weight, weight_inv_modB=False, limited_memory=False, tol=1e-10)
                boozer.recompute_bell()

                def solve():
                    guess = boozer.res
                    res = boozer.minimize_boozer_penalty_constraints_newton(
                        iota=guess['iota'], G=guess['G'], constraint_weight=weight, weight_inv_modB=False)
                    self.assertTrue(res['success'])

                solve()
                self.assertGreater(abs(label.J() - boozer.targetlabel), 1e-6)
                epsilons = np.power(2., -(np.arange(4, 10) if composed else np.arange(12, 18)))
                varied = current if composed else bs
                x0 = varied.x
                direction = np.ones_like(x0) if composed else np.random.default_rng(1).uniform(-0.5, 0.5, x0.shape)

                for objective in (BoozerResidual(boozer, bs), Iotas(boozer)):
                    def f(dofs):
                        varied.x = dofs
                        solve()
                        return objective.J()

                    def df(dofs):
                        varied.x = dofs
                        solve()
                        return objective.dJ(partials=True)(varied)

                    self.assertGreater(abs(df(x0) @ direction), 1e-8)
                    taylor_test1(f, df, x0, epsilons=epsilons, direction=direction, atol=2e-9)
                varied.x = x0
                solve()

    def test_boozerresidual_derivative(self):
        """
        Taylor test for derivative of surface non QS ratio wrt coil parameters
        """
        for label in ["Volume"]:
            for optimize_G in [True, False]:
                for weight_inv_modB in [True, False]:
                    with self.subTest(label=label, optimize_G=optimize_G, weight_inv_modB=weight_inv_modB):
                        self.subtest_boozerresidual_derivative(label, optimize_G, weight_inv_modB)

    def subtest_boozerresidual_derivative(self, label, optimize_G, weight_inv_modB):
        bs, boozer_surface = get_boozer_surface(label=label, boozer_type='ls', optimize_G=optimize_G, weight_inv_modB=weight_inv_modB)
        coeffs = bs.x
        br = BoozerResidual(boozer_surface, bs)

        def f(dofs):
            bs.x = dofs
            return br.J()

        def df(dofs):
            bs.x = dofs
            return br.dJ()

        taylor_test1(f, df, coeffs,
                     epsilons=np.power(2., -np.asarray(range(13, 19))))

    def test_boozerresidual_exact_surface(self):
        """Taylor test of BoozerResidual on BoozerExact surfaces, also with a composed label."""
        for stellsym, composed in [(True, False), (False, False), (True, True)]:
            with self.subTest(stellsym=stellsym, composed_label=composed):
                bs, boozer_surface = get_boozer_surface(boozer_type='exact', stellsym=stellsym, converge=False)
                if composed:
                    boozer_surface = BoozerSurface(bs, boozer_surface.surface, 2 * boozer_surface.label,
                                                   2 * boozer_surface.targetlabel)
                if not stellsym:
                    # Without stellarator symmetry the residual of this surface stalls near 1e-12.
                    boozer_surface.options['newton_tol'] = 1e-10
                res = boozer_surface.solve_residual_equation_exactly_newton(
                    tol=boozer_surface.options['newton_tol'], maxiter=40, iota=-0.406)
                self.assertTrue(res['success'])
                # On the field the surface was solved for, the residual stays near zero along the
                # whole Taylor test, so evaluate it on the same coils with scaled currents.
                br = BoozerResidual(boozer_surface, BiotSavart([Coil(c.curve, 1.1 * c.current) for c in bs.coils]))

                def f(dofs, bs=bs, br=br):
                    bs.x = dofs
                    return br.J()

                def df(dofs, bs=bs, br=br):
                    bs.x = dofs
                    return br.dJ()

                direction = np.random.default_rng(1).uniform(-0.5, 0.5, bs.x.shape)
                self.assertGreater(abs(df(bs.x) @ direction), 1e-2)
                taylor_test1(f, df, bs.x, epsilons=np.power(2., -np.asarray(range(13, 19))), direction=direction)

    def test_boozerresidual_free_label_only_coil_currents_with_internal_g(self):
        """Free label-only coil currents work with G=None and match BoozerResidual.dJ()."""
        bs, base = get_boozer_surface(label='ToroidalFlux', boozer_type='ls', optimize_G=False, converge=False)
        s = base.surface
        coil = bs.coils[0]
        bs.fix_all()
        current = Current(coil.current.get_value() / 1e6)
        flux_field = BiotSavart([Coil(coil.curve, 1e6 * current), *bs.coils[1:]])
        label = ToroidalFlux(s, flux_field)
        boozer = BoozerSurface(bs, s, label, label.J(), constraint_weight=100.,
                               options={'weight_inv_modB': False, 'newton_tol': 1e-11, 'bfgs_tol': 1e-10})
        res = boozer.run_code(-0.406, G=None)
        self.assertTrue(res['success'])

        br = BoozerResidual(boozer, bs)
        x0 = br.x.copy()
        self.assertEqual(x0.size, 1)

        def f(dofs):
            br.x = dofs
            return br.J()

        def df(dofs):
            br.x = dofs
            return br.dJ()

        self.assertGreater(abs(df(x0)[0]), 1e-8)
        taylor_test1(f, df, x0, epsilons=np.power(2., -np.arange(4, 10)), direction=np.ones_like(x0))


class LabelTests(unittest.TestCase):
    def test_label_surface_derivative1(self):
        for label in ["Volume", "ToroidalFlux", "Area", "AspectRatio"]:
            for stellsym in stellsym_list:
                for nphi, ntheta in [(13, 14), (None, None), (13, None), (None, 14)]:
                    with self.subTest(label=label, stellsym=stellsym, converge=stellsym):
                        # don't converge the BoozerSurface when stellsym=False because it takes a long time
                        # for a unit test
                        self.subtest_label_derivative1(label, stellsym=stellsym, converge=stellsym, nphi=nphi, ntheta=ntheta)

    def subtest_label_derivative1(self, label, stellsym, converge, nphi, ntheta):
        bs, boozer_surface = get_boozer_surface(label=label, nphi=nphi, ntheta=ntheta, converge=converge, stellsym=stellsym)
        surface = boozer_surface.surface
        label = boozer_surface.label
        coeffs = surface.x

        def f(dofs):
            surface.x = dofs
            return label.J()

        def df(dofs):
            surface.x = dofs
            return label.dJ(partials=True)(surface)

        taylor_test1(f, df, coeffs,
                     epsilons=np.power(2., -np.asarray(range(12, 18))))

    def test_label_surface_derivative2(self):
        for label in ["Volume", "ToroidalFlux", "Area", "AspectRatio"]:
            with self.subTest(label=label):
                self.subtest_label_derivative2(label)

    def subtest_label_derivative2(self, label):
        bs, boozer_surface = get_boozer_surface(label=label)
        surface = boozer_surface.surface
        label = boozer_surface.label
        coeffs = surface.x

        def f(dofs):
            surface.x = dofs
            return label.J()

        def df(dofs):
            surface.x = dofs
            return label.dJ_by_dsurfacecoefficients()

        def d2f(dofs):
            surface.x = dofs
            return label.d2J_by_dsurfacecoefficientsdsurfacecoefficients()

        taylor_test2(f, df, d2f, coeffs,
                     epsilons=np.power(2., -np.asarray(range(13, 19))))
