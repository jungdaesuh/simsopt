from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from monty.tempfile import ScratchDir

import simsoptpp as sopp
from simsopt.solve.permanent_magnet_optimization import prox_l0, prox_l1
from simsopt.solve.permanent_magnet_optimization import setup_initial_condition
from simsopt.solve import relax_and_split, GPMO
from simsopt.util import *
from simsopt.geo import SurfaceRZFourier, PermanentMagnetGrid
from simsopt.field import BiotSavart


class Testing(unittest.TestCase):

    def test_prox(self):
        m = np.random.rand(3000)
        mmax = np.ones(1000)
        reg_l0 = 0.5
        nu = 0.5
        m_thresholded = prox_l0(m, mmax, reg_l0, nu)
        m_thresholded = m_thresholded[~np.isclose(m_thresholded, 0.0)]
        assert np.all(m_thresholded >= 0.5)
        nu = 1
        m_thresholded = prox_l1(m, mmax, reg_l0, nu)
        assert np.linalg.norm(m_thresholded) < np.linalg.norm(m)

    def test_MwPGP(self):
        """ 
            Test the MwPGP algorithm for solving the convex
            part of the permanent magnet problem. 
        """
        ndipoles = 100
        nquad = 512
        max_iter = 100
        m_maxima = np.random.rand(ndipoles) * 10
        m0 = np.zeros((ndipoles, 3))
        b = np.random.rand(nquad)
        A = np.random.rand(nquad, ndipoles, 3)
        ATA = np.tensordot(A, A, axes=([1, 1]))
        alpha = 2.0 / np.linalg.norm(ATA.reshape(nquad * 3, nquad * 3), ord=2)
        ATb = np.tensordot(A, b, axes=([0, 0]))
        with ScratchDir("."):
            MwPGP_hist, RS_hist, m_hist, dipoles = sopp.MwPGP_algorithm(
                A_obj=A, b_obj=b, ATb=ATb, m_proxy=m0, m0=m0, m_maxima=m_maxima,
                alpha=alpha, nu=1e100, epsilon=1e-4, max_iter=max_iter,  # verbose=True,
                reg_l0=0.0, reg_l1=0.0, reg_l2=0.0)
            m_hist = np.array(m_hist)
            assert dipoles.shape == (ndipoles, 3)
            assert m_hist.shape == (ndipoles, 3, 21)

    def test_relax_and_split_iteration_boundaries(self):
        A = np.diag([1., 2., 3.])
        b = np.ones(3)
        pm_opt = SimpleNamespace(
            A_obj=A, b_obj=b, ATb=A.T @ b, ATA_scale=9., ndipoles=1,
            m0=np.zeros(3), m_maxima=np.array([3.]), _print_initial_opt=lambda: None,
        )
        for max_iter in (1, 4):
            with self.subTest(max_iter=max_iter):
                errors, moments, proxies = relax_and_split(
                    pm_opt, max_iter=max_iter, verbose=True, reg_l0=0.1, nu=1.,
                )
                self.assertEqual(len(errors), 1)
                self.assertTrue(np.all(np.isfinite([*errors, *moments[0].ravel(), *proxies[0]])))

        for regularizer in ('reg_l0', 'reg_l1'):
            with self.subTest(regularizer=regularizer):
                quiet = relax_and_split(pm_opt, max_iter=4, verbose=False, nu=1., **{regularizer: 0.1})
                loud = relax_and_split(pm_opt, max_iter=4, verbose=True, nu=1., **{regularizer: 0.1})
                self.assertEqual(len(quiet[0]), 1)
                for quiet_values, loud_values in zip(quiet, loud):
                    self.assertTrue(np.all(np.isfinite(quiet_values)))
                    np.testing.assert_allclose(quiet_values, loud_values)

        with self.assertRaisesRegex(ValueError, 'max_iter'):
            relax_and_split(pm_opt, max_iter=0, reg_l0=0.1, nu=1.)

        _, quiet_history, _ = relax_and_split(pm_opt, max_iter=4, min_fb=0., epsilon=0., verbose=False)
        quiet_moments = pm_opt.m.copy()
        _, loud_history, _ = relax_and_split(pm_opt, max_iter=4, min_fb=0., epsilon=0., verbose=True)
        np.testing.assert_allclose(loud_history, quiet_history)
        np.testing.assert_allclose(pm_opt.m, quiet_moments)
        np.testing.assert_allclose(loud_history[:, :, 3].ravel(), pm_opt.m)

        # This loss threshold stops after one step, well before the epsilon check can stop.
        _, one_step, _ = relax_and_split(pm_opt, max_iter=1, epsilon=0.)
        for verbose in (False, True):
            with self.subTest(verbose=verbose):
                _, history, _ = relax_and_split(pm_opt, max_iter=4, min_fb=10., epsilon=0., verbose=verbose)
                np.testing.assert_allclose(history, one_step)
                np.testing.assert_allclose(pm_opt.m, one_step[:, :, 0].ravel())

        native_args = dict(A_obj=A, b_obj=b, ATb=pm_opt.ATb.reshape(1, 3),
                           m_proxy=np.zeros((1, 3)), m0=np.ones((1, 3)),
                           m_maxima=pm_opt.m_maxima, alpha=2./9.)
        with self.assertRaisesRegex(ValueError, 'max_iter'):
            sopp.MwPGP_algorithm(**native_args, max_iter=-1)
        objective, field_loss, moments, dipoles = sopp.MwPGP_algorithm(**native_args, max_iter=0)
        for history in (objective, field_loss, moments):
            np.testing.assert_array_equal(history, np.zeros_like(history))
        np.testing.assert_array_equal(dipoles, native_args['m0'])

        pm_opt.b_obj = pm_opt.ATb = np.zeros(3)
        errors, _, _ = relax_and_split(pm_opt, max_iter=1, reg_l1=0.1, nu=1.)
        np.testing.assert_array_equal(errors, [0.])

    def test_gpmo_history_boundaries(self):
        # Each +x dipole independently cancels the normal field at one point.
        ndipoles = 24
        A = np.zeros((ndipoles, 3 * ndipoles))
        A[:, ::3] = np.eye(ndipoles)
        b = np.ones(ndipoles)
        axis = np.tile([1., 0., 0.], (ndipoles, 1))
        grid = np.arange(ndipoles)[:, None] * axis
        pm_opt = SimpleNamespace(
            A_obj=A, b_obj=b, ndipoles=ndipoles, m_maxima=np.ones(ndipoles),
            pol_vectors=np.tile(np.eye(3), (ndipoles, 1, 1)), coordinate_flag='cartesian',
            plasma_boundary=SimpleNamespace(normal=lambda: axis[None, :, :]),
        )
        for algorithm in ('baseline', 'multi', 'ArbVec', 'backtracking', 'ArbVec_backtracking'):
            kwargs = {'verbose': True, 'nhistory': 10}
            if algorithm in ('multi', 'backtracking', 'ArbVec_backtracking'):
                kwargs.update(dipole_grid_xyz=grid, Nadjacent=1)
            if algorithm.endswith('backtracking'):
                kwargs.update(backtracking=20, max_nMagnets=ndipoles)

            native_kwargs = dict(A_obj=np.ascontiguousarray(A.T), b_obj=b,
                                 mmax=np.zeros(3 * ndipoles), normal_norms=b, **kwargs)
            if algorithm.startswith('ArbVec'):
                native_kwargs['pol_vectors'] = pm_opt.pol_vectors
            if algorithm == 'ArbVec_backtracking':
                native_kwargs['x_init'] = np.zeros((ndipoles, 3))
            native = getattr(sopp, f'GPMO_{algorithm}')

            for K, placement_steps in ((0, []), (4, range(1, 5)), (19, range(1, 20)),
                                       (22, [*range(1, 22, 2), 22])):
                with self.subTest(algorithm=algorithm, K=K):
                    errors, Bn, moments = GPMO(pm_opt, algorithm=algorithm, K=K, **kwargs)
                    initial = int(algorithm == 'ArbVec_backtracking')
                    expected_counts = np.array([*([0] if initial else []), *placement_steps])
                    records = expected_counts.size
                    np.testing.assert_allclose(errors, 0.5 * (ndipoles - expected_counts))
                    np.testing.assert_allclose(Bn, (ndipoles - expected_counts) / np.sqrt(ndipoles))
                    self.assertEqual(moments.shape, (ndipoles, 3, max(records, 11 + initial)))
                    self.assertTrue(np.all(np.isfinite(moments)))
                    self.assertEqual(np.count_nonzero(pm_opt.m), K)
                    if K:
                        np.testing.assert_array_equal(moments[:, :, records - 1].ravel(), pm_opt.m)

            bad_options = [('K', -1), ('nhistory', 0)]
            if algorithm.endswith('backtracking'):
                bad_options.append(('backtracking', 0))
            for option, invalid in bad_options:
                with self.subTest(algorithm=algorithm, invalid=option):
                    with self.assertRaisesRegex(ValueError, option):
                        GPMO(pm_opt, algorithm=algorithm, **(kwargs | {'K': 19, option: invalid}))
                    with self.assertRaisesRegex(ValueError, option):
                        native(**(native_kwargs | {'K': 19, option: invalid}))

            if algorithm.endswith('backtracking'):
                with self.subTest(algorithm=algorithm, stop='magnet limit'):
                    _, _, moments = GPMO(pm_opt, algorithm=algorithm, K=19, **(kwargs | {'max_nMagnets': 12}))
                    self.assertEqual(np.count_nonzero(pm_opt.m), 12)
                    self.assertEqual(moments.shape[-1], 13 + int(algorithm == 'ArbVec_backtracking'))
                    self.assertEqual(pm_opt.num_nonzeros[-1], 12)
                    np.testing.assert_array_equal(moments[:, :, -1].ravel(), pm_opt.m)

    def test_gpmo_backtracking_verbose_matches_quiet(self):
        # Dipole 2 locks +y permanently; dipoles 0 (+x) and 1 (-x) alternate and cancel every 2 steps.
        ndipoles = 3
        A = np.zeros((3, 3 * ndipoles))
        A[0, 0] = 1.0
        A[1, 3] = -0.2
        A[2, 7] = 10.0
        b = np.array([1.0, 0.2, 10.0])
        grid = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
        pm_opt = SimpleNamespace(
            A_obj=A, b_obj=b, ndipoles=ndipoles, m_maxima=np.ones(ndipoles),
            pol_vectors=np.tile(np.eye(3), (ndipoles, 1, 1)), coordinate_flag='cartesian',
            plasma_boundary=SimpleNamespace(normal=lambda: np.ones((1, 3, 3))),
        )
        for algorithm in ('backtracking', 'ArbVec_backtracking'):
            with self.subTest(algorithm=algorithm):
                base_kwargs = dict(
                    K=26, nhistory=13, backtracking=2, Nadjacent=2,
                    dipole_grid_xyz=grid, max_nMagnets=ndipoles,
                )
                _, _, loud_moments = GPMO(pm_opt, algorithm=algorithm, verbose=True, **base_kwargs)
                loud_m = pm_opt.m.copy()
                GPMO(pm_opt, algorithm=algorithm, verbose=False, **base_kwargs)
                quiet_m = pm_opt.m.copy()
                np.testing.assert_array_equal(loud_m, quiet_m)
                self.assertEqual(np.count_nonzero(quiet_m), 2)

                sample_counts = np.count_nonzero(np.sum(np.abs(loud_moments), axis=1), axis=0)
                np.testing.assert_array_equal(sample_counts[8:11], [1, 1, 1])

    def test_algorithms(self):
        """ 
            Test the relax and split algorithm for solving
            the permanent magnet problem. Test the GPMO
            algorithm variants in the limit that they should
            all produce the same solution.
        """
        nphi = 8  # nphi = ntheta >= 64 needed for accurate full-resolution runs
        ntheta = 8
        dr = 0.04  # cylindrical bricks with radial extent 4 cm
        coff = 0.1  # PM grid starts offset ~ 10 cm from the plasma surface
        poff = 0.05  # PM grid end offset ~ 15 cm from the plasma surface
        input_name = 'input.LandremanPaul2021_QA_lowres'

        # Read in the plasma equilibrium file
        TEST_DIR = (Path(__file__).parent / ".." / ".." / "tests" / "test_files").resolve()
        surface_filename = TEST_DIR / input_name
        s = SurfaceRZFourier.from_vmec_input(surface_filename, range="half period", nphi=nphi, ntheta=ntheta)
        s_inner = SurfaceRZFourier.from_vmec_input(surface_filename, range="half period", nphi=nphi, ntheta=ntheta)
        s_outer = SurfaceRZFourier.from_vmec_input(surface_filename, range="half period", nphi=nphi, ntheta=ntheta)

        # Make the inner and outer surfaces by extending the plasma surface
        s_inner.extend_via_projected_normal(poff)
        s_outer.extend_via_projected_normal(poff + coff)

        # optimize the currents in the TF coils
        with ScratchDir("."):
            base_curves, curves, coils = initialize_coils_for_pm_optimization('qa', TEST_DIR, s)
            bs = BiotSavart(coils)
            bs = coil_optimization(s, bs, base_curves, curves)
            bs.set_points(s.gamma().reshape((-1, 3)))
            Bnormal = np.sum(bs.B().reshape((nphi, ntheta, 3)) * s.unitnormal(), axis=2)

            kwargs_geo = {"dr": dr}
            pm_opt = PermanentMagnetGrid.geo_setup_between_toroidal_surfaces(
                s, Bnormal, s_inner, s_outer, **kwargs_geo
            )
            setup_initial_condition(pm_opt, np.zeros(pm_opt.ndipoles * 3))

            reg_l0 = 0.05  # Threshold off magnets with 5% or less strength
            nu = 1e10  # how strongly to make proxy variable w close to values in m

            # Rescale the hyperparameters and then add contributions to ATA and ATb
            reg_l0, _, _, nu = pm_opt.rescale_for_opt(reg_l0, 0.0, 0.0, nu)

            # Set some hyperparameters for the optimization
            kwargs = initialize_default_kwargs()
            kwargs['nu'] = nu  # Strength of the "relaxation" part of relax-and-split
            kwargs['max_iter'] = 40  # Number of iterations to take in a convex step
            kwargs['max_iter_RS'] = 20  # Number of total iterations of the relax-and-split algorithm
            kwargs['reg_l0'] = reg_l0
            relax_and_split(pm_opt, **kwargs)
            w = pm_opt.m_proxy[~np.isclose(pm_opt.m_proxy, 0.0)]
            assert np.all(np.abs(w) >= reg_l0 * pm_opt.m_maxima[0])

            # Try again with more aggressive thresholding
            reg_l0 = 0.5  # Threshold off magnets with 50% or less strength
            nu = 1e10  # how strongly to make proxy variable w close to values in m

            # Rescale the hyperparameters and then add contributions to ATA and ATb
            reg_l0, _, _, nu = pm_opt.rescale_for_opt(reg_l0, 0.0, 0.0, nu)

            # Set some hyperparameters for the optimization
            kwargs = initialize_default_kwargs()
            kwargs['nu'] = nu  # Strength of the "relaxation" part of relax-and-split
            kwargs['reg_l0'] = reg_l0
            relax_and_split(pm_opt, **kwargs)
            w = pm_opt.m_proxy[~np.isclose(pm_opt.m_proxy, 0.0)]
            assert np.all(np.abs(w) >= reg_l0 * pm_opt.m_maxima[0])
            kwargs['reg_l1'] = reg_l0
            with self.assertRaises(ValueError):
                relax_and_split(pm_opt, **kwargs)
            kwargs['reg_l0'] = 0.0
            kwargs['epsilon_RS'] = 1e5
            relax_and_split(pm_opt, **kwargs)
            # Test that all the GPMO variants return the same solutions
            # in various limits.
            kwargs = initialize_default_kwargs('GPMO')
            kwargs['nhistory'] = 10
            kwargs['K'] = 10
            errors1, Bn_errors1, m_history1 = GPMO(pm_opt, algorithm='baseline', **kwargs)
            m1 = pm_opt.m
            ndipoles = pm_opt.ndipoles
            pol_vector_x = np.zeros((ndipoles, 3))
            pol_vector_x[:, 0] = 1.0
            pol_vector_y = np.zeros((ndipoles, 3))
            pol_vector_y[:, 1] = 1.0
            pol_vector_z = np.zeros((ndipoles, 3))
            pol_vector_z[:, 2] = 1.0
            pol_vectors = np.transpose(np.array([pol_vector_x, pol_vector_y, pol_vector_z]), [1, 0, 2])
            pm_opt.pol_vectors = pol_vectors
            errors2, Bn_errors2, m_history2 = GPMO(pm_opt, algorithm='ArbVec', **kwargs)
            m2 = pm_opt.m
            assert np.allclose(m1, m2)
            assert np.allclose(errors1, errors2)
            assert np.allclose(Bn_errors1, Bn_errors2)
            assert np.allclose(m_history1, m_history2)
            kwargs['Nadjacent'] = 1
            kwargs['dipole_grid_xyz'] = pm_opt.dipole_grid_xyz
            errors3, Bn_errors3, m_history3 = GPMO(pm_opt, algorithm='multi', **kwargs)
            m3 = pm_opt.m
            assert np.allclose(m1, m3)
            assert np.allclose(errors1, errors3)
            assert np.allclose(Bn_errors1, Bn_errors3)
            assert np.allclose(m_history1, m_history3)
            kwargs['backtracking'] = 500
            kwargs['max_nMagnets'] = 1000
            errors4, Bn_errors4, m_history4 = GPMO(pm_opt, algorithm='backtracking', **kwargs)
            m4 = pm_opt.m
            assert np.allclose(m1, m4)
            assert np.allclose(errors1, errors4)
            assert np.allclose(Bn_errors1, Bn_errors4)
            assert np.allclose(m_history1, m_history4)

            # Note: ArbVec_backtracking history arrays contain one additional
            # entry at the beginning for the initialized solution

            errors5, Bn_errors5, m_history5 = GPMO(pm_opt, algorithm='ArbVec_backtracking', **kwargs)
            m5 = pm_opt.m
            assert np.allclose(m1, m5)
            assert np.allclose(errors1, errors5[1:])
            assert np.allclose(Bn_errors1, Bn_errors5[1:])
            assert np.allclose(m_history1, m_history5[:, :, 1:])
            with self.assertRaises(ValueError):
                pm_opt.coordinate_flag = 'cylindrical'
                errors5, Bn_errors5, m_history5 = GPMO(pm_opt, algorithm='ArbVec_backtracking', **kwargs)
            with self.assertRaises(NotImplementedError):
                errors5, Bn_errors5, m_history5 = GPMO(pm_opt, algorithm='random_name', **kwargs)

            kwargs['m_init'] = pm_opt.m.reshape([-1, 3])
            pm_opt.coordinate_flag = 'cartesian'
            errors6, Bn_errors6, m_history6 = GPMO(pm_opt, algorithm='ArbVec_backtracking', **kwargs)
            # Note: when K = n_history, m_history[:,:,-1] will be zeros
            assert np.allclose(m_history5[:, :, -2], m_history6[:, :, 0])
            with self.assertRaises(ValueError):
                kwargs['m_init'] = m_history6[:-1, :, -1]
                errors6, Bn_errors6, m_history6 = GPMO(pm_opt, algorithm='ArbVec_backtracking', **kwargs)


if __name__ == "__main__":
    unittest.main()
