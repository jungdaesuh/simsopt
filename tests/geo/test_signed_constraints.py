"""
Tests for the smooth signed geometry constraints: values against brute-force sums over
the sampled points, gradients against central differences with step refinement, the
bounds between the smooth and the hard value, boundary configurations, and the input
checks of the public functions.
"""
import unittest

import numpy as np
from scipy.special import logsumexp

from simsopt._core.optimizable import Optimizable
from simsopt.geo.curveobjectives import CurveCurveDistance, CurveSurfaceDistance
from simsopt.geo.curvexyzfourier import CurveXYZFourier
from simsopt.geo.signed_constraints import (
    _concave_piece_lower_bound,
    _segment_pair_distances_and_params_core,
    smooth_max_curvature_signed_constraint,
    smooth_min_curve_curve_signed_constraint,
    smooth_min_curve_self_signed_constraint,
    smooth_min_curve_surface_signed_constraint,
    soft_min_pair_distance,
    surface_dgamma_by_dcoeff_derivative,
)
from simsopt.geo.surfacerzfourier import SurfaceRZFourier

STEPS = (1e-4, 5e-5, 2.5e-5, 1.25e-5)


def _loop(radius=1.0, z=0.0, n=64, bump=0.05, seed=0, order=3):
    """A circle of the given radius at height z with a smooth random perturbation."""
    curve = CurveXYZFourier(n, order)
    x = np.zeros(curve.x.shape)
    curve.x = x
    curve.set("xc(1)", radius)
    curve.set("ys(1)", radius)
    curve.set("zc(0)", z)
    rng = np.random.default_rng(seed)
    curve.x = curve.x + bump * radius * rng.standard_normal(curve.x.shape) / np.arange(1, curve.x.size + 1)
    return curve


def _torus(major_radius=1.0, minor_radius=0.3):
    surf = SurfaceRZFourier(nfp=1, stellsym=True, mpol=1, ntor=1)
    surf.set_rc(0, 0, major_radius)
    surf.set_rc(1, 0, minor_radius)
    surf.set_zs(1, 0, minor_radius)
    surf.set_rc(1, 1, 0.02)
    return surf


class _Joint(Optimizable):
    def __init__(self, parents):
        super().__init__(depends_on=list(parents))


class SignedConstraintTestCase(unittest.TestCase):
    def assert_gradient(self, value_and_grad, owner, seed=1):
        """The gradient matches central differences of the value, with O(h^2) refinement."""
        x0 = owner.x.copy()
        _, grad, _ = value_and_grad()
        self.assertTrue(np.all(np.isfinite(grad)))
        direction = np.random.default_rng(seed).standard_normal(x0.shape)
        exact = float(grad @ direction)
        errors = []
        for h in STEPS:
            owner.x = x0 + h * direction
            plus = value_and_grad()[0]
            owner.x = x0 - h * direction
            minus = value_and_grad()[0]
            errors.append(abs((plus - minus) / (2 * h) - exact))
        owner.x = x0
        errors = np.asarray(errors)
        scale = max(abs(exact), 1e-3)
        if errors[0] > 1e-9 * scale:
            np.testing.assert_array_less(2.8, errors[:-1] / errors[1:])
        self.assertLess(errors[-1], 1e-6 * scale)

    def assert_bounds(self, signed, hard, temperature, nterms, *, distance):
        slack = temperature * (np.log(nterms) + (1.0 if distance else 0.0))
        self.assertGreaterEqual(signed, hard - 1e-12)
        self.assertLessEqual(signed, hard + slack + 1e-12)


class CurvatureTests(SignedConstraintTestCase):
    def test_value_bounds_and_gradient(self):
        curve = _loop(bump=0.1)
        T = 0.05
        signed, grad, hard = smooth_max_curvature_signed_constraint(curve, 2.0, T, curve)
        kappa = curve.kappa()
        self.assertAlmostEqual(hard, float(np.max(kappa)) - 2.0, places=14)
        self.assertAlmostEqual(signed, T * logsumexp(kappa / T) - 2.0, places=12)
        self.assert_bounds(signed, hard, T, kappa.size, distance=False)
        self.assertEqual(grad.shape, curve.x.shape)
        self.assert_gradient(lambda: smooth_max_curvature_signed_constraint(curve, 2.0, T, curve), curve)

    def test_precomputed_kappa_and_fixed_curve(self):
        curve = _loop(bump=0.1)
        a = smooth_max_curvature_signed_constraint(curve, 1.0, 0.1, curve)
        b = smooth_max_curvature_signed_constraint(curve, 1.0, 0.1, curve, kappa=curve.kappa())
        self.assertEqual(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
        curve.fix_all()
        signed, grad, _ = smooth_max_curvature_signed_constraint(curve, 1.0, 0.1, curve)
        self.assertEqual(grad.size, 0)
        self.assertEqual(signed, a[0])


class CurveCurveTests(SignedConstraintTestCase):
    def test_value_bounds_and_gradient(self):
        curves = [_loop(z=0.0, seed=1), _loop(z=0.3, seed=2)]
        joint = _Joint(curves)
        T, dmin = 0.01, 0.2
        signed, _, hard = smooth_min_curve_curve_signed_constraint(curves, dmin, T, joint)
        a, b = curves[0].gamma(), curves[1].gamma()
        d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2).ravel()
        s = np.sqrt(d**2 + T**2) - T
        self.assertAlmostEqual(hard, dmin - d.min(), places=14)
        self.assertAlmostEqual(signed, dmin + T * logsumexp(-s / T), places=12)
        self.assert_bounds(signed, hard, T, d.size, distance=True)
        self.assert_gradient(lambda: smooth_min_curve_curve_signed_constraint(curves, dmin, T, joint), joint)

    def test_threshold_equal_to_the_distance_and_single_curve(self):
        curves = [_loop(z=0.0, seed=1), _loop(z=0.3, seed=2)]
        joint = _Joint(curves)
        _, _, hard = smooth_min_curve_curve_signed_constraint(curves, 0.2, 0.01, joint)
        touching = 0.2 - hard
        signed, grad, hard = smooth_min_curve_curve_signed_constraint(curves, touching, 0.01, joint)
        self.assertEqual(hard, 0.0)
        self.assertTrue(np.isfinite(signed) and np.all(np.isfinite(grad)))
        self.assert_gradient(lambda: smooth_min_curve_curve_signed_constraint(curves, touching, 0.01, joint), joint)
        signed, grad, hard = smooth_min_curve_curve_signed_constraint(curves[:1], 0.2, 0.01, curves[0])
        self.assertEqual((signed, hard), (-0.2, -0.2))
        np.testing.assert_array_equal(grad, np.zeros(curves[0].x.size))


class CurveSelfTests(SignedConstraintTestCase):
    def test_index_mask_value_and_gradient(self):
        curve = _loop(n=48, bump=0.2, seed=3)
        n, T, dmin = 48, 0.02, 0.1
        g = curve.gamma()
        i, j = np.triu_indices(n, k=1)
        for skip in (0, 5, n // 2 - 1):
            with self.subTest(neighbor_skip=skip):
                keep = np.minimum(j - i, n - (j - i)) > skip
                d = np.linalg.norm(g[i[keep]] - g[j[keep]], axis=1)
                s = np.sqrt(d**2 + T**2) - T
                signed, _, hard = smooth_min_curve_self_signed_constraint(curve, dmin, skip, T, curve)
                self.assertAlmostEqual(hard, dmin - d.min(), places=14)
                self.assertAlmostEqual(signed, dmin + T * logsumexp(-s / T), places=12)
                self.assert_bounds(signed, hard, T, d.size, distance=True)
                self.assert_gradient(
                    lambda: smooth_min_curve_self_signed_constraint(curve, dmin, skip, T, curve), curve)
        with self.assertRaisesRegex(ValueError, "neighbor_skip"):
            smooth_min_curve_self_signed_constraint(curve, dmin, n // 2, T, curve)

    def test_arc_shield_value_and_gradient(self):
        curve = _loop(n=64, bump=0.2, seed=4)
        T, dmin = 0.02, 0.1
        for arc in (0.3, 1.0):
            with self.subTest(arc_mask_m=arc):
                signed, grad, hard = smooth_min_curve_self_signed_constraint(curve, dmin, 0, T, curve, arc_mask_m=arc)
                self.assertTrue(np.isfinite(signed) and np.isfinite(hard) and np.all(np.isfinite(grad)))
                self.assert_gradient(
                    lambda: smooth_min_curve_self_signed_constraint(curve, dmin, 0, T, curve, arc_mask_m=arc), curve)

    def test_arc_shield_sees_a_crossing_between_samples(self):
        # a figure-eight in the xy plane crosses itself at the origin between two samples
        n = 63
        curve = CurveXYZFourier(n, 2)
        curve.set("xs(1)", 1.0)
        curve.set("ys(2)", 0.5)
        curve.set("zc(0)", 0.0)
        _, _, hard = smooth_min_curve_self_signed_constraint(curve, 0.1, 0, 0.01, curve, arc_mask_m=0.5)
        self.assertGreater(hard, 0.1 - 1e-9)

    def test_straight_segments_and_a_zero_turn_angle(self):
        # a stadium: two straight sides joined by half circles; the sides have zero turn angle
        n = 64
        t = np.arange(n) / n
        pts = []
        for tt in t:
            u = 4 * tt
            if u < 1:
                pts.append([-1 + 2 * u, -0.5, 0.0])
            elif u < 2:
                a = np.pi * (u - 1) - np.pi / 2
                pts.append([1 + 0.5 * np.cos(a), 0.5 * np.sin(a), 0.0])
            elif u < 3:
                pts.append([1 - 2 * (u - 2), 0.5, 0.0])
            else:
                a = np.pi * (u - 3) + np.pi / 2
                pts.append([-1 + 0.5 * np.cos(a), 0.5 * np.sin(a), 0.0])
        pts = np.array(pts)
        for arc in (0.2, 0.8):
            with self.subTest(arc_mask_m=arc):
                hard, soft, grads = soft_min_pair_distance([pts], [(0, 0)], 0.01, arc_mask_m=arc)
                self.assertTrue(np.isfinite(hard) and np.isfinite(soft) and np.all(np.isfinite(grads[0])))
                self.assert_point_gradient(pts, lambda p: soft_min_pair_distance([p], [(0, 0)], 0.01, arc_mask_m=arc))

    def assert_point_gradient(self, pts, fn, seed=2):
        _, _, grads = fn(pts)
        direction = np.random.default_rng(seed).standard_normal(pts.shape)
        exact = float(np.sum(grads[0] * direction))
        errors = []
        for h in (1e-5, 5e-6, 2.5e-6, 1.25e-6):
            errors.append(abs((fn(pts + h * direction)[1] - fn(pts - h * direction)[1]) / (2 * h) - exact))
        errors = np.asarray(errors)
        if errors[0] > 1e-9 * max(abs(exact), 1e-3):
            np.testing.assert_array_less(2.8, errors[:-1] / errors[1:])
        self.assertLess(errors[-1], 1e-6 * max(abs(exact), 1e-3))


class CurveSurfaceTests(SignedConstraintTestCase):
    def test_value_bounds_and_gradient_including_surface_dofs(self):
        surf = _torus()
        curves = [_loop(radius=1.0, z=0.0, seed=5, bump=0.02)]  # runs inside the torus near its axis
        joint = _Joint(curves + [surf])
        T, dmin = 0.01, 0.2
        signed, grad, hard = smooth_min_curve_surface_signed_constraint(curves, surf, dmin, T, joint)
        a, b = curves[0].gamma(), surf.gamma().reshape((-1, 3))
        d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2).ravel()
        self.assertAlmostEqual(hard, dmin - d.min(), places=14)
        self.assert_bounds(signed, hard, T, d.size, distance=True)
        self.assertEqual(grad.size, joint.x.size)
        self.assert_gradient(lambda: smooth_min_curve_surface_signed_constraint(curves, surf, dmin, T, joint), joint)

    def test_touching_at_the_threshold_and_no_curves(self):
        surf = _torus()
        curves = [_loop(radius=1.0, seed=5, bump=0.02)]
        _, _, hard = smooth_min_curve_surface_signed_constraint(curves, surf, 0.0 + 0.1, 0.01, curves[0])
        threshold = 0.1 - hard
        signed, grad, hard = smooth_min_curve_surface_signed_constraint(curves, surf, threshold, 0.01, curves[0])
        self.assertEqual(hard, 0.0)
        self.assertTrue(np.isfinite(signed) and np.all(np.isfinite(grad)))
        signed, grad, hard = smooth_min_curve_surface_signed_constraint([], surf, 0.1, 0.01, surf)
        self.assertEqual((signed, hard), (-0.1, -0.1))
        np.testing.assert_array_equal(grad, np.zeros(surf.x.size))

    def test_surface_point_gradient_pulls_back_to_the_dofs(self):
        surf = _torus()
        v = np.random.default_rng(6).standard_normal(surf.gamma().shape)
        x0 = surf.x.copy()
        direction = np.random.default_rng(7).standard_normal(x0.shape)
        exact = float(surface_dgamma_by_dcoeff_derivative(surf, v)(surf) @ direction)
        errors = []
        for h in STEPS:
            surf.x = x0 + h * direction
            plus = float(np.sum(v * surf.gamma()))
            surf.x = x0 - h * direction
            minus = float(np.sum(v * surf.gamma()))
            errors.append(abs((plus - minus) / (2 * h) - exact))
        surf.x = x0
        self.assertLess(max(errors), 1e-7 * abs(exact))


class PairDistanceTests(SignedConstraintTestCase):
    def test_soft_min_matches_brute_force_and_finite_differences(self):
        rng = np.random.default_rng(8)
        a, b, c = rng.standard_normal((20, 3)), rng.standard_normal((15, 3)) + 2.0, rng.standard_normal((10, 3))
        T = 0.05
        hard, soft, grads = soft_min_pair_distance([a, b, c], [(0, 1), (1, 2)], T)
        d = np.concatenate([np.linalg.norm(a[:, None] - b[None], axis=2).ravel(),
                            np.linalg.norm(b[:, None] - c[None], axis=2).ravel()])
        s = np.sqrt(d**2 + T**2) - T
        self.assertAlmostEqual(hard, d.min(), places=14)
        self.assertAlmostEqual(soft, -T * logsumexp(-s / T), places=12)
        self.assertEqual([g.shape for g in grads], [a.shape, b.shape, c.shape])
        direction = [rng.standard_normal(p.shape) for p in (a, b, c)]
        exact = sum(float(np.sum(g * dd)) for g, dd in zip(grads, direction))
        errors = []
        for h in (1e-4, 5e-5, 2.5e-5, 1.25e-5):
            plus = soft_min_pair_distance([p + h * dd for p, dd in zip((a, b, c), direction)], [(0, 1), (1, 2)], T)[1]
            minus = soft_min_pair_distance([p - h * dd for p, dd in zip((a, b, c), direction)], [(0, 1), (1, 2)], T)[1]
            errors.append(abs((plus - minus) / (2 * h) - exact))
        np.testing.assert_array_less(2.8, np.asarray(errors[:-1]) / np.asarray(errors[1:]))

    def test_coincident_points_zero_length_segments_and_collinear_clusters(self):
        line = np.zeros((40, 3))
        line[:, 0] = np.repeat(np.linspace(0.0, 1.0, 10), 4)  # clusters of four coincident points on a line
        for arc in (None, 0.05):
            with self.subTest(arc_mask_m=arc):
                ring = np.concatenate([line, line[::-1] + [0.0, 0.3, 0.0]])
                hard, soft, grads = soft_min_pair_distance([ring], [(0, 0)], 0.01, arc_mask_m=arc,
                                                           neighbor_skip=0 if arc else 5)
                self.assertTrue(np.isfinite(hard) and np.isfinite(soft) and np.all(np.isfinite(grads[0])))
        hard, soft, grads = soft_min_pair_distance([line, line], [(0, 1)], 0.01)
        self.assertEqual(hard, 0.0)
        self.assertTrue(np.isfinite(soft) and all(np.all(np.isfinite(g)) for g in grads))

    def test_subnormal_offsets_keep_exact_values(self):
        tiny = 5e-324
        T = 1e-12
        # two points a subnormal distance apart: the smooth distance underflows to zero and
        # the gradient is the difference vector over sqrt(d^2 + T^2)
        p = np.array([[1.0, 0.0, 0.0]])
        q = p + tiny
        hard, soft, grads = soft_min_pair_distance([p, q], [(0, 1)], T)
        d = float(np.hypot(np.hypot(*(p - q)[0, :2]), (p - q)[0, 2]))
        self.assertGreater(d, 0.0)
        self.assertEqual(hard, d)
        self.assertEqual(soft, 0.0)
        expected = (p - q) / np.hypot(d, T)
        np.testing.assert_array_equal(grads[0], expected)
        np.testing.assert_array_equal(grads[1], -expected)
        # a closed curve with one segment of subnormal length
        ring = np.array([[np.cos(a), np.sin(a), 0.0] for a in np.linspace(0, 2 * np.pi, 32, endpoint=False)])
        ring[1] = ring[0] + tiny
        i, j = np.triu_indices(32, k=1)
        delta = ring[i] - ring[j]
        # hypot keeps the subnormal distance that a sum of squares would flush to zero
        dist = np.hypot(np.hypot(delta[:, 0], delta[:, 1]), delta[:, 2])
        for skip in (0, 2):
            with self.subTest(neighbor_skip=skip):
                keep = np.minimum(j - i, 32 - (j - i)) > skip
                hard, soft, grads = soft_min_pair_distance([ring], [(0, 0)], T, neighbor_skip=skip)
                self.assertEqual(hard, dist[keep].min())
                s_keep = np.sqrt(dist[keep]**2 + T**2) - T
                self.assertAlmostEqual(soft, -T * logsumexp(-s_keep / T), delta=1e-24)
                self.assertTrue(np.all(np.isfinite(grads[0])))
        with self.subTest(arc_mask_m=0.1):
            hard, soft, grads = soft_min_pair_distance([ring], [(0, 0)], T, arc_mask_m=0.1)
            self.assertTrue(np.isfinite(hard) and np.isfinite(soft) and np.all(np.isfinite(grads[0])))
            self.assertGreater(hard, 0.0)


class ReportedDistanceTests(unittest.TestCase):
    def test_hard_values_match_the_reported_shortest_distances(self):
        # the hard values that certify feasibility and the shortest distances that runs report
        # are the same minimum over the quadrature points
        curves = [_loop(z=0.0, seed=1), _loop(z=0.3, seed=2)]
        surf = _torus()
        dmin = 0.2
        _, _, hard_cc = smooth_min_curve_curve_signed_constraint(curves, dmin, 0.01, _Joint(curves))
        _, _, hard_cs = smooth_min_curve_surface_signed_constraint(curves[:1], surf, dmin, 0.01, curves[0])
        reported_cc = CurveCurveDistance(curves, dmin).shortest_distance()
        reported_cs = CurveSurfaceDistance(curves[:1], surf, dmin).shortest_distance()
        np.testing.assert_allclose([dmin - hard_cc, dmin - hard_cs], [reported_cc, reported_cs], rtol=0, atol=1e-15)


class SubnormalBoundTests(unittest.TestCase):
    def test_box_gap_of_subnormal_size_gives_no_bound(self):
        # the gap (5, 7, 11) * tiny has length sqrt(195) * tiny, but its hypot rounds up to 14 * tiny
        tiny = 5e-324
        p = np.zeros((1, 3))
        q = np.array([[5.0, 7.0, 11.0]]) * tiny
        dist_lb = _segment_pair_distances_and_params_core(p, p, q, q, return_exact_candidates=True)[4]
        # a subnormal is an integer multiple of tiny, so this ratio is exact
        self.assertLessEqual(float(dist_lb[0]) / tiny, np.sqrt(195.0))

    def test_subnormal_piece_start_gives_no_bound_without_overflow(self):
        # (a1, a2, d1, d2, f1, f2, slope) of a piece of the exact edge minimum (gate_eta = 0)
        # that starts at a subnormal arc position, from a ring with two nearly coincident samples
        piece = (3.5e-323, 0.00013128506186154302, 2.5e-323, 8.752337457401191e-05,
                 0.19026511603127336, 0.19022135434398582, 0.666666666664)
        with np.errstate(over="raise", invalid="raise"):
            lb = _concave_piece_lower_bound(*(np.array([v]) for v in piece), 0.19514370875002396, 0.0)
        self.assertEqual(lb[0], -np.inf)

    def test_undefined_curvature_bound_gives_no_lower_bound(self):
        # a piece of a curve near the 1e100 coordinate bound, beyond the shield: an overflowing
        # term meets a zero shield value
        piece = (1.0, 1e100, 1e100, 2e100, 1e100, 2e100, 1.0)
        with np.errstate(over="ignore", invalid="ignore"):
            lb = _concave_piece_lower_bound(*(np.array([v]) for v in piece), 0.19514370875002396, 0.0)
        self.assertEqual(lb[0], -np.inf)


class InputCheckTests(unittest.TestCase):
    def test_public_functions_reject_invalid_scalars_by_name(self):
        curve = _loop()
        surf = _torus()
        bad = [0.0, -1.0, 1e-13, 2e6, np.nan, np.inf, True, 1 + 0j, "0.1", None]
        calls = {
            "threshold": lambda v: smooth_max_curvature_signed_constraint(curve, v, 0.1, curve),
            "temperature": lambda v: smooth_min_curve_curve_signed_constraint([curve, curve], 0.1, v, curve),
            "minimum_distance": lambda v: smooth_min_curve_surface_signed_constraint([curve], surf, v, 0.1, curve),
            "arc_mask_m": lambda v: smooth_min_curve_self_signed_constraint(curve, 0.1, 0, 0.1, curve, arc_mask_m=v),
        }
        for name, call in calls.items():
            for value in bad:
                if name == "arc_mask_m" and value is None:
                    continue
                with self.subTest(parameter=name, value=value):
                    x0 = curve.x.copy()
                    with self.assertRaisesRegex(ValueError, name):
                        call(value)
                    np.testing.assert_array_equal(curve.x, x0)
        for skip in (-1, 1.0, True):
            with self.subTest(neighbor_skip=skip):
                with self.assertRaisesRegex(ValueError, "neighbor_skip"):
                    smooth_min_curve_self_signed_constraint(curve, 0.1, skip, 0.1, curve)
        for points in (np.zeros((3, 3), dtype=complex), np.zeros((3, 3), dtype=bool), np.array([["a"] * 3] * 3)):
            with self.subTest(dtype=points.dtype):
                with self.assertRaisesRegex(ValueError, "point_sets"):
                    soft_min_pair_distance([points, np.ones((3, 3))], [(0, 1)], 0.1)
        for value in (1e-12, 1e6, 1, np.float32(0.5)):
            with self.subTest(accepted=value):
                self.assertTrue(np.isfinite(smooth_max_curvature_signed_constraint(curve, value, 0.1, curve)[0]))


if __name__ == "__main__":
    unittest.main()
