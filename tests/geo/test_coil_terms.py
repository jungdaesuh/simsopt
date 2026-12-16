"""Coil-shape, buildability and reference-surface terms."""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "coil_clearance"))

import coil_terms  # noqa: E402
import constraint_table  # noqa: E402
from simsopt.geo.curvecwsfourier import CurveCWSFourierCPP  # noqa: E402
from simsopt.geo.curvexyzfourier import CurveXYZFourier  # noqa: E402
from simsopt.geo.framedcurve import FramedCurveSurfaceTangent  # noqa: E402
from simsopt.geo.surfacerzfourier import SurfaceRZFourier  # noqa: E402


def _spec(**overrides):
    values = {
        "tf_current_hard_limit_a": 1000.0,
        "banana_current_hard_limit_a": 1000.0,
        "coil_length_target_m": 2.0,
        "coil_length_hard_limit_m": 3.0,
        "coil_length_min_fraction": 0.5,
        "coil_coil_min_dist_m": 0.5,
        "coil_plasma_min_dist_m": 0.1,
        "channel_width_binormal_m": 0.4,
        "channel_depth_normal_m": 0.2,
        "channel_inner_radius_margin_m": 0.25,
        "single_filament_min_bend_radius_m": 0.5,
        "finite_build_numfilaments_n": 2,
        "finite_build_numfilaments_b": 3,
        "finite_build_gapsize_n_m": 0.05,
        "finite_build_gapsize_b_m": 0.04,
        "width_min_m": 0.2,
        "width_max_m": 1.0,
        "poloidal_extent_half_width_rad": 0.5,
        "hardware_keepout_safety_margin_m": 0.1,
        "vacuum_vessel_major_radius_m": 3.0,
        "vacuum_vessel_minor_radius_m": 1.5,
        "tf_coil_count": 16,
        "tf_coil_major_radius_m": 4.0,
        "tf_coil_minor_radius_m": 1.0,
        "winding_surface_major_radius_m": 2.8,
        "winding_minor_radius_m": 0.8,
        "winding_surface_major_radius_min_m": 2.5,
        "winding_surface_major_radius_max_m": 3.5,
        "winding_minor_radius_min_m": 0.5,
        "winding_minor_radius_max_m": 1.0,
        "target_lcfs_search_min_major_radius_m": 2.0,
        "target_lcfs_search_step_m": 0.5,
        "tf_current_default_a": -1000.0,
        "banana_current_default_a": 1000.0,
        "volume_target_m3": 2.0,
        "toroidal_flux_s": 0.5,
        "pack_width_binormal_m": 0.3,
        "pack_depth_normal_m": 0.2,
    }
    values.update(overrides)
    return constraint_table.DeviceSpec(**values)


def _circle_xyz(R, z, radius, angle=0.0, quad=64):
    """A planar circle of ``radius`` in the plane at toroidal angle ``angle``."""
    curve = CurveXYZFourier(quad, 1)
    c, s = math.cos(angle), math.sin(angle)
    curve.x = np.array(
        [
            R * c,
            0.0,
            -R * s,
            R * s,
            0.0,
            R * c,
            z,
            radius,
            0.0,
        ]
    )
    return curve


def _ellipse_xyz(R, a, b, quad=128, z0=0.0):
    curve = CurveXYZFourier(quad, 1)
    curve.x = np.array([R, 0.0, a, 0.0, 0.0, 0.0, z0, b, 0.0])
    return curve


def _tilted_ellipse_xyz(R, a, b, angle=0.3, z0=0.1, quad=64):
    curve = CurveXYZFourier(quad, 1)
    c, s = math.cos(angle), math.sin(angle)
    curve.x = np.array(
        [
            R * c,
            -a * s,
            a * c,
            R * s,
            a * c,
            a * s,
            z0,
            b,
            0.0,
        ]
    )
    return curve


def _winding_surface(R0=2.0, a=1.0, nfp=1, mpol=1, ntor=0):
    surface = SurfaceRZFourier(nfp=nfp, stellsym=True, mpol=mpol, ntor=ntor)
    surface.set_rc(0, 0, R0)
    surface.set_rc(1, 0, a)
    surface.set_zs(1, 0, a)
    return surface


def _direction(dofs, seed=7):
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=len(dofs))
    return direction / np.linalg.norm(direction)


def _taylor_errors(case, objective, curve, parameterisation, steps, seed=7):
    base = np.array(parameterisation(), copy=True)
    direction = _direction(base, seed)
    errors = []
    for step in steps:
        curve.x = base + step * direction
        plus = objective.J()
        curve.x = base - step * direction
        minus = objective.J()
        curve.x = base
        gradient = np.asarray(objective.dJ(), dtype=float)
        if gradient.size != base.size:
            case.fail(f"{type(objective).__name__}: gradient has {gradient.size} entries for {base.size} DOFs")
        finite_difference = (plus - minus) / (2.0 * step)
        analytic = float(gradient @ direction)
        errors.append(abs(finite_difference - analytic) / max(1.0, abs(analytic)))
    return errors


class CoilTermTests(unittest.TestCase):
    def test_projected_ellipse_width_of_known_ellipse(self):
        surface = _winding_surface(R0=2.0, a=1.0)
        surface.fix_all()
        curve = CurveCWSFourierCPP(64, 1, surface)
        curve.x = np.array([0.0, 0.001, 0.0, 0.25, 0.0, 0.0005])
        objective = coil_terms.ProjectedEllipseWidth(curve, 2.0, 1.0)
        gamma = np.asarray(curve.gamma(), dtype=float)
        gammadash = np.asarray(curve.gammadash(), dtype=float)
        R = np.linalg.norm(gamma[:, :2], axis=-1)
        phi = np.arctan2(gamma[:, 1], gamma[:, 0])
        theta = np.arctan2(gamma[:, 2], -(R - 2.0))
        phi_ref = np.arctan2(np.mean(np.sin(phi)), np.mean(np.cos(phi)))
        dphi = np.mod(phi - phi_ref + np.pi, 2.0 * np.pi) - np.pi
        points = np.stack([2.0 * dphi, 1.0 * theta], axis=-1)
        weights = np.linalg.norm(gammadash, axis=-1)
        weights = weights / np.sum(weights)
        mean = np.sum(weights[:, None] * points, axis=0)
        centred = points - mean
        covariance = (weights[:, None] * centred).T @ centred
        eigenvalues = np.linalg.eigvalsh(covariance)
        expected = 2.0 * np.sqrt(2.0) * np.sqrt(eigenvalues[0])
        self.assertAlmostEqual(objective.J(), expected, places=10)

    def test_ellipse_width_of_known_ellipse(self):
        circle = _ellipse_xyz(3.0, 0.25, 0.25, quad=128)
        self.assertAlmostEqual(coil_terms.EllipseWidth(circle).J(), 0.5, places=10)
        ellipse = _ellipse_xyz(3.0, 0.3, 0.2, quad=128, z0=0.1)
        value = coil_terms.EllipseWidth(ellipse).J()
        self.assertGreaterEqual(value, 2.0 * 0.2)
        self.assertLess(value, 0.45)

    def test_poloidal_extent_of_known_circle(self):
        curve = _circle_xyz(2.6, 0.3, 0.2)
        R0 = 2.0
        Z0 = 0.0
        gamma = curve.gamma()
        R = np.hypot(gamma[:, 0], gamma[:, 1])
        expected = float(np.max(np.abs(np.arctan2(gamma[:, 2] - Z0, -(R - R0)))))
        self.assertAlmostEqual(coil_terms.max_poloidal_extent_rad(curve, R0, Z0), expected)
        self.assertGreater(expected, 0.0)
        self.assertLessEqual(expected, math.pi)

    def test_self_distance_of_known_pinch(self):
        curve = CurveXYZFourier(256, 2)
        dofs = np.zeros(len(curve.x))
        dofs[1] = 1.0
        dofs[13] = 1.0
        curve.x = dofs
        term = coil_terms.CurveSelfDistance(curve, 0.1, self_window_m=0.01)
        self.assertAlmostEqual(term.shortest_self_distance(), 0.0, delta=1.0e-10)
        self.assertGreater(term.J(), 0.0)
        hinge = coil_terms.CurveSelfIntersect(curve, 0.1, neighbor_skip=2)
        self.assertAlmostEqual(hinge.shortest_self_distance(), 0.0, delta=1.0e-10)
        self.assertGreater(hinge.J(), 0.0)

    def test_self_intersect_neighbor_skip_rule(self):
        order_three = CurveXYZFourier(64, 3)
        self.assertEqual(order_three.order, 3)
        self.assertEqual(coil_terms.self_intersect_neighbor_skip(order_three), 4)
        order_two = CurveXYZFourier(32, 2)
        self.assertEqual(coil_terms.self_intersect_neighbor_skip(order_two), 3)
        coarse = CurveXYZFourier(8, 3)
        skip = coil_terms.self_intersect_neighbor_skip(coarse)
        self.assertEqual(skip, 4)
        self.assertGreaterEqual(skip, len(coarse.quadpoints) // 2)
        with self.assertRaises(ValueError):
            coil_terms.CurveSelfIntersect(coarse, 0.1, neighbor_skip=skip)

        class _NoOrderCurve:
            order = None

        class _WrappedNoOrderCurve:
            order = None

            def __init__(self):
                self.curve = order_three

        for curve, name in (
            (_NoOrderCurve(), "_NoOrderCurve"),
            (_WrappedNoOrderCurve(), "_WrappedNoOrderCurve"),
        ):
            with self.subTest(curve=name):
                with self.assertRaisesRegex(ValueError, name):
                    coil_terms._curve_order(curve)

        class _WrappedOrderCurve:
            def __init__(self):
                self.curve = order_three

        self.assertEqual(coil_terms._curve_order(_WrappedOrderCurve()), 3)

        class _BareCurve:
            pass

        class _WrappedBareCurve:
            def __init__(self):
                self.curve = _BareCurve()

        with self.assertRaisesRegex(ValueError, "_WrappedBareCurve.*_BareCurve"):
            coil_terms._curve_order(_WrappedBareCurve())

        class _CycleFirst:
            pass

        class _CycleSecond:
            pass

        first = _CycleFirst()
        second = _CycleSecond()
        first.curve = second
        second.curve = first
        with self.assertRaisesRegex(ValueError, "_CycleFirst.*_CycleSecond"):
            coil_terms._curve_order(first)

    def test_taylor_every_optimizable(self):
        curve = _ellipse_xyz(3.0, 0.3, 0.2, quad=64, z0=0.1)
        tilted = _tilted_ellipse_xyz(3.0, 0.1, 0.05)
        framed = FramedCurveSurfaceTangent(tilted, 3.0)
        cases = [
            (coil_terms.EllipseWidth(curve), curve),
            (coil_terms.CurveSelfIntersect(curve, 0.4, neighbor_skip=3), curve),
            (coil_terms.CurveSelfDistance(curve, 0.4, self_window_m=0.05), curve),
            (coil_terms.CurveGlobalRadiusOfCurvature(curve, 0.2), curve),
            (coil_terms.CurveSurfaceGeodesicCurvature(framed, p=2, threshold=0.0), tilted),
            (
                coil_terms.RotationAwareCurvatureExcessPenalty(
                    framed,
                    tilted,
                    object(),
                    margin=0.0,
                    half_n_m=0.2,
                    half_b_m=0.1,
                    p=4,
                ),
                tilted,
            ),
        ]
        for objective, target in cases:
            with self.subTest(objective=type(objective).__name__):
                errors = _taylor_errors(
                    self,
                    objective,
                    target,
                    lambda target=target: target.x.copy(),
                    (2.0e-5, 1.0e-5, 5.0e-6),
                )
                self.assertGreater(errors[0], errors[-1])
                self.assertLess(errors[-1], 2.0e-5)

    def test_taylor_cws_width_and_poloidal(self):
        surface = _winding_surface(R0=2.0, a=1.0)
        surface.fix_all()
        curve = CurveCWSFourierCPP(64, 1, surface)
        curve.x = np.array([0.0, 0.001, 0.0, 0.25, 0.0, 0.0005])
        for objective in (
            coil_terms.ProjectedEllipseWidth(curve, 2.0, 1.0),
            coil_terms.PoloidalExtent(curve, 2.0, 0.1),
        ):
            with self.subTest(objective=type(objective).__name__):
                errors = _taylor_errors(
                    self,
                    objective,
                    curve,
                    lambda: curve.x.copy(),
                    (2.0e-5, 1.0e-5, 5.0e-6),
                )
                self.assertGreater(errors[0], errors[-1])
                self.assertLess(errors[-1], 2.0e-5)

    def test_taylor_signed_constraints(self):
        curve = _ellipse_xyz(3.0, 0.3, 0.2, quad=64, z0=0.1)
        temperature = 0.1
        cases = []
        for threshold in (0.2, math.pi / 2.0):
            cases.append(
                (
                    "poloidal_hard",
                    lambda threshold=threshold: coil_terms.poloidal_extent_signed_constraint(
                        curve, 3.0, threshold
                    )[1],
                )
            )
        cases.append(
            (
                "poloidal_smooth",
                lambda: coil_terms.smooth_max_poloidal_extent_signed_constraint(
                    curve, 3.0, 0.2, temperature, curve
                )[1],
            )
        )
        for name, gradient in cases:
            with self.subTest(name=name):
                base = curve.x.copy()
                direction = _direction(base, seed=11)
                errors = []
                for step in (2.0e-5, 1.0e-5, 5.0e-6):
                    curve.x = base + step * direction
                    plus = (
                        coil_terms.poloidal_extent_signed_constraint(curve, 3.0, 0.2)[0]
                        if name == "poloidal_hard"
                        else coil_terms.smooth_max_poloidal_extent_signed_constraint(
                            curve, 3.0, 0.2, temperature, curve
                        )[0]
                    )
                    curve.x = base - step * direction
                    minus = (
                        coil_terms.poloidal_extent_signed_constraint(curve, 3.0, 0.2)[0]
                        if name == "poloidal_hard"
                        else coil_terms.smooth_max_poloidal_extent_signed_constraint(
                            curve, 3.0, 0.2, temperature, curve
                        )[0]
                    )
                    curve.x = base
                    analytic = float(gradient() @ direction)
                    errors.append(abs((plus - minus) / (2.0 * step) - analytic))
                self.assertGreater(errors[0], errors[-1])
                self.assertLess(errors[-1], 2.0e-5)

    def test_hinges_are_zero_at_their_threshold(self):
        curve = _ellipse_xyz(3.0, 1.0, 0.2, quad=256)
        distance = coil_terms.CurveSelfDistance(curve, 0.5, self_window_m=0.05)
        self.assertGreater(distance.J(), 0.0)
        at_min = coil_terms.CurveSelfDistance(
            curve, distance.shortest_self_distance(), self_window_m=0.05
        )
        self.assertAlmostEqual(at_min.J(), 0.0, places=12)
        hinge = coil_terms.CurveSelfIntersect(curve, 0.5, neighbor_skip=2)
        self.assertGreater(hinge.J(), 0.0)
        at_min_hinge = coil_terms.CurveSelfIntersect(
            curve, hinge.shortest_self_distance(), neighbor_skip=2
        )
        self.assertAlmostEqual(at_min_hinge.J(), 0.0, places=12)
        groc = coil_terms.CurveGlobalRadiusOfCurvature(curve, 0.01)
        floor = groc.shortest_groc()
        at_floor = coil_terms.CurveGlobalRadiusOfCurvature(curve, floor)
        self.assertAlmostEqual(at_floor.J(), 0.0, places=20)
        poloidal = coil_terms.PoloidalExtent(curve, 3.0, coil_terms.max_poloidal_extent_rad(curve, 3.0))
        self.assertAlmostEqual(poloidal.J(), 0.0, places=20)
        self.assertAlmostEqual(float(np.linalg.norm(poloidal.dJ())), 0.0, places=12)

    def test_rotation_aware_requires_device_keywords(self):
        curve = _ellipse_xyz(3.0, 0.3, 0.2)
        framed = FramedCurveSurfaceTangent(curve, 3.0)
        with self.assertRaises(TypeError):
            coil_terms.RotationAwareCurvatureExcessPenalty(framed, curve, object())
        with self.assertRaises(TypeError):
            coil_terms.RotationAwareCurvatureExcessPenalty(
                framed, curve, object(), margin=0.0, half_n_m=0.1
            )

    def test_smooth_selection_limits_and_stability(self):
        values = np.array([1.0e6, -1.0e6, 3.0])
        maximum, weights = coil_terms.smoothmax_selected(values, 1.0e-8, 1.0e-12)
        self.assertTrue(np.isfinite(maximum))
        self.assertAlmostEqual(maximum, 1.0e6, delta=1.0e-6)
        self.assertAlmostEqual(float(np.sum(weights)), 1.0)
        minimum, weights = coil_terms.smoothmin_selected(values, 1.0e-8, 1.0e-12)
        self.assertTrue(np.isfinite(minimum))
        self.assertAlmostEqual(minimum, -1.0e6, delta=1.0e-6)
        self.assertAlmostEqual(float(np.sum(weights)), 1.0)
        for temperature in (1.0, 0.1, 0.01):
            maximum, _ = coil_terms.smoothmax_selected(np.array([0.0, 1.0]), temperature, 1.0e-12)
            minimum, _ = coil_terms.smoothmin_selected(np.array([0.0, 1.0]), temperature, 1.0e-12)
            self.assertGreaterEqual(maximum, 1.0)
            self.assertLessEqual(minimum, 0.0)

    def test_reference_surfaces(self):
        spec = _spec()
        surfaces = coil_terms.build_reference_surfaces(2, 0.8, 2.8, 1, 0, device=spec)
        self.assertAlmostEqual(surfaces.vessel.get_rc(0, 0), 3.0)
        self.assertAlmostEqual(surfaces.vessel.get_rc(1, 0), 1.5)
        self.assertAlmostEqual(surfaces.coil_winding_surface.get_rc(0, 0), 2.8)
        self.assertAlmostEqual(surfaces.coil_winding_surface.get_rc(1, 0), 0.8)
        self.assertAlmostEqual(
            surfaces.lcfs_clearance_reference.get_rc(0, 0), 2.8
        )
        self.assertAlmostEqual(
            surfaces.lcfs_clearance_reference.get_rc(1, 0), 0.7
        )
        moved = coil_terms.build_reference_surfaces(2, 0.6, 2.5, 1, 0, device=spec)
        self.assertAlmostEqual(moved.coil_winding_surface.get_rc(0, 0), 2.5)
        self.assertAlmostEqual(moved.coil_winding_surface.get_rc(1, 0), 0.6)
        self.assertAlmostEqual(
            moved.lcfs_clearance_reference.get_rc(0, 0),
            surfaces.lcfs_clearance_reference.get_rc(0, 0),
        )
        self.assertAlmostEqual(
            moved.lcfs_clearance_reference.get_rc(1, 0),
            surfaces.lcfs_clearance_reference.get_rc(1, 0),
        )
        with self.assertRaises(ValueError):
            coil_terms.build_reference_surfaces(
                2, 0.8, 2.8, device=_spec(winding_minor_radius_m=0.05)
            )
        with self.assertRaises(ValueError):
            coil_terms.build_reference_surfaces(2, 0.8, 2.8, 0, 0, device=spec)

    def test_valid_inputs_reject_bad_values(self):
        curve = _ellipse_xyz(3.0, 0.3, 0.2)
        with self.assertRaises(ValueError):
            coil_terms.ProjectedEllipseWidth(curve, 0.0, 1.0)
        with self.assertRaises(ValueError):
            coil_terms.PoloidalExtent(curve, 2.0, 0.0)
        with self.assertRaises(ValueError):
            coil_terms.PoloidalExtent(curve, 2.0, 0.5, p=True)
        with self.assertRaises(ValueError):
            coil_terms.CurveSelfIntersect(curve, 0.1, normalize=1)
        with self.assertRaises(ValueError):
            coil_terms.smoothmax_selected(np.array([]), 0.1, 1e-12)
        with self.assertRaises(ValueError):
            coil_terms.pairwise_block_min(np.zeros((0, 3)), np.zeros((1, 3)))


if __name__ == "__main__":
    unittest.main()
