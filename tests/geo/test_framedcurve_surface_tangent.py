"""
Tests for FramedCurveSurfaceTangent: orthonormality, the relation of the frame to the
torus normal, parameter derivatives and dof VJPs against central differences, and
agreement of the two VJP forms on the same cotangents.
"""
import unittest

import numpy as np

from simsopt._core.optimizable import Optimizable
from simsopt.geo.curvexyzfourier import CurveXYZFourier
from simsopt.geo.framedcurve import (
    FrameRotation,
    FramedCurveSurfaceTangent,
    surface_tangent_normal_direction,
)

R0, Z0 = 1.0, 0.1


def _coil(quadpoints, seed=0):
    """A modular coil around the torus cross-section at toroidal angle 0.3, slightly perturbed."""
    curve = CurveXYZFourier(quadpoints, 3)
    phi0, a = 0.3, 0.35
    curve.set("xc(0)", R0 * np.cos(phi0))
    curve.set("yc(0)", R0 * np.sin(phi0))
    curve.set("zc(0)", Z0)
    curve.set("xc(1)", a * np.cos(phi0))
    curve.set("yc(1)", a * np.sin(phi0))
    curve.set("zs(1)", a)
    rng = np.random.default_rng(seed)
    curve.x = curve.x + 0.01 * rng.standard_normal(curve.x.shape)
    return curve


def _framed(quadpoints=np.linspace(0, 1, 40, endpoint=False), rotation_dofs=(0.2, 0.1, -0.05)):
    curve = _coil(quadpoints)
    rotation = FrameRotation(curve.quadpoints, 1)
    rotation.x = np.asarray(rotation_dofs)
    return FramedCurveSurfaceTangent(curve, R0, Z0, rotation), curve, rotation


def _outward_torus_normal(points):
    """Unit vector from the nearest point of the axis circle (radius R0, height Z0) to each point."""
    rho = np.hypot(points[:, 0], points[:, 1])
    axis = np.stack([R0 * points[:, 0] / rho, R0 * points[:, 1] / rho, np.full_like(rho, Z0)], axis=1)
    delta = points - axis
    return delta / np.linalg.norm(delta, axis=1)[:, None]


class _Joint(Optimizable):
    def __init__(self, parents):
        super().__init__(depends_on=list(parents))


class FramedCurveSurfaceTangentTests(unittest.TestCase):
    def assert_second_order(self, errors, final):
        errors = np.asarray(errors)
        np.testing.assert_array_less(2.8, errors[:-1] / errors[1:])
        self.assertLess(errors[-1], final)

    def test_frame_is_orthonormal_and_follows_the_torus_normal(self):
        fc, curve, _ = _framed(rotation_dofs=(0.0, 0.0, 0.0))
        t, n, b = (np.asarray(v) for v in fc.rotated_frame())
        for u, w, expected in ((t, t, 1), (n, n, 1), (b, b, 1), (t, n, 0), (t, b, 0), (n, b, 0)):
            np.testing.assert_allclose(np.sum(u * w, axis=1), expected, atol=1e-14)
        np.testing.assert_allclose(np.cross(t, n), b, atol=1e-14)
        normal = _outward_torus_normal(curve.gamma())
        np.testing.assert_allclose(np.asarray(surface_tangent_normal_direction(curve.gamma(), R0, Z0)), normal,
                                   atol=1e-14)
        # the binormal lies in the tangent plane of the torus, the normal points outward
        np.testing.assert_allclose(np.sum(b * normal, axis=1), 0.0, atol=1e-14)
        self.assertTrue(np.all(np.sum(n * normal, axis=1) > 0))
        # a rotation turns n and b about t
        fc_rot, _, rotation = _framed()
        alpha = rotation.alpha(curve.quadpoints)
        _, n_rot, b_rot = (np.asarray(v) for v in fc_rot.rotated_frame())
        np.testing.assert_allclose(n_rot, np.cos(alpha)[:, None] * n - np.sin(alpha)[:, None] * b, atol=1e-14)
        np.testing.assert_allclose(b_rot, np.sin(alpha)[:, None] * n + np.cos(alpha)[:, None] * b, atol=1e-14)

    def test_parameter_derivatives_match_finite_differences(self):
        qp = np.linspace(0, 1, 40, endpoint=False)
        fc, curve, rotation = _framed(qp)
        dash = [np.asarray(v) for v in fc.rotated_frame_dash()]
        dashdash = [np.asarray(v) for v in fc.rotated_frame_dashdash()]

        def frame_at(shift):
            shifted, c, r = _framed(qp + shift)
            c.x, r.x = curve.x, rotation.x
            return [np.asarray(v) for v in shifted.rotated_frame()]

        for k, exact in ((1, dash), (2, dashdash)):
            errors = []
            for h in (2e-3, 1e-3, 5e-4, 2.5e-4):
                plus, mid, minus = frame_at(h), frame_at(0.0), frame_at(-h)
                fd = [(p - m) / (2 * h) if k == 1 else (p - 2 * c + m) / h**2 for p, c, m in zip(plus, mid, minus)]
                errors.append(max(np.max(np.abs(f - e)) / np.max(np.abs(e)) for f, e in zip(fd, exact)))
            with self.subTest(derivative=k):
                self.assert_second_order(errors, 1e-4)
        frame, frame_dash = fc.rotated_frame_and_dash()
        for u, w in zip(frame + frame_dash, list(fc.rotated_frame()) + dash):
            np.testing.assert_array_equal(np.asarray(u), np.asarray(w))

    def _check_vjp(self, fc, joint, value, derivative, seed):
        x0 = joint.x.copy()
        direction = np.random.default_rng(seed).standard_normal(x0.shape)
        exact = float(derivative(joint) @ direction)
        errors = []
        for h in (2e-5, 1e-5, 5e-6, 2.5e-6):
            joint.x = x0 + h * direction
            plus = value()
            joint.x = x0 - h * direction
            minus = value()
            errors.append(abs((plus - minus) / (2 * h) - exact))
        joint.x = x0
        self.assert_second_order(errors, 1e-7 * abs(exact))

    def test_dof_vjps_match_finite_differences(self):
        fc, curve, rotation = _framed()
        joint = _Joint([curve, rotation])
        rng = np.random.default_rng(3)
        v0, v1, v2 = (rng.standard_normal((40, 3)) for _ in range(3))

        def frame_sum():
            t, n, b = fc.rotated_frame()
            return float(np.sum(v0 * t + v1 * n + v2 * b))

        def frame_dash_sum():
            t, n, b = fc.rotated_frame_dash()
            return float(np.sum(v0 * t + v1 * n + v2 * b))

        with self.subTest(form="frame"):
            self._check_vjp(fc, joint, frame_sum, fc.rotated_frame_dcoeff_vjp3(v0, v1, v2), 4)
        with self.subTest(form="frame_dash"):
            self._check_vjp(fc, joint, frame_dash_sum, fc.rotated_frame_dash_dcoeff_vjp3(v0, v1, v2), 5)
        w = rng.standard_normal(40)
        with self.subTest(form="torsion"):
            self._check_vjp(fc, joint, lambda: float(np.sum(w * fc.frame_torsion())),
                            fc.dframe_torsion_by_dcoeff_vjp(w), 6)
        with self.subTest(form="binormal_curvature"):
            self._check_vjp(fc, joint, lambda: float(np.sum(w * fc.frame_binormal_curvature())),
                            fc.dframe_binormal_curvature_by_dcoeff_vjp(w), 7)

    def test_both_vjp_forms_agree_on_the_same_cotangents(self):
        fc, curve, rotation = _framed()
        joint = _Joint([curve, rotation])
        v = np.random.default_rng(8).standard_normal((40, 3))
        dn, db = 0.03, -0.02
        zero = np.zeros_like(v)

        parts = [fc.rotated_frame_dcoeff_vjp(v, dn, db, arg) for arg in range(4)]
        self.assertIsNone(parts[2])
        base = curve.dgamma_by_dcoeff_vjp(parts[0]) + curve.dgammadash_by_dcoeff_vjp(parts[1]) \
            + rotation.dalpha_by_dcoeff_vjp(curve.quadpoints, parts[3])
        np.testing.assert_allclose(base(joint), fc.rotated_frame_dcoeff_vjp3(zero, dn * v, db * v)(joint),
                                   rtol=1e-13, atol=1e-13)

        parts = [fc.rotated_frame_dash_dcoeff_vjp(v, dn, db, arg) for arg in range(6)]
        self.assertIsNone(parts[3])
        base = curve.dgamma_by_dcoeff_vjp(parts[0]) + curve.dgammadash_by_dcoeff_vjp(parts[1]) \
            + curve.dgammadashdash_by_dcoeff_vjp(parts[2]) \
            + rotation.dalpha_by_dcoeff_vjp(curve.quadpoints, parts[4]) \
            + rotation.dalphadash_by_dcoeff_vjp(curve.quadpoints, parts[5])
        np.testing.assert_allclose(base(joint), fc.rotated_frame_dash_dcoeff_vjp3(zero, dn * v, db * v)(joint),
                                   rtol=1e-13, atol=1e-13)

    def test_invalid_geometry_is_rejected_by_name(self):
        curve = _coil(np.linspace(0, 1, 16, endpoint=False))
        for name, args in (("major_radius", (0.0, 0.0)), ("major_radius", (np.nan, 0.0)), ("major_radius", (True, 0.0)),
                           ("midplane_z", (1.0, np.inf)), ("midplane_z", (1.0, "0"))):
            with self.subTest(parameter=name, args=args):
                with self.assertRaisesRegex(ValueError, name):
                    FramedCurveSurfaceTangent(curve, *args)


if __name__ == "__main__":
    unittest.main()
