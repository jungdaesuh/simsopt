"""
Tests for CurveCWSFourierCPP, a curve given by its angles on a coil winding surface.
Every quantity is compared with an independent reference: the surface points from
SurfaceRZFourier.gamma_lin at angles from a NumPy Fourier series, and finite
differences of those points, with step refinement.
"""
import json
import unittest

import numpy as np
import simsoptpp as sopp

from simsopt._core.json import GSONDecoder, GSONEncoder, SIMSON
from simsopt.geo.curvecwsfourier import CurveCWSFourierCPP
from simsopt.geo.surfacerzfourier import SurfaceRZFourier


def _winding_surface():
    surf = SurfaceRZFourier(nfp=2, stellsym=True, mpol=2, ntor=1)
    surf.set_rc(0, 0, 1.0)
    surf.set_rc(1, 0, 0.3)
    surf.set_zs(1, 0, 0.3)
    surf.set_rc(1, 1, 0.04)
    surf.set_zs(1, 1, 0.03)
    surf.set_rc(2, 0, 0.02)
    return surf


def _curve(quadpoints=48, G=0, H=0, order=2, surf=None):
    surf = _winding_surface() if surf is None else surf
    curve = CurveCWSFourierCPP(quadpoints, order, surf, G=G, H=H)
    rng = np.random.default_rng(2718)
    # curve.x also holds the free dofs of the winding surface; local_x is the curve's own
    x = 0.02 * rng.standard_normal(curve.local_x.shape)
    x[0] = 0.1          # phic(0): toroidal position of the coil
    x[2 * order + 1] = 0.05   # thetac(0)
    if G == 0:
        x[3 * order + 2] = 0.2  # thetas(1): a closed loop on the surface without poloidal winding
    curve.local_x = x
    return curve


def _reference_angles(curve, t):
    order = curve.order
    c = curve.local_x
    phic, phis = c[:order + 1], c[order + 1:2 * order + 1]
    thetac, thetas = c[2 * order + 1:3 * order + 2], c[3 * order + 2:]
    phi = sum(phic[m] * np.cos(2 * np.pi * m * t) for m in range(order + 1)) \
        + sum(phis[m - 1] * np.sin(2 * np.pi * m * t) for m in range(1, order + 1)) + curve.H * t
    theta = sum(thetac[m] * np.cos(2 * np.pi * m * t) for m in range(order + 1)) \
        + sum(thetas[m - 1] * np.sin(2 * np.pi * m * t) for m in range(1, order + 1)) + curve.G * t
    return phi, theta


def _reference_gamma(curve, t):
    phi, theta = _reference_angles(curve, np.asarray(t, dtype=float))
    out = np.zeros((phi.size, 3))
    curve.surf.gamma_lin(out, phi, theta)
    return out


def _central_derivative(f, h, order):
    """Central difference of order 1, 2 or 3 in the curve parameter, error O(h^2)."""
    if order == 1:
        return (f(h) - f(-h)) / (2 * h)
    if order == 2:
        return (f(h) - 2 * f(0.) + f(-h)) / h**2
    return (f(2 * h) - 2 * f(h) + 2 * f(-h) - f(-2 * h)) / (2 * h**3)


class CurveCWSFourierTests(unittest.TestCase):
    def assert_second_order(self, errors):
        errors = np.asarray(errors)
        # each halving of the step must cut the error by about 4
        np.testing.assert_array_less(2.8, errors[:-1] / errors[1:])

    def test_gamma_is_the_surface_at_the_fourier_angles(self):
        for G, H in ((0, 0), (1, 0), (0, 1)):
            with self.subTest(G=G, H=H):
                curve = _curve(G=G, H=H)
                ref = _reference_gamma(curve, curve.quadpoints)
                np.testing.assert_allclose(curve.gamma(), ref, rtol=0, atol=1e-13)
                # the C++ accessor goes through gamma_impl
                np.testing.assert_allclose(sopp.Curve.gamma(curve), ref, rtol=0, atol=1e-13)

    def test_parameter_derivatives_match_finite_differences(self):
        curve = _curve(G=1)
        t = np.asarray(curve.quadpoints)
        accessors = {1: sopp.Curve.gammadash, 2: sopp.Curve.gammadashdash, 3: sopp.Curve.gammadashdashdash}
        python = {1: curve.gammadash, 2: curve.gammadashdash, 3: curve.gammadashdashdash}
        for k in (1, 2, 3):
            with self.subTest(derivative=k):
                value = accessors[k](curve)
                np.testing.assert_allclose(value, python[k](), rtol=0, atol=1e-11)
                errors = []
                for h in (4e-3, 2e-3, 1e-3, 5e-4):
                    fd = _central_derivative(lambda s: _reference_gamma(curve, t + s), h, k)
                    errors.append(np.max(np.abs(fd - value)) / np.max(np.abs(value)))
                self.assert_second_order(errors)
                self.assertLess(errors[-1], 1e-4)

    def test_dof_derivatives_match_finite_differences(self):
        curve = _curve(G=1)
        x0 = curve.local_x.copy()
        direction = np.random.default_rng(5).standard_normal(x0.shape)
        quantities = {
            "gamma": (sopp.Curve.dgamma_by_dcoeff, curve.gamma),
            "gammadash": (sopp.Curve.dgammadash_by_dcoeff, curve.gammadash),
            "gammadashdash": (sopp.Curve.dgammadashdash_by_dcoeff, curve.gammadashdash),
            "gammadashdashdash": (sopp.Curve.dgammadashdashdash_by_dcoeff, curve.gammadashdashdash),
        }
        for name, (jacobian, value) in quantities.items():
            with self.subTest(quantity=name):
                curve.local_x = x0
                exact = np.einsum("ijk,k->ij", jacobian(curve), direction)
                errors = []
                for h in (2e-4, 1e-4, 5e-5, 2.5e-5):
                    curve.local_x = x0 + h * direction
                    plus = np.array(value())
                    curve.local_x = x0 - h * direction
                    minus = np.array(value())
                    errors.append(np.max(np.abs((plus - minus) / (2 * h) - exact)) / np.max(np.abs(exact)))
                curve.local_x = x0
                self.assert_second_order(errors)
                self.assertLess(errors[-1], 1e-6)

    def test_vjps_cover_curve_and_surface_dofs(self):
        curve = _curve(G=1)
        rng = np.random.default_rng(11)
        v = rng.standard_normal((len(curve.quadpoints), 3))
        # curve.x holds the free dofs of the curve and of its winding surface
        x0 = curve.x.copy()
        self.assertEqual(x0.size, curve.local_x.size + curve.surf.x.size)
        direction = rng.standard_normal(x0.shape)
        vjps = {
            "gamma": (curve.dgamma_by_dcoeff_vjp, curve.gamma),
            "gammadash": (curve.dgammadash_by_dcoeff_vjp, curve.gammadash),
            "gammadashdash": (curve.dgammadashdash_by_dcoeff_vjp, curve.gammadashdash),
            "gammadashdashdash": (curve.dgammadashdashdash_by_dcoeff_vjp, curve.gammadashdashdash),
        }
        for name, (vjp, value) in vjps.items():
            with self.subTest(quantity=name):
                curve.x = x0
                exact = float(vjp(v)(curve) @ direction)
                errors = []
                for h in (1e-3, 5e-4, 2.5e-4, 1.25e-4):
                    curve.x = x0 + h * direction
                    plus = float(np.sum(v * value()))
                    curve.x = x0 - h * direction
                    minus = float(np.sum(v * value()))
                    errors.append(abs((plus - minus) / (2 * h) - exact) / abs(exact))
                curve.x = x0
                self.assert_second_order(errors)

    def test_bound_vjp_methods_and_curvature(self):
        curve = _curve(G=1)
        v = np.random.default_rng(3).standard_normal((len(curve.quadpoints), 3))
        bound = {
            "dgamma_by_dcoeff_vjp_impl": sopp.Curve.dgamma_by_dcoeff,
            "dgammadash_by_dcoeff_vjp_impl": sopp.Curve.dgammadash_by_dcoeff,
            "dgammadashdash_by_dcoeff_vjp_impl": sopp.Curve.dgammadashdash_by_dcoeff,
        }
        for name, jacobian in bound.items():
            with self.subTest(method=name):
                np.testing.assert_allclose(getattr(sopp.Curve, name)(curve, v),
                                           np.einsum("ij,ijk->k", v, jacobian(curve)), rtol=1e-12, atol=1e-12)
        # curvature from the bound derivatives against the curvature of the reference points
        t = np.asarray(curve.quadpoints)
        h = 1e-4
        d1 = _central_derivative(lambda s: _reference_gamma(curve, t + s), h, 1)
        d2 = _central_derivative(lambda s: _reference_gamma(curve, t + s), h, 2)
        kappa_fd = np.linalg.norm(np.cross(d1, d2), axis=1) / np.linalg.norm(d1, axis=1)**3
        np.testing.assert_allclose(sopp.Curve.kappa(curve), kappa_fd, rtol=1e-5)

    def test_json_round_trip_keeps_module_and_geometry(self):
        curve = _curve(G=1, H=0)
        text = json.dumps(SIMSON(curve), cls=GSONEncoder)
        payload = json.loads(text)
        modules = {entry["@module"] for entry in payload["simsopt_objs"].values() if "@class" in entry
                   and entry["@class"] == "CurveCWSFourierCPP"}
        self.assertEqual(modules, {"simsopt.geo.curvecwsfourier"})
        loaded = json.loads(text, cls=GSONDecoder)
        self.assertIsInstance(loaded, CurveCWSFourierCPP)
        np.testing.assert_array_equal(loaded.x, curve.x)
        np.testing.assert_allclose(loaded.gamma(), curve.gamma(), rtol=0, atol=1e-15)
        self.assertEqual((loaded.order, loaded.G, loaded.H), (curve.order, curve.G, curve.H))

    def test_invalid_inputs_are_rejected_by_name(self):
        surf = _winding_surface()
        cases = [
            ("quadpoints", dict(quadpoints=4)),
            ("quadpoints", dict(quadpoints=5000)),
            ("quadpoints", dict(quadpoints=True)),
            ("quadpoints", dict(quadpoints=np.linspace(0, 1, 16) + 0j)),
            ("quadpoints", dict(quadpoints=np.full(16, np.nan))),
            ("order", dict(order=2.0)),
            ("order", dict(order=-1)),
            ("order", dict(order=True)),
            ("G", dict(G=0.5)),
            ("H", dict(H="1")),
            ("surf", dict(surf=object())),
        ]
        for name, kwargs in cases:
            with self.subTest(parameter=name, value=kwargs):
                args = dict(quadpoints=32, order=2, surf=surf, G=0, H=0)
                args.update(kwargs)
                with self.assertRaisesRegex(ValueError, name):
                    CurveCWSFourierCPP(**args)
        curve = CurveCWSFourierCPP(np.linspace(0, 1, 16, endpoint=False), 1, surf)
        self.assertEqual(len(curve.quadpoints), 16)


if __name__ == "__main__":
    unittest.main()
