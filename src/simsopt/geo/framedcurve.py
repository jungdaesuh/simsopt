import numpy as np
import jax.numpy as jnp
from jax import vjp, jvp
import simsoptpp as sopp
from .._core.optimizable import Optimizable
from .._core.derivative import Derivative
from .curve import Curve
from .jit import jit

__all__ = ['FramedCurve', 'FramedCurveFrenet', 'FramedCurveCentroid', 'FramedCurveSurfaceTangent',
           'FrameRotation', 'ZeroRotation', 'FramedCurve']


class FramedCurve(sopp.Curve, Curve):

    def __init__(self, curve, rotation=None):
        """
        A FramedCurve defines an orthonormal basis around a Curve, 
        where one basis is taken to be the tangent along the Curve. 
        The frame is defined with respect to a reference frame,
        either centroid or frenet. A rotation angle defines the rotation 
        with respect to this reference frame. 
        """
        self.curve = curve
        sopp.Curve.__init__(self, curve.quadpoints)
        deps = [curve]
        if rotation is not None:
            deps.append(rotation)
        if rotation is None:
            rotation = ZeroRotation(curve.quadpoints)
        self.rotation = rotation
        Curve.__init__(self, depends_on=deps)


class FramedCurveFrenet(FramedCurve):
    r"""
    Given a curve, one defines a reference frame using the Frenet normal and
    binormal vectors:

    tangent = dr/dl

    normal = (dtangent/dl)/||dtangent/dl||

    binormal = tangent x normal 

    In addition, we specify an angle along the curve that 
    defines the rotation with respect to this reference frame. 
    """

    def __init__(self, curve, rotation=None):
        FramedCurve.__init__(self, curve, rotation)

        self.binorm = jit(lambda gamma, gammadash, gammadashdash, gammadashdashdash, alpha, alphadash: binormal_curvature_pure_frenet(
            gamma, gammadash, gammadashdash, gammadashdashdash, alpha, alphadash))
        self.binormgrad_vjp0 = jit(lambda gamma, gammadash, gammadashdash, gammadashdashdash, alpha, alphadash, v: vjp(
            lambda g: self.binorm(g, gammadash, gammadashdash, gammadashdashdash, alpha, alphadash), gamma)[1](v)[0])
        self.binormgrad_vjp1 = jit(lambda gamma, gammadash, gammadashdash, gammadashdashdash, alpha, alphadash, v: vjp(
            lambda g: self.binorm(gamma, g, gammadashdash, gammadashdashdash, alpha, alphadash), gammadash)[1](v)[0])
        self.binormgrad_vjp2 = jit(lambda gamma, gammadash, gammadashdash, gammadashdashdash, alpha, alphadash, v: vjp(
            lambda g: self.binorm(gamma, gammadash, g, gammadashdashdash, alpha, alphadash), gammadashdash)[1](v)[0])
        self.binormgrad_vjp3 = jit(lambda gamma, gammadash, gammadashdash, gammadashdashdash, alpha, alphadash, v: vjp(
            lambda g: self.binorm(gamma, gammadash, gammadashdash, g, alpha, alphadash), gammadashdashdash)[1](v)[0])
        self.binormgrad_vjp4 = jit(lambda gamma, gammadash, gammadashdash, gammadashdashdash, alpha, alphadash, v: vjp(
            lambda g: self.binorm(gamma, gammadash, gammadashdash, gammadashdashdash, g, alphadash), alpha)[1](v)[0])
        self.binormgrad_vjp5 = jit(lambda gamma, gammadash, gammadashdash, gammadashdashdash, alpha, alphadash, v: vjp(
            lambda g: self.binorm(gamma, gammadash, gammadashdash, gammadashdashdash, alpha, g), alphadash)[1](v)[0])

        self.torsion = jit(lambda gamma, gammadash, gammadashdash, gammadashdashdash, alpha, alphadash: torsion_pure_frenet(
            gamma, gammadash, gammadashdash, gammadashdashdash, alpha, alphadash))
        self.torsiongrad_vjp0 = jit(lambda gamma, gammadash, gammadashdash, gammadashdashdash, alpha, alphadash, v: vjp(
            lambda g: self.torsion(g, gammadash, gammadashdash, gammadashdashdash, alpha, alphadash), gamma)[1](v)[0])
        self.torsiongrad_vjp1 = jit(lambda gamma, gammadash, gammadashdash, gammadashdashdash, alpha, alphadash, v: vjp(
            lambda g: self.torsion(gamma, g, gammadashdash, gammadashdashdash, alpha, alphadash), gammadash)[1](v)[0])
        self.torsiongrad_vjp2 = jit(lambda gamma, gammadash, gammadashdash, gammadashdashdash, alpha, alphadash, v: vjp(
            lambda g: self.torsion(gamma, gammadash, g, gammadashdashdash, alpha, alphadash), gammadashdash)[1](v)[0])
        self.torsiongrad_vjp3 = jit(lambda gamma, gammadash, gammadashdash, gammadashdashdash, alpha, alphadash, v: vjp(
            lambda g: self.torsion(gamma, gammadash, gammadashdash, g, alpha, alphadash), gammadashdashdash)[1](v)[0])
        self.torsiongrad_vjp4 = jit(lambda gamma, gammadash, gammadashdash, gammadashdashdash, alpha, alphadash, v: vjp(
            lambda g: self.torsion(gamma, gammadash, gammadashdash, gammadashdashdash, g, alphadash), alpha)[1](v)[0])
        self.torsiongrad_vjp5 = jit(lambda gamma, gammadash, gammadashdash, gammadashdashdash, alpha, alphadash, v: vjp(
            lambda g: self.torsion(gamma, gammadash, gammadashdash, gammadashdashdash, alpha, g), alphadash)[1](v)[0])

    def rotated_frame(self):
        return rotated_frenet_frame(self.curve.gamma(), self.curve.gammadash(), self.curve.gammadashdash(), self.rotation.alpha(self.curve.quadpoints))

    def rotated_frame_dash(self):
        return rotated_frenet_frame_dash(
            self.curve.gamma(), self.curve.gammadash(), self.curve.gammadashdash(), self.curve.gammadashdashdash(),
            self.rotation.alpha(self.curve.quadpoints), self.rotation.alphadash(self.curve.quadpoints)
        )

    def frame_torsion(self):
        """Exports frame torsion along a curve"""
        gamma = self.curve.gamma()
        d1gamma = self.curve.gammadash()
        d2gamma = self.curve.gammadashdash()
        d3gamma = self.curve.gammadashdashdash()
        alpha = self.rotation.alpha(self.curve.quadpoints)
        alphadash = self.rotation.alphadash(self.curve.quadpoints)
        return self.torsion(gamma, d1gamma, d2gamma, d3gamma, alpha, alphadash)

    def frame_binormal_curvature(self):
        gamma = self.curve.gamma()
        d1gamma = self.curve.gammadash()
        d2gamma = self.curve.gammadashdash()
        d3gamma = self.curve.gammadashdashdash()
        alpha = self.rotation.alpha(self.curve.quadpoints)
        alphadash = self.rotation.alphadash(self.curve.quadpoints)
        return self.binorm(gamma, d1gamma, d2gamma, d3gamma, alpha, alphadash)

    def dframe_torsion_by_dcoeff_vjp(self, v):
        gamma = self.curve.gamma()
        d1gamma = self.curve.gammadash()
        d2gamma = self.curve.gammadashdash()
        d3gamma = self.curve.gammadashdashdash()
        alpha = self.rotation.alpha(self.curve.quadpoints)
        alphadash = self.rotation.alphadash(self.curve.quadpoints)

        grad0 = self.torsiongrad_vjp0(gamma, d1gamma, d2gamma,
                                      d3gamma, alpha, alphadash, v)
        grad1 = self.torsiongrad_vjp1(gamma, d1gamma, d2gamma,
                                      d3gamma, alpha, alphadash, v)
        grad2 = self.torsiongrad_vjp2(gamma, d1gamma, d2gamma,
                                      d3gamma, alpha, alphadash, v)
        grad3 = self.torsiongrad_vjp3(gamma, d1gamma, d2gamma,
                                      d3gamma, alpha, alphadash, v)
        grad4 = self.torsiongrad_vjp4(gamma, d1gamma, d2gamma,
                                      d3gamma, alpha, alphadash, v)
        grad5 = self.torsiongrad_vjp5(gamma, d1gamma, d2gamma,
                                      d3gamma, alpha, alphadash, v)

        return self.curve.dgamma_by_dcoeff_vjp(grad0) \
            + self.curve.dgammadash_by_dcoeff_vjp(grad1) \
            + self.curve.dgammadashdash_by_dcoeff_vjp(grad2) \
            + self.curve.dgammadashdashdash_by_dcoeff_vjp(grad3) \
            + self.rotation.dalpha_by_dcoeff_vjp(self.curve.quadpoints, grad4) \
            + self.rotation.dalphadash_by_dcoeff_vjp(self.curve.quadpoints, grad5)

    def dframe_binormal_curvature_by_dcoeff_vjp(self, v):
        gamma = self.curve.gamma()
        d1gamma = self.curve.gammadash()
        d2gamma = self.curve.gammadashdash()
        d3gamma = self.curve.gammadashdashdash()
        alpha = self.rotation.alpha(self.curve.quadpoints)
        alphadash = self.rotation.alphadash(self.curve.quadpoints)

        grad0 = self.binormgrad_vjp0(gamma, d1gamma, d2gamma,
                                     d3gamma, alpha, alphadash, v)
        grad1 = self.binormgrad_vjp1(gamma, d1gamma, d2gamma,
                                     d3gamma, alpha, alphadash, v)
        grad2 = self.binormgrad_vjp2(gamma, d1gamma, d2gamma,
                                     d3gamma, alpha, alphadash, v)
        grad3 = self.binormgrad_vjp3(gamma, d1gamma, d2gamma,
                                     d3gamma, alpha, alphadash, v)
        grad4 = self.binormgrad_vjp4(gamma, d1gamma, d2gamma,
                                     d3gamma, alpha, alphadash, v)
        grad5 = self.binormgrad_vjp5(gamma, d1gamma, d2gamma,
                                     d3gamma, alpha, alphadash, v)

        return self.curve.dgamma_by_dcoeff_vjp(grad0) \
            + self.curve.dgammadash_by_dcoeff_vjp(grad1) \
            + self.curve.dgammadashdash_by_dcoeff_vjp(grad2) \
            + self.curve.dgammadashdashdash_by_dcoeff_vjp(grad3) \
            + self.rotation.dalpha_by_dcoeff_vjp(self.curve.quadpoints, grad4) \
            + self.rotation.dalphadash_by_dcoeff_vjp(self.curve.quadpoints, grad5)

    def rotated_frame_dcoeff_vjp(self, v, dn, db, arg=0):
        assert arg in [0, 1, 2, 3]
        g = self.curve.gamma()
        gd = self.curve.gammadash()
        gdd = self.curve.gammadashdash()
        a = self.rotation.alpha(self.curve.quadpoints)
        zero = np.zeros_like(v)
        if arg == 0:
            return rotated_frenet_frame_dcoeff_vjp0(
                g, gd, gdd, a, (zero, dn*v, db*v))
        elif arg == 1:
            return rotated_frenet_frame_dcoeff_vjp1(
                g, gd, gdd, a, (zero, dn*v, db*v))
        elif arg == 2:
            return rotated_frenet_frame_dcoeff_vjp2(
                g, gd, gdd, a, (zero, dn*v, db*v))
        elif arg == 3:
            return rotated_frenet_frame_dcoeff_vjp3(
                g, gd, gdd, a, (zero, dn*v, db*v))

    def rotated_frame_dash_dcoeff_vjp(self, v, dn, db, arg=0):
        assert arg in [0, 1, 2, 3, 4, 5]
        g = self.curve.gamma()
        gd = self.curve.gammadash()
        gdd = self.curve.gammadashdash()
        gddd = self.curve.gammadashdashdash()
        a = self.rotation.alpha(self.curve.quadpoints)
        ad = self.rotation.alphadash(self.curve.quadpoints)
        zero = np.zeros_like(v)
        if arg == 0:
            return rotated_frenet_frame_dash_dcoeff_vjp0(
                g, gd, gdd, gddd, a, ad, (zero, dn*v, db*v))
        if arg == 1:
            return rotated_frenet_frame_dash_dcoeff_vjp1(
                g, gd, gdd, gddd, a, ad, (zero, dn*v, db*v))
        if arg == 2:
            return rotated_frenet_frame_dash_dcoeff_vjp2(
                g, gd, gdd, gddd, a, ad, (zero, dn*v, db*v))
        if arg == 3:
            return rotated_frenet_frame_dash_dcoeff_vjp3(
                g, gd, gdd, gddd, a, ad, (zero, dn*v, db*v))
        if arg == 4:
            return rotated_frenet_frame_dash_dcoeff_vjp4(
                g, gd, gdd, gddd, a, ad, (zero, dn*v, db*v))
        if arg == 5:
            return rotated_frenet_frame_dash_dcoeff_vjp5(
                g, gd, gdd, gddd, a, ad, (zero, dn*v, db*v))


class FramedCurveCentroid(FramedCurve):
    """
    Implementation of the centroid frame introduced in
    Singh et al, "Optimization of finite-build stellarator coils",
    Journal of Plasma Physics 86 (2020),
    doi:10.1017/S0022377820000756. 
    Given a curve, one defines a reference frame using the normal and
    binormal vector based on the centoid of the coil. In addition, we specify an 
    angle along the curve that defines the rotation with respect to this 
    reference frame. 

    The idea is explained well in Figure 1 in the reference above.
    """

    def __init__(self, curve, rotation=None):
        FramedCurve.__init__(self, curve, rotation)

        self.torsion = jit(lambda gamma, gammadash, gammadashdash, alpha, alphadash: torsion_pure_centroid(
            gamma, gammadash, gammadashdash, alpha, alphadash))
        self.torsiongrad_vjp0 = jit(lambda gamma, gammadash, gammadashdash, alpha, alphadash, v: vjp(
            lambda g: self.torsion(g, gammadash, gammadashdash, alpha, alphadash), gamma)[1](v)[0])
        self.torsiongrad_vjp1 = jit(lambda gamma, gammadash, gammadashdash, alpha, alphadash, v: vjp(
            lambda g: self.torsion(gamma, g, gammadashdash, alpha, alphadash), gammadash)[1](v)[0])
        self.torsiongrad_vjp2 = jit(lambda gamma, gammadash, gammadashdash, alpha, alphadash, v: vjp(
            lambda g: self.torsion(gamma, gammadash, g, alpha, alphadash), gammadashdash)[1](v)[0])
        self.torsiongrad_vjp4 = jit(lambda gamma, gammadash, gammadashdash, alpha, alphadash, v: vjp(
            lambda g: self.torsion(gamma, gammadash, gammadashdash, g, alphadash), alpha)[1](v)[0])
        self.torsiongrad_vjp5 = jit(lambda gamma, gammadash, gammadashdash, alpha, alphadash, v: vjp(
            lambda g: self.torsion(gamma, gammadash, gammadashdash, alpha, g), alphadash)[1](v)[0])

        self.binorm = jit(lambda gamma, gammadash, gammadashdash, alpha, alphadash: binormal_curvature_pure_centroid(
            gamma, gammadash, gammadashdash, alpha, alphadash))
        self.binormgrad_vjp0 = jit(lambda gamma, gammadash, gammadashdash, alpha, alphadash, v: vjp(
            lambda g: self.binorm(g, gammadash, gammadashdash, alpha, alphadash), gamma)[1](v)[0])
        self.binormgrad_vjp1 = jit(lambda gamma, gammadash, gammadashdash, alpha, alphadash, v: vjp(
            lambda g: self.binorm(gamma, g, gammadashdash, alpha, alphadash), gammadash)[1](v)[0])
        self.binormgrad_vjp2 = jit(lambda gamma, gammadash, gammadashdash, alpha, alphadash, v: vjp(
            lambda g: self.binorm(gamma, gammadash, g, alpha, alphadash), gammadashdash)[1](v)[0])
        self.binormgrad_vjp4 = jit(lambda gamma, gammadash, gammadashdash, alpha, alphadash, v: vjp(
            lambda g: self.binorm(gamma, gammadash, gammadashdash, g, alphadash), alpha)[1](v)[0])
        self.binormgrad_vjp5 = jit(lambda gamma, gammadash, gammadashdash, alpha, alphadash, v: vjp(
            lambda g: self.binorm(gamma, gammadash, gammadashdash, alpha, g), alphadash)[1](v)[0])

    def frame_torsion(self):
        """Exports frame torsion along a curve"""
        gamma = self.curve.gamma()
        d1gamma = self.curve.gammadash()
        d2gamma = self.curve.gammadashdash()
        alpha = self.rotation.alpha(self.curve.quadpoints)
        alphadash = self.rotation.alphadash(self.curve.quadpoints)
        return self.torsion(gamma, d1gamma, d2gamma, alpha, alphadash)

    def frame_binormal_curvature(self):
        gamma = self.curve.gamma()
        d1gamma = self.curve.gammadash()
        d2gamma = self.curve.gammadashdash()
        alpha = self.rotation.alpha(self.curve.quadpoints)
        alphadash = self.rotation.alphadash(self.curve.quadpoints)
        return self.binorm(gamma, d1gamma, d2gamma, alpha, alphadash)

    def rotated_frame(self):
        return rotated_centroid_frame(self.curve.gamma(), self.curve.gammadash(),
                                      self.rotation.alpha(self.curve.quadpoints))

    def rotated_frame_dash(self):
        return rotated_centroid_frame_dash(
            self.curve.gamma(), self.curve.gammadash(), self.curve.gammadashdash(),
            self.rotation.alpha(self.curve.quadpoints), self.rotation.alphadash(self.curve.quadpoints)
        )

    def rotated_frame_dcoeff_vjp(self, v, dn, db, arg=0):
        assert arg in [0, 1, 2, 3]
        g = self.curve.gamma()
        gd = self.curve.gammadash()
        a = self.rotation.alpha(self.curve.quadpoints)
        zero = np.zeros_like(v)
        if arg == 0:
            return rotated_centroid_frame_dcoeff_vjp0(
                g, gd, a, (zero, dn*v, db*v))
        if arg == 1:
            return rotated_centroid_frame_dcoeff_vjp1(
                g, gd, a, (zero, dn*v, db*v))
        if arg == 2:
            return None
        if arg == 3:
            return rotated_centroid_frame_dcoeff_vjp3(
                g, gd, a, (zero, dn*v, db*v))

    def rotated_frame_dash_dcoeff_vjp(self, v, dn, db, arg=0):
        assert arg in [0, 1, 2, 3, 4, 5]
        g = self.curve.gamma()
        gd = self.curve.gammadash()
        gdd = self.curve.gammadashdash()
        a = self.rotation.alpha(self.curve.quadpoints)
        ad = self.rotation.alphadash(self.curve.quadpoints)
        zero = np.zeros_like(v)
        if arg == 0:
            return rotated_centroid_frame_dash_dcoeff_vjp0(
                g, gd, gdd, a, ad, (zero, dn*v, db*v))
        if arg == 1:
            return rotated_centroid_frame_dash_dcoeff_vjp1(
                g, gd, gdd, a, ad, (zero, dn*v, db*v))
        if arg == 2:
            return rotated_centroid_frame_dash_dcoeff_vjp2(
                g, gd, gdd, a, ad, (zero, dn*v, db*v))
        if arg == 3:
            return None
        if arg == 4:
            return rotated_centroid_frame_dash_dcoeff_vjp4(
                g, gd, gdd, a, ad, (zero, dn*v, db*v))
        if arg == 5:
            return rotated_centroid_frame_dash_dcoeff_vjp5(
                g, gd, gdd, a, ad, (zero, dn*v, db*v))

    def dframe_binormal_curvature_by_dcoeff_vjp(self, v):
        gamma = self.curve.gamma()
        d1gamma = self.curve.gammadash()
        d2gamma = self.curve.gammadashdash()
        alpha = self.rotation.alpha(self.curve.quadpoints)
        alphadash = self.rotation.alphadash(self.curve.quadpoints)

        grad0 = self.binormgrad_vjp0(gamma, d1gamma, d2gamma,
                                     alpha, alphadash, v)
        grad1 = self.binormgrad_vjp1(gamma, d1gamma, d2gamma,
                                     alpha, alphadash, v)
        grad2 = self.binormgrad_vjp2(gamma, d1gamma, d2gamma,
                                     alpha, alphadash, v)
        grad4 = self.binormgrad_vjp4(gamma, d1gamma, d2gamma,
                                     alpha, alphadash, v)
        grad5 = self.binormgrad_vjp5(gamma, d1gamma, d2gamma,
                                     alpha, alphadash, v)

        return self.curve.dgamma_by_dcoeff_vjp(grad0) \
            + self.curve.dgammadash_by_dcoeff_vjp(grad1) \
            + self.curve.dgammadashdash_by_dcoeff_vjp(grad2) \
            + self.rotation.dalpha_by_dcoeff_vjp(self.curve.quadpoints, grad4) \
            + self.rotation.dalphadash_by_dcoeff_vjp(self.curve.quadpoints, grad5)

    def dframe_torsion_by_dcoeff_vjp(self, v):
        gamma = self.curve.gamma()
        d1gamma = self.curve.gammadash()
        d2gamma = self.curve.gammadashdash()
        alpha = self.rotation.alpha(self.curve.quadpoints)
        alphadash = self.rotation.alphadash(self.curve.quadpoints)

        grad0 = self.torsiongrad_vjp0(gamma, d1gamma, d2gamma,
                                      alpha, alphadash, v)
        grad1 = self.torsiongrad_vjp1(gamma, d1gamma, d2gamma,
                                      alpha, alphadash, v)
        grad2 = self.torsiongrad_vjp2(gamma, d1gamma, d2gamma,
                                      alpha, alphadash, v)
        grad4 = self.torsiongrad_vjp4(gamma, d1gamma, d2gamma,
                                      alpha, alphadash, v)
        grad5 = self.torsiongrad_vjp5(gamma, d1gamma, d2gamma,
                                      alpha, alphadash, v)

        return self.curve.dgamma_by_dcoeff_vjp(grad0) \
            + self.curve.dgammadash_by_dcoeff_vjp(grad1) \
            + self.curve.dgammadashdash_by_dcoeff_vjp(grad2) \
            + self.rotation.dalpha_by_dcoeff_vjp(self.curve.quadpoints, grad4) \
            + self.rotation.dalphadash_by_dcoeff_vjp(self.curve.quadpoints, grad5)


class FramedCurveSurfaceTangent(FramedCurve):
    r"""
    A frame whose reference normal follows the outward normal of a circular torus, so
    that a winding pack built on it lies flat on a toroidal winding surface.

    The torus has its circular axis of radius ``major_radius`` in the plane
    ``z = midplane_z``; its minor radius does not enter. At each curve point the
    reference normal is the unit vector from the nearest point of that axis circle to
    the curve point, made perpendicular to the tangent and normalized again. The
    reference binormal is :math:`\hat{\textbf{t}} \times \hat{\textbf{n}}`, which lies in the
    tangent plane of the torus. As for the other frames, the rotation angle then turns
    the normal and binormal about the tangent. The frame only needs the curve point,
    so the curve may lie on or near the surface.

    The VJP methods come in two forms. ``rotated_frame_dcoeff_vjp(v, dn, db, arg)`` and
    ``rotated_frame_dash_dcoeff_vjp(v, dn, db, arg)`` have the signature of the other
    frames: they return the VJP of the cotangent ``(0, dn v, db v)`` with respect to
    input number ``arg`` of the frame (or None if the frame does not depend on it).
    ``rotated_frame_dcoeff_vjp3(v0, v1, v2)`` and ``rotated_frame_dash_dcoeff_vjp3(v0, v1, v2)``
    take one cotangent per frame vector and return the derivative with respect to the
    curve and rotation dofs.

    Args:
        curve: the underlying curve.
        major_radius: radius of the axis circle of the torus, in [1e-12, 1e6].
        midplane_z: height of the axis circle, a finite number.
        rotation: optional rotation of the frame about the tangent.
    """

    def __init__(self, curve, major_radius, midplane_z=0.0, rotation=None):
        for name, value in (("major_radius", major_radius), ("midplane_z", midplane_z)):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
                raise ValueError(f"{name} must be a real number; got {value!r}")
        major_radius = float(np.asarray(major_radius, dtype=np.float64))
        midplane_z = float(np.asarray(midplane_z, dtype=np.float64))
        if not 1e-12 <= major_radius <= 1e6:
            raise ValueError(f"major_radius must be finite and lie in [1e-12, 1e6]; got {major_radius!r}")
        if not np.isfinite(midplane_z):
            raise ValueError(f"midplane_z must be finite; got {midplane_z!r}")
        FramedCurve.__init__(self, curve, rotation)
        self.major_radius = major_radius
        self.midplane_z = midplane_z
        R0, z0 = major_radius, midplane_z

        self.torsion = jit(lambda gamma, gammadash, gammadashdash, alpha, alphadash: torsion_pure_surface_tangent(
            gamma, gammadash, gammadashdash, alpha, alphadash, R0, z0))
        self.torsiongrad_vjp = jit(lambda gamma, gammadash, gammadashdash, alpha, alphadash, v: vjp(
            self.torsion, gamma, gammadash, gammadashdash, alpha, alphadash)[1](v))
        self.binorm = jit(lambda gamma, gammadash, gammadashdash, alpha, alphadash: binormal_curvature_pure_surface_tangent(
            gamma, gammadash, gammadashdash, alpha, alphadash, R0, z0))
        self.binormgrad_vjp = jit(lambda gamma, gammadash, gammadashdash, alpha, alphadash, v: vjp(
            self.binorm, gamma, gammadash, gammadashdash, alpha, alphadash)[1](v))

    def _frame_inputs(self):
        return self.curve.gamma(), self.curve.gammadash(), self.rotation.alpha(self.curve.quadpoints)

    def _frame_dash_inputs(self):
        alpha, alphadash = self.rotation.alpha_and_alphadash(self.curve.quadpoints)
        return self.curve.gamma(), self.curve.gammadash(), self.curve.gammadashdash(), alpha, alphadash

    def rotated_frame(self):
        r"""The rotated frame :math:`(\hat{\textbf{t}}, \hat{\textbf{n}}, \hat{\textbf{b}})` at the quadrature points."""
        return rotated_surface_tangent_frame(*self._frame_inputs(), self.major_radius, self.midplane_z)

    def rotated_frame_dash(self):
        """Derivative of the rotated frame with respect to the curve parameter."""
        return rotated_surface_tangent_frame_dash(*self._frame_dash_inputs(), self.major_radius, self.midplane_z)

    def rotated_frame_and_dash(self):
        """The rotated frame and its derivative with respect to the curve parameter."""
        return self.rotated_frame(), self.rotated_frame_dash()

    def rotated_frame_dashdash(self):
        """Second derivative of the rotated frame with respect to the curve parameter."""
        alpha, alphadash, alphadashdash = self.rotation.alpha_derivatives(self.curve.quadpoints)
        return rotated_surface_tangent_frame_dashdash(
            self.curve.gamma(), self.curve.gammadash(), self.curve.gammadashdash(), self.curve.gammadashdashdash(),
            alpha, alphadash, alphadashdash, self.major_radius, self.midplane_z)

    def frame_torsion(self):
        r"""Frame torsion :math:`\hat{\textbf{n}}'(l) \cdot \hat{\textbf{b}}`, with :math:`l` the arc length."""
        return self.torsion(*self._frame_dash_inputs())

    def frame_binormal_curvature(self):
        r"""Frame binormal curvature :math:`\hat{\textbf{t}}'(l) \cdot \hat{\textbf{b}}`, with :math:`l` the arc length."""
        return self.binorm(*self._frame_dash_inputs())

    def _curve_and_rotation_derivative(self, grad_gamma, grad_gammadash, grad_gammadashdash, grad_alpha, grad_alphadash):
        out = self.curve.dgamma_by_dcoeff_vjp(grad_gamma) \
            + self.curve.dgammadash_by_dcoeff_vjp(grad_gammadash) \
            + self.rotation.dalpha_by_dcoeff_vjp(self.curve.quadpoints, grad_alpha)
        if grad_gammadashdash is not None:
            out += self.curve.dgammadashdash_by_dcoeff_vjp(grad_gammadashdash)
        if grad_alphadash is not None:
            out += self.rotation.dalphadash_by_dcoeff_vjp(self.curve.quadpoints, grad_alphadash)
        return out

    def dframe_torsion_by_dcoeff_vjp(self, v):
        """VJP of the frame torsion with respect to the curve and rotation dofs."""
        g0, g1, g2, g4, g5 = self.torsiongrad_vjp(*self._frame_dash_inputs(), v)
        return self._curve_and_rotation_derivative(g0, g1, g2, g4, g5)

    def dframe_binormal_curvature_by_dcoeff_vjp(self, v):
        """VJP of the frame binormal curvature with respect to the curve and rotation dofs."""
        g0, g1, g2, g4, g5 = self.binormgrad_vjp(*self._frame_dash_inputs(), v)
        return self._curve_and_rotation_derivative(g0, g1, g2, g4, g5)

    def rotated_frame_dcoeff_vjp(self, v, dn, db, arg=0):
        """
        VJP of the cotangent ``(0, dn * v, db * v)`` on the rotated frame, with respect to
        frame input ``arg``: 0 gamma, 1 gammadash, 2 gammadashdash (not used: None),
        3 alpha.
        """
        if arg == 2:
            return None
        zero = np.zeros_like(v)
        vjps = rotated_surface_tangent_frame_dcoeff_vjp(
            *self._frame_inputs(), self.major_radius, self.midplane_z, (zero, dn*v, db*v))
        return vjps[{0: 0, 1: 1, 3: 2}[arg]]

    def rotated_frame_dash_dcoeff_vjp(self, v, dn, db, arg=0):
        """
        VJP of the cotangent ``(0, dn * v, db * v)`` on the frame derivative, with respect
        to input ``arg``: 0 gamma, 1 gammadash, 2 gammadashdash, 3 gammadashdashdash
        (not used: None), 4 alpha, 5 alphadash.
        """
        if arg == 3:
            return None
        zero = np.zeros_like(v)
        vjps = rotated_surface_tangent_frame_dash_dcoeff_vjp(
            *self._frame_dash_inputs(), self.major_radius, self.midplane_z, (zero, dn*v, db*v))
        return vjps[{0: 0, 1: 1, 2: 2, 4: 3, 5: 4}[arg]]

    def rotated_frame_dcoeff_vjp3(self, v0, v1, v2):
        """Derivative of ``sum(v0 t + v1 n + v2 b)`` with respect to the curve and rotation dofs."""
        g0, g1, g3 = rotated_surface_tangent_frame_dcoeff_vjp(
            *self._frame_inputs(), self.major_radius, self.midplane_z, (v0, v1, v2))
        return self._curve_and_rotation_derivative(g0, g1, None, g3, None)

    def rotated_frame_dash_dcoeff_vjp3(self, v0, v1, v2):
        """Derivative of ``sum(v0 t' + v1 n' + v2 b')`` with respect to the curve and rotation dofs."""
        g0, g1, g2, g4, g5 = rotated_surface_tangent_frame_dash_dcoeff_vjp(
            *self._frame_dash_inputs(), self.major_radius, self.midplane_z, (v0, v1, v2))
        return self._curve_and_rotation_derivative(g0, g1, g2, g4, g5)


class FrameRotation(Optimizable):

    def __init__(self, quadpoints, order, scale=1., dofs=None):
        """
        Defines the rotation angle with respect to a reference orthonormal 
        frame (either frenet or centroid). For example, can be used to 
        define the rotation of a multifilament pack; alpha in Figure 1 of
        Singh et al, "Optimization of finite-build stellarator coils",
        Journal of Plasma Physics 86 (2020),
        doi:10.1017/S0022377820000756
        """
        self.order = order
        if dofs is None:
            super().__init__(x0=np.zeros((2*order+1, )))
        else:
            super().__init__(dofs=dofs)
        self.quadpoints = quadpoints
        self.scale = scale
        self.jac = rotation_dcoeff(quadpoints, order)
        self.jacdash = rotationdash_dcoeff(quadpoints, order)
        self.jax_alpha = jit(lambda dofs, points: jaxrotation_pure(dofs, points, self.order))
        self.jax_alphadash = jit(lambda dofs, points: jaxrotationdash_pure(dofs, points, self.order))
        self.jax_alphadashdash = jit(lambda dofs, points: jaxrotationdashdash_pure(dofs, points, self.order))

    def alpha(self, quadpoints):
        return self.scale * self.jax_alpha(self._dofs.full_x, quadpoints)

    def alphadash(self, quadpoints):
        return self.scale * self.jax_alphadash(self._dofs.full_x, quadpoints)

    def alphadashdash(self, quadpoints):
        """Second derivative of the angle with respect to the curve parameter."""
        return self.scale * self.jax_alphadashdash(self._dofs.full_x, quadpoints)

    def alpha_and_alphadash(self, quadpoints):
        """The angle and its first derivative with respect to the curve parameter."""
        return self.alpha(quadpoints), self.alphadash(quadpoints)

    def alpha_derivatives(self, quadpoints):
        """The angle and its first and second derivatives with respect to the curve parameter."""
        return self.alpha(quadpoints), self.alphadash(quadpoints), self.alphadashdash(quadpoints)

    def dalpha_by_dcoeff_vjp(self, quadpoints, v):
        return Derivative({self: self.scale * sopp.vjp(v, self.jac)})

    def dalphadash_by_dcoeff_vjp(self, quadpoints, v):
        return Derivative({self: self.scale * sopp.vjp(v, self.jacdash)})


class ZeroRotation(Optimizable):

    def __init__(self, quadpoints):
        """
        Dummy class that just returns zero for the rotation angle. Equivalent to using

        .. code-block:: python

            rot = FrameRotation(...)
            rot.fix_all()

        """
        super().__init__()
        self.quadpoints = quadpoints
        self.zero = np.zeros((quadpoints.size, ))

    def alpha(self, quadpoints):
        return self.zero

    def alphadash(self, quadpoints):
        return self.zero

    def alphadashdash(self, quadpoints):
        return self.zero

    def alpha_and_alphadash(self, quadpoints):
        return self.zero, self.zero

    def alpha_derivatives(self, quadpoints):
        return self.zero, self.zero, self.zero

    def dalpha_by_dcoeff_vjp(self, quadpoints, v):
        return Derivative({})

    def dalphadash_by_dcoeff_vjp(self, quadpoints, v):
        return Derivative({})


@jit
def rotated_centroid_frame(gamma, gammadash, alpha):
    t = gammadash
    t *= 1./jnp.linalg.norm(gammadash, axis=1)[:, None]
    R = jnp.mean(gamma, axis=0)  # centroid
    delta = gamma - R[None, :]
    n = delta - jnp.sum(delta * t, axis=1)[:, None] * t
    n *= 1./jnp.linalg.norm(n, axis=1)[:, None]
    b = jnp.cross(t, n, axis=1)

    # now rotate the frame by alpha
    nn = jnp.cos(alpha)[:, None] * n - jnp.sin(alpha)[:, None] * b
    bb = jnp.sin(alpha)[:, None] * n + jnp.cos(alpha)[:, None] * b
    return t, nn, bb


rotated_centroid_frame_dash = jit(
    lambda gamma, gammadash, gammadashdash, alpha, alphadash: jvp(rotated_centroid_frame,
                                                                  (gamma, gammadash, alpha),
                                                                  (gammadash, gammadashdash, alphadash))[1])

rotated_centroid_frame_dcoeff_vjp0 = jit(
    lambda gamma, gammadash, alpha, v: vjp(
        lambda g: rotated_centroid_frame(g, gammadash, alpha), gamma)[1](v)[0])

rotated_centroid_frame_dcoeff_vjp1 = jit(
    lambda gamma, gammadash, alpha, v: vjp(
        lambda gd: rotated_centroid_frame(gamma, gd, alpha), gammadash)[1](v)[0])

rotated_centroid_frame_dcoeff_vjp3 = jit(
    lambda gamma, gammadash, alpha, v: vjp(
        lambda a: rotated_centroid_frame(gamma, gammadash, a), alpha)[1](v)[0])

rotated_centroid_frame_dash_dcoeff_vjp0 = jit(
    lambda gamma, gammadash, gammadashdash, alpha, alphadash, v: vjp(
        lambda g: rotated_centroid_frame_dash(g, gammadash, gammadashdash, alpha, alphadash), gamma)[1](v)[0])

rotated_centroid_frame_dash_dcoeff_vjp1 = jit(
    lambda gamma, gammadash, gammadashdash, alpha, alphadash, v: vjp(
        lambda gd: rotated_centroid_frame_dash(gamma, gd, gammadashdash, alpha, alphadash), gammadash)[1](v)[0])

rotated_centroid_frame_dash_dcoeff_vjp2 = jit(
    lambda gamma, gammadash, gammadashdash, alpha, alphadash, v: vjp(
        lambda gdd: rotated_centroid_frame_dash(gamma, gammadash, gdd, alpha, alphadash), gammadashdash)[1](v)[0])

rotated_centroid_frame_dash_dcoeff_vjp4 = jit(
    lambda gamma, gammadash, gammadashdash, alpha, alphadash, v: vjp(
        lambda a: rotated_centroid_frame_dash(gamma, gammadash, gammadashdash, a, alphadash), alpha)[1](v)[0])

rotated_centroid_frame_dash_dcoeff_vjp5 = jit(
    lambda gamma, gammadash, gammadashdash, alpha, alphadash, v: vjp(
        lambda ad: rotated_centroid_frame_dash(gamma, gammadash, gammadashdash, alpha, ad), alphadash)[1](v)[0])


def surface_tangent_normal_direction(gamma, R0, z0):
    """
    Outward unit normal of a circular torus with axis circle of radius ``R0`` at height
    ``z0``: at each point of ``gamma`` (shape ``(N, 3)``), the unit vector from the nearest
    point of the axis circle. It does not depend on the minor radius of the torus.
    """
    rho = jnp.sqrt(gamma[:, 0]**2 + gamma[:, 1]**2)
    axis = jnp.stack([R0 * gamma[:, 0] / rho, R0 * gamma[:, 1] / rho,
                      z0 * jnp.ones_like(rho)], axis=1)
    delta = gamma - axis
    return delta * (1./jnp.linalg.norm(delta, axis=1)[:, None])


@jit
def rotated_surface_tangent_frame(gamma, gammadash, alpha, R0, z0):
    """
    Frame ``(t, n, b)`` whose reference normal is the torus normal made perpendicular to
    the tangent, rotated about the tangent by ``alpha``.
    """
    t = gammadash
    t *= 1./jnp.linalg.norm(gammadash, axis=1)[:, None]
    surface_normal = surface_tangent_normal_direction(gamma, R0, z0)
    n = surface_normal - jnp.sum(surface_normal * t, axis=1)[:, None] * t
    n *= 1./jnp.linalg.norm(n, axis=1)[:, None]
    b = jnp.cross(t, n, axis=1)

    nn = jnp.cos(alpha)[:, None] * n - jnp.sin(alpha)[:, None] * b
    bb = jnp.sin(alpha)[:, None] * n + jnp.cos(alpha)[:, None] * b
    return t, nn, bb


# Derivatives along the curve are forward-mode pushforwards: every input advances by its
# own derivative with respect to the curve parameter. R0 and z0 are constants.
rotated_surface_tangent_frame_dash = jit(
    lambda gamma, gammadash, gammadashdash, alpha, alphadash, R0, z0: jvp(
        lambda g, gd, a: rotated_surface_tangent_frame(g, gd, a, R0, z0),
        (gamma, gammadash, alpha),
        (gammadash, gammadashdash, alphadash))[1])

rotated_surface_tangent_frame_dashdash = jit(
    lambda gamma, gammadash, gammadashdash, gammadashdashdash, alpha, alphadash, alphadashdash, R0, z0: jvp(
        lambda g, gd, gdd, a, ad: rotated_surface_tangent_frame_dash(g, gd, gdd, a, ad, R0, z0),
        (gamma, gammadash, gammadashdash, alpha, alphadash),
        (gammadash, gammadashdash, gammadashdashdash, alphadash, alphadashdash))[1])

rotated_surface_tangent_frame_dcoeff_vjp = jit(
    lambda gamma, gammadash, alpha, R0, z0, v: vjp(
        lambda g, gd, a: rotated_surface_tangent_frame(g, gd, a, R0, z0),
        gamma, gammadash, alpha)[1](v))

rotated_surface_tangent_frame_dash_dcoeff_vjp = jit(
    lambda gamma, gammadash, gammadashdash, alpha, alphadash, R0, z0, v: vjp(
        lambda g, gd, gdd, a, ad: rotated_surface_tangent_frame_dash(g, gd, gdd, a, ad, R0, z0),
        gamma, gammadash, gammadashdash, alpha, alphadash)[1](v))


@jit
def rotated_frenet_frame(gamma, gammadash, gammadashdash, alpha):
    """Frenet frame of a curve rotated by a angle that varies along the coil path"""

    N = gamma.shape[0]
    t, n, b = (np.zeros((N, 3)), np.zeros((N, 3)), np.zeros((N, 3)))
    t = gammadash
    t *= 1./jnp.linalg.norm(gammadash, axis=1)[:, None]

    tdash = (1./jnp.linalg.norm(gammadash, axis=1)[:, None])**2 * (jnp.linalg.norm(gammadash, axis=1)[:, None] * gammadashdash
                                                                   - (inner(gammadash, gammadashdash)/jnp.linalg.norm(gammadash, axis=1))[:, None] * gammadash)

    n = tdash
    n *= 1/jnp.linalg.norm(tdash, axis=1)[:, None]
    b = jnp.cross(t, n, axis=1)
    # now rotate the frame by alpha
    nn = jnp.cos(alpha)[:, None] * n - jnp.sin(alpha)[:, None] * b
    bb = jnp.sin(alpha)[:, None] * n + jnp.cos(alpha)[:, None] * b

    return t, nn, bb


rotated_frenet_frame_dash = jit(
    lambda gamma, gammadash, gammadashdash, gammadashdashdash, alpha, alphadash: jvp(rotated_frenet_frame,
                                                                                     (gamma, gammadash,
                                                                                      gammadashdash, alpha),
                                                                                     (gammadash, gammadashdash, gammadashdashdash, alphadash))[1])

rotated_frenet_frame_dcoeff_vjp0 = jit(
    lambda gamma, gammadash, gammadashdash, alpha, v: vjp(
        lambda g: rotated_frenet_frame(g, gammadash, gammadashdash, alpha), gamma)[1](v)[0])

rotated_frenet_frame_dcoeff_vjp1 = jit(
    lambda gamma, gammadash, gammadashdash, alpha, v: vjp(
        lambda gd: rotated_frenet_frame(gamma, gd, gammadashdash, alpha), gammadash)[1](v)[0])

rotated_frenet_frame_dcoeff_vjp2 = jit(
    lambda gamma, gammadash, gammadashdash, alpha, v: vjp(
        lambda gdd: rotated_frenet_frame(gamma, gammadash, gdd, alpha), gammadashdash)[1](v)[0])

rotated_frenet_frame_dcoeff_vjp3 = jit(
    lambda gamma, gammadash, gammadashdash, alpha, v: vjp(
        lambda a: rotated_frenet_frame(gamma, gammadash, gammadashdash, a), alpha)[1](v)[0])

rotated_frenet_frame_dash_dcoeff_vjp0 = jit(
    lambda gamma, gammadash, gammadashdash, gammadashdashdash, alpha, alphadash, v: vjp(
        lambda g: rotated_frenet_frame_dash(g, gammadash, gammadashdash, gammadashdashdash, alpha, alphadash), gamma)[1](v)[0])

rotated_frenet_frame_dash_dcoeff_vjp1 = jit(
    lambda gamma, gammadash, gammadashdash, gammadashdashdash, alpha, alphadash, v: vjp(
        lambda gd: rotated_frenet_frame_dash(gamma, gd, gammadashdash, gammadashdashdash, alpha, alphadash), gammadash)[1](v)[0])

rotated_frenet_frame_dash_dcoeff_vjp2 = jit(
    lambda gamma, gammadash, gammadashdash, gammadashdashdash, alpha, alphadash, v: vjp(
        lambda gdd: rotated_frenet_frame_dash(gamma, gammadash, gdd, gammadashdashdash, alpha, alphadash), gammadashdash)[1](v)[0])

rotated_frenet_frame_dash_dcoeff_vjp3 = jit(
    lambda gamma, gammadash, gammadashdash, gammadashdashdash, alpha, alphadash, v: vjp(
        lambda gddd: rotated_frenet_frame_dash(gamma, gammadash, gammadashdash, gddd, alpha, alphadash), gammadashdashdash)[1](v)[0])

rotated_frenet_frame_dash_dcoeff_vjp4 = jit(
    lambda gamma, gammadash, gammadashdash, gammadashdashdash, alpha, alphadash, v: vjp(
        lambda a: rotated_frenet_frame_dash(gamma, gammadash, gammadashdash, gammadashdashdash, a, alphadash), alpha)[1](v)[0])

rotated_frenet_frame_dash_dcoeff_vjp5 = jit(
    lambda gamma, gammadash, gammadashdash, gammadashdashdash, alpha, alphadash, v: vjp(
        lambda ad: rotated_frenet_frame_dash(gamma, gammadash, gammadashdash, gammadashdashdash, alpha, ad), alphadash)[1](v)[0])


def jaxrotation_pure(dofs, points, order):
    rotation = jnp.zeros((len(points), ))
    rotation += dofs[0]
    for j in range(1, order+1):
        rotation += dofs[2*j-1] * jnp.sin(2*np.pi*j*points)
        rotation += dofs[2*j] * jnp.cos(2*np.pi*j*points)
    return rotation


def jaxrotationdash_pure(dofs, points, order):
    rotation = jnp.zeros((len(points), ))
    for j in range(1, order+1):
        rotation += dofs[2*j-1] * 2*np.pi*j*jnp.cos(2*np.pi*j*points)
        rotation -= dofs[2*j] * 2*np.pi*j*jnp.sin(2*np.pi*j*points)
    return rotation


def jaxrotationdashdash_pure(dofs, points, order):
    """Second derivative of the Fourier rotation angle with respect to the curve parameter."""
    rotation = jnp.zeros((len(points), ))
    for j in range(1, order+1):
        rotation -= dofs[2*j-1] * (2*np.pi*j)**2*jnp.sin(2*np.pi*j*points)
        rotation -= dofs[2*j] * (2*np.pi*j)**2*jnp.cos(2*np.pi*j*points)
    return rotation


def rotation_dcoeff(points, order):
    jac = np.zeros((len(points), 2*order+1))
    jac[:, 0] = 1
    for j in range(1, order+1):
        jac[:, 2*j-1] = np.sin(2*np.pi*j*points)
        jac[:, 2*j+0] = np.cos(2*np.pi*j*points)
    return jac


def rotationdash_dcoeff(points, order):
    jac = np.zeros((len(points), 2*order+1))
    for j in range(1, order+1):
        jac[:, 2*j-1] = +2*np.pi*j*np.cos(2*np.pi*j*points)
        jac[:, 2*j+0] = -2*np.pi*j*np.sin(2*np.pi*j*points)
    return jac


def inner(a, b):
    """Inner product for arrays of shape (N, 3)"""
    return np.sum(a*b, axis=1)


def torsion_pure_frenet(gamma, gammadash, gammadashdash, gammadashdashdash,
                        alpha, alphadash):
    """Torsion function for export/evaulate coil sets"""

    _, _, b = rotated_frenet_frame(gamma, gammadash, gammadashdash, alpha)
    _, ndash, _ = rotated_frenet_frame_dash(
        gamma, gammadash, gammadashdash, gammadashdashdash, alpha, alphadash)

    ndash *= 1/jnp.linalg.norm(gammadash, axis=1)[:, None]
    return inner(ndash, b)


def binormal_curvature_pure_frenet(gamma, gammadash, gammadashdash, gammadashdashdash,
                                   alpha, alphadash):
    """Binormal curvature function for export/evaulate coil sets."""

    _, _, b = rotated_frenet_frame(gamma, gammadash, gammadashdash, alpha)
    tdash, _, _ = rotated_frenet_frame_dash(
        gamma, gammadash, gammadashdash, gammadashdashdash, alpha, alphadash)

    tdash *= 1/jnp.linalg.norm(gammadash, axis=1)[:, None]
    return inner(tdash, b)


def torsion_pure_centroid(gamma, gammadash, gammadashdash,
                          alpha, alphadash):
    """Torsion function for export/evaulate coil sets"""

    _, _, b = rotated_centroid_frame(gamma, gammadash, alpha)
    _, ndash, _ = rotated_centroid_frame_dash(
        gamma, gammadash, gammadashdash, alpha, alphadash)

    ndash *= 1/jnp.linalg.norm(gammadash, axis=1)[:, None]
    return inner(ndash, b)


def binormal_curvature_pure_centroid(gamma, gammadash, gammadashdash,
                                     alpha, alphadash):
    """Binormal curvature function for export/evaulate coil sets."""

    _, _, b = rotated_centroid_frame(gamma, gammadash, alpha)
    tdash, _, _ = rotated_centroid_frame_dash(
        gamma, gammadash, gammadashdash, alpha, alphadash)

    tdash *= 1/jnp.linalg.norm(gammadash, axis=1)[:, None]
    return inner(tdash, b)


def torsion_pure_surface_tangent(gamma, gammadash, gammadashdash,
                                 alpha, alphadash, R0, z0):
    _, _, b = rotated_surface_tangent_frame(gamma, gammadash, alpha, R0, z0)
    _, ndash, _ = rotated_surface_tangent_frame_dash(
        gamma, gammadash, gammadashdash, alpha, alphadash, R0, z0)

    ndash *= 1/jnp.linalg.norm(gammadash, axis=1)[:, None]
    return inner(ndash, b)


def binormal_curvature_pure_surface_tangent(gamma, gammadash, gammadashdash,
                                            alpha, alphadash, R0, z0):
    _, _, b = rotated_surface_tangent_frame(gamma, gammadash, alpha, R0, z0)
    tdash, _, _ = rotated_surface_tangent_frame_dash(
        gamma, gammadash, gammadashdash, alpha, alphadash, R0, z0)

    tdash *= 1/jnp.linalg.norm(gammadash, axis=1)[:, None]
    return inner(tdash, b)
