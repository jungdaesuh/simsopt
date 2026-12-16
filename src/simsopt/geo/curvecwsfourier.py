"""
A coil that lies on a coil winding surface, described by the surface angles of its
points as Fourier series in the curve parameter.
"""
import numpy as np
from jax import vjp, jacfwd, jvp
import jax.numpy as jnp

import simsoptpp as sopp
from .._core.derivative import Derivative
from .curve import Curve
from .surfacerzfourier import SurfaceRZFourier

from .jit import jit

__all__ = ['CurveCWSFourierCPP']

# Range of the number of quadrature points accepted by CurveCWSFourierCPP.
_QUADPOINT_COUNT_RANGE = (8, 4096)


def gamma_2d(cdofs, qpts, order, G:int=0, H:int=0):
    """
    Surface angles ``(phi, theta)`` of the curve, in units of one full turn, at the
    curve parameters ``qpts`` in [0, 1).

    ``cdofs`` holds the cosine and sine coefficients ``phic(0..order)``,
    ``phis(1..order)``, ``thetac(0..order)`` and ``thetas(1..order)``. The secular
    terms ``H * t`` and ``G * t`` make the curve wind ``H`` times toroidally and ``G``
    times poloidally.

    Returns:
        array of shape ``(len(qpts), 2)`` with columns ``phi`` and ``theta``.
    """
    phic = cdofs[:order+1]
    phis = cdofs[order+1:2*order+1]
    thetac   = cdofs[2*order+1:3*order+2]
    thetas   = cdofs[3*order+2:]

    theta = jnp.zeros((qpts.size,))
    phi = jnp.zeros((qpts.size,))

    ll = qpts*2.0*jnp.pi
    for ii in range(order+1):
        theta = theta + thetac[ii] * jnp.cos(ii*ll)
        phi   = phi   + phic[ii]   * jnp.cos(ii*ll)

    for ii in range(order):
        theta = theta + thetas[ii] * jnp.sin((ii+1)*ll)
        phi   = phi   + phis[ii]   * jnp.sin((ii+1)*ll)

    theta = theta + G * qpts
    phi = phi + H * qpts

    out = jnp.zeros((qpts.size, 2))
    out = out.at[:,0].set(phi)
    out = out.at[:,1].set(theta)

    return out

def surfrz_gamma_lin_jax(quadpoints_phi, quadpoints_theta, mpol, ntor, surf_dofs, nfp, stellsym):
    """
    Points of a ``SurfaceRZFourier`` with dofs ``surf_dofs`` at paired angles
    ``(quadpoints_phi[i], quadpoints_theta[i])``, in units of one full turn, written
    in jax so that it can be differentiated with respect to the angles and the dofs.
    The dof order is the one of ``SurfaceRZFourier``: rc, then rs and zc if not
    stellarator symmetric, then zs.

    Returns:
        Cartesian points in metres, shape ``(len(quadpoints_phi), 3)``.
    """
    npts = quadpoints_phi.size
    theta = quadpoints_theta * 2.0 * jnp.pi
    phi = quadpoints_phi * 2.0 * jnp.pi
    num_cos_modes = ntor + 1 + mpol * (2 * ntor + 1)
    num_sin_modes = num_cos_modes - 1
    rs_offset = num_cos_modes
    zc_offset = num_cos_modes + num_sin_modes
    zs_offset = num_cos_modes if stellsym else zc_offset + num_cos_modes

    r = jnp.zeros((npts,))
    z = jnp.zeros((npts,))
    cos_counter = 0
    sin_counter = 0
    for mm in range(mpol + 1):
        for nn in range(-ntor, ntor + 1):
            if mm == 0 and nn < 0:
                continue
            angle = mm * theta - nn * nfp * phi
            sin_angle = jnp.sin(angle)
            cos_angle = jnp.cos(angle)
            r = r + surf_dofs[cos_counter] * cos_angle
            if not stellsym:
                z = z + surf_dofs[zc_offset + cos_counter] * cos_angle
            if not (mm == 0 and nn <= 0):
                if not stellsym:
                    r = r + surf_dofs[rs_offset + sin_counter] * sin_angle
                z = z + surf_dofs[zs_offset + sin_counter] * sin_angle
                sin_counter += 1
            cos_counter += 1

    gamma = jnp.zeros((npts, 3))
    gamma = gamma.at[:, 0].set(r * jnp.cos(phi))
    gamma = gamma.at[:, 1].set(r * jnp.sin(phi))
    gamma = gamma.at[:, 2].set(z)
    return gamma


def gamma_curve_on_surfrz_surface(curve_dofs, qpts, order, G, H, surf_dofs, mpol, ntor, nfp, stellsym):
    """Map curve angles in turns to Cartesian points in metres, shape ``(len(qpts), 3)``."""
    gamma2d = gamma_2d(curve_dofs, qpts, order, G, H)
    return surfrz_gamma_lin_jax(
        gamma2d[:, 0], gamma2d[:, 1], mpol, ntor, surf_dofs, nfp, stellsym
    )


class CurveCWSFourierCPP( Curve, sopp.Curve ):
    r"""
    A curve on a coil winding surface. The curve parameter :math:`t \in [0, 1)` maps to
    surface angles

    .. math::
        \phi(t) = \sum_{m=0}^{\text{order}} \phi_{c,m} \cos(2\pi m t)
                  + \sum_{m=1}^{\text{order}} \phi_{s,m} \sin(2\pi m t) + H t,

    and likewise for :math:`\theta(t)` with :math:`G t`, and the curve is the winding
    surface evaluated at those angles. The dofs are the Fourier coefficients of the
    two angles; the winding surface is a dependency, so derivatives with respect to
    its dofs are returned as well.

    In the method shapes below, ``N`` is the number of curve quadrature
    points, ``C = 4 * order + 2`` counts the curve coefficients in turns,
    and ``S = len(surf.get_dofs())`` counts the surface coefficients in metres.
    Both counts include fixed coefficients. The curve coefficient order is
    ``phic``, ``phis``, ``thetac``, ``thetas``, omitting the two sine constants.
    Each dash denotes a derivative with respect to the dimensionless
    parameter ``t``, so it leaves the physical units unchanged.
    A vector-Jacobian product contracts the point and coordinate axes
    against weights ``v`` and preserves the coefficient axis.

    Args:
        quadpoints: number of quadrature points, or a 1-D array of curve parameters in
            [0, 1). The count must lie in [8, 4096].
        order: highest Fourier mode of the angles, a non-negative int.
        surf: the coil winding surface, a ``SurfaceRZFourier``.
        G: poloidal winding number, an int.
        H: toroidal winding number, an int.
    """
    def __init__(self, quadpoints, order, surf, G=0, H=0, **kwargs):
        quadpoints = _require_quadpoints(quadpoints)
        for name, value in (("order", order), ("G", G), ("H", H)):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                raise ValueError(f"{name} must be an int; got {value!r}")
        if order < 0:
            raise ValueError(f"order must be non-negative; got {order!r}")
        if not isinstance(surf, SurfaceRZFourier):
            raise ValueError(f"surf must be a SurfaceRZFourier; got {type(surf).__name__}")
        order, G, H = int(order), int(G), int(H)
        self.order = order
        self.G = G
        self.H = H

        self.modes = [np.zeros((order+1,)), np.zeros((order,)), np.zeros((order+1,)), np.zeros((order,))]

        self.surf = surf

        sopp.Curve.__init__(self, quadpoints)
        Curve.__init__(self, x0=self.get_dofs(), depends_on=[surf], names=self._make_names(), external_dof_setter=CurveCWSFourierCPP.set_dofs_impl, **kwargs)

        self.numquadpoints = self.quadpoints.size

        points = jnp.asarray(self.quadpoints)

        self.gamma_2d_pure = jit(lambda cdofs, qpts: gamma_2d(cdofs, qpts, self.order, self.G, self.H))
        self.gamma_2d_jax = jit(lambda cdofs: self.gamma_2d_pure(cdofs, self.quadpoints))
        self.dgamma_2d_by_dcoeff_jax = jit(lambda cdofs: jacfwd(self.gamma_2d_jax)(cdofs))
        self.dgamma_2d_by_dcoeff_vjp = jit(lambda cdofs, v: vjp(self.gamma_2d_jax, cdofs)[1](v)[0])

        self.gamma_pure = jit(
            lambda cdofs, sdofs, qpts: gamma_curve_on_surfrz_surface(
                cdofs,
                qpts,
                self.order,
                self.G,
                self.H,
                sdofs,
                self.surf.mpol,
                self.surf.ntor,
                self.surf.nfp,
                self.surf.stellsym,
            )
        )
        self.gamma_jax = jit(lambda cdofs, sdofs: self.gamma_pure(cdofs, sdofs, points))
        self.gamma_impl_jax = jit(lambda cdofs, sdofs, qpts: self.gamma_pure(cdofs, sdofs, qpts))
        self.dgamma_by_dcoeff_jax = jit(
            lambda cdofs, sdofs: jacfwd(lambda dofs: self.gamma_jax(dofs, sdofs))(cdofs)
        )
        self.dgamma_by_dsurf_jax = jit(
            lambda cdofs, sdofs: jacfwd(lambda dofs: self.gamma_jax(cdofs, dofs))(sdofs)
        )
        self.dgamma_by_dcoeff_vjp_jax = jit(
            lambda cdofs, sdofs, v: vjp(lambda dofs: self.gamma_jax(dofs, sdofs), cdofs)[1](v)[0]
        )
        self.dgamma_by_dsurf_vjp_jax = jit(
            lambda cdofs, sdofs, v: vjp(lambda dofs: self.gamma_jax(cdofs, dofs), sdofs)[1](v)[0]
        )

        self.gammadash_2d_pure = jit(lambda cdofs, q: jvp(lambda qpts: self.gamma_2d_pure(cdofs, qpts), (q,), (jnp.ones_like(q),))[1])
        self.gammadash_2d_jax = jit(lambda cdofs: self.gammadash_2d_pure(cdofs, self.quadpoints))
        self.dgammadash_2d_by_dcoeff_jax = jit(lambda cdofs: jacfwd(self.gammadash_2d_jax)(cdofs))
        self.dgammadash_2d_by_dcoeff_vjp = jit(lambda cdofs, v: vjp(self.gammadash_2d_jax, cdofs)[1](v)[0])

        self.gammadash_pure = jit(
            lambda cdofs, sdofs, qpts: jvp(
                lambda points: self.gamma_pure(cdofs, sdofs, points),
                (qpts,),
                (jnp.ones_like(qpts),),
            )[1]
        )
        self.gammadash_jax = jit(lambda cdofs, sdofs: self.gammadash_pure(cdofs, sdofs, points))
        self.dgammadash_by_dcoeff_jax = jit(
            lambda cdofs, sdofs: jacfwd(lambda dofs: self.gammadash_jax(dofs, sdofs))(cdofs)
        )
        self.dgammadash_by_dsurf_jax = jit(
            lambda cdofs, sdofs: jacfwd(lambda dofs: self.gammadash_jax(cdofs, dofs))(sdofs)
        )
        self.dgammadash_by_dcoeff_vjp_jax = jit(
            lambda cdofs, sdofs, v: vjp(lambda dofs: self.gammadash_jax(dofs, sdofs), cdofs)[1](v)[0]
        )
        self.dgammadash_by_dsurf_vjp_jax = jit(
            lambda cdofs, sdofs, v: vjp(lambda dofs: self.gammadash_jax(cdofs, dofs), sdofs)[1](v)[0]
        )

        self.gammadashdash_2d_pure = jit(lambda cdofs, q: jvp(lambda qpts: self.gammadash_2d_pure(cdofs, qpts), (q,), (jnp.ones_like(q),))[1])
        self.gammadashdash_2d_jax = jit(lambda cdofs: self.gammadashdash_2d_pure(cdofs, self.quadpoints))
        self.dgammadashdash_2d_by_dcoeff_jax = jit(lambda cdofs: jacfwd(self.gammadashdash_2d_jax)(cdofs))
        self.dgammadashdash_2d_by_dcoeff_vjp = jit(lambda cdofs, v: vjp(self.gammadashdash_2d_jax, cdofs)[1](v)[0])
        self.gammadashdash_pure = jit(
            lambda cdofs, sdofs, qpts: jvp(
                lambda points: self.gammadash_pure(cdofs, sdofs, points),
                (qpts,),
                (jnp.ones_like(qpts),),
            )[1]
        )
        self.gammadashdash_jax = jit(lambda cdofs, sdofs: self.gammadashdash_pure(cdofs, sdofs, points))
        self.dgammadashdash_by_dcoeff_jax = jit(
            lambda cdofs, sdofs: jacfwd(lambda dofs: self.gammadashdash_jax(dofs, sdofs))(cdofs)
        )
        self.dgammadashdash_by_dsurf_jax = jit(
            lambda cdofs, sdofs: jacfwd(lambda dofs: self.gammadashdash_jax(cdofs, dofs))(sdofs)
        )
        self.dgammadashdash_by_dcoeff_vjp_jax = jit(
            lambda cdofs, sdofs, v: vjp(lambda dofs: self.gammadashdash_jax(dofs, sdofs), cdofs)[1](v)[0]
        )
        self.dgammadashdash_by_dsurf_vjp_jax = jit(
            lambda cdofs, sdofs, v: vjp(lambda dofs: self.gammadashdash_jax(cdofs, dofs), sdofs)[1](v)[0]
        )

        self.gammadashdashdash_pure = jit(
            lambda cdofs, sdofs, qpts: jvp(
                lambda pts: self.gammadashdash_pure(cdofs, sdofs, pts),
                (qpts,),
                (jnp.ones_like(qpts),),
            )[1]
        )
        self.gammadashdashdash_jax = jit(lambda cdofs, sdofs: self.gammadashdashdash_pure(cdofs, sdofs, points))
        self.dgammadashdashdash_by_dcoeff_jax = jit(
            lambda cdofs, sdofs: jacfwd(lambda dofs: self.gammadashdashdash_jax(dofs, sdofs))(cdofs)
        )
        self.dgammadashdashdash_by_dcoeff_vjp_jax = jit(
            lambda cdofs, sdofs, v: vjp(lambda dofs: self.gammadashdashdash_jax(dofs, sdofs), cdofs)[1](v)[0]
        )
        self.dgammadashdashdash_by_dsurf_vjp_jax = jit(
            lambda cdofs, sdofs, v: vjp(lambda dofs: self.gammadashdashdash_jax(cdofs, dofs), sdofs)[1](v)[0]
        )


    def set_dofs(self, dofs):
        """Set all ``C`` curve coefficients from a vector of shape ``(C,)`` in turns.

        This setter requires all curve coefficients to be free. If some are
        fixed, assign the free coefficients in turns to ``local_x`` instead.
        """
        self.local_x = dofs
        sopp.Curve.set_dofs(self, dofs)

    def num_dofs(self):
        """Return the number ``C`` of Fourier coefficients of the two angles."""
        return 2*(self.order+1) + 2*self.order

    def get_dofs(self):
        """Return all curve coefficients in turns as a vector of shape ``(C,)``."""
        return np.concatenate(self.modes)

    def set_dofs_impl(self, dofs):
        """Split ``dofs``, shape ``(C,)`` in turns, into the four Fourier blocks."""
        self.modes[0] = dofs[0:self.order+1]
        self.modes[1] = dofs[self.order+1:2*self.order+1]
        self.modes[2] = dofs[2*self.order+1:3*self.order+2]
        self.modes[3] = dofs[3*self.order+2:4*self.order+2]

    def _make_names(self):
        dofs_name = []
        for mode in ['phic', 'phis', 'thetac', 'thetas']:
            for ii in range(self.order+1):
                if mode=='phis' and ii==0:
                    continue

                if mode=='thetas' and ii==0:
                    continue

                dofs_name.append(f'{mode}({ii})')

        return dofs_name

    def gamma_2d(self):
        """Return toroidal and poloidal angles ``(phi, theta)`` in turns, shape ``(N, 2)``."""
        cdofs = self.get_dofs()
        return self.gamma_2d_jax(cdofs)

    def gamma_2d_impl(self, g2, quadpoints):
        """Fill ``g2`` of shape ``(len(quadpoints), 2)`` with ``(phi, theta)`` in turns."""
        cdofs = self.get_dofs()
        g2[:,:] =  self.gamma_2d_pure(cdofs, quadpoints)

    def gamma(self):
        """Return Cartesian points in metres, shape ``(N, 3)``, in ``(x, y, z)`` order."""
        return np.asarray(self.gamma_jax(self.get_dofs(), self.surf.get_dofs()))

    def gamma_impl(self, gamma, quadpoints):
        """Fill ``gamma`` of shape ``(len(quadpoints), 3)`` with Cartesian points in metres."""
        gamma[:, :] = np.asarray(
            self.gamma_impl_jax(self.get_dofs(), self.surf.get_dofs(), quadpoints)
        )

    def dgamma_2d_by_dcoeff(self):
        """Return the ``(phi, theta)`` Jacobian in turns per turn, shape ``(N, 2, C)``."""
        cdofs = self.get_dofs()
        return self.dgamma_2d_by_dcoeff_jax(cdofs)

    def dgamma_by_dcoeff(self):
        """Return the position Jacobian for curve coefficients in metres per turn, shape ``(N, 3, C)``."""
        return np.asarray(self.dgamma_by_dcoeff_jax(self.get_dofs(), self.surf.get_dofs()))

    def dgamma_by_dsurf(self):
        """Return the position Jacobian for surface coefficients in metres per metre, shape ``(N, 3, S)``."""
        return np.asarray(self.dgamma_by_dsurf_jax(self.get_dofs(), self.surf.get_dofs()))

    def dgamma_by_dcoeff_impl(self, v):
        """Fill ``v`` of shape ``(N, 3, C)`` with the position Jacobian in metres per turn."""
        v[:,:,:] = self.dgamma_by_dcoeff()

    def dgamma_by_dcoeff_vjp(self, v):
        """Pull back ``(N, 3)`` Cartesian position weights to a ``Derivative``.

        For dimensionless ``v``, the curve block has shape ``(C,)`` in metres
        per turn and the surface block has shape ``(S,)`` in metres per metre.
        """
        return Derivative({
            self: self.dgamma_by_dcoeff_vjp_impl(v),
            self.surf: self.dgamma_by_dsurf_vjp_impl(v),
        })

    def dgamma_by_dcoeff_vjp_impl(self, v):
        """Contract ``(N, 3)`` weights with the position Jacobian for the ``(C,)`` curve block (metres per turn)."""
        return np.asarray(
            self.dgamma_by_dcoeff_vjp_jax(self.get_dofs(), self.surf.get_dofs(), v)
        )

    def dgamma_by_dsurf_vjp_impl(self, v):
        """Contract ``(N, 3)`` weights with the position Jacobian for the ``(S,)`` surface block (metres per metre)."""
        return np.asarray(
            self.dgamma_by_dsurf_vjp_jax(self.get_dofs(), self.surf.get_dofs(), v)
        )

    def gammadash_2d(self):
        """Return the first parameter derivative of ``(phi, theta)`` in turns, shape ``(N, 2)``."""
        cdofs = self.get_dofs()
        return self.gammadash_2d_jax(cdofs)

    def gammadash_2d_impl(self, g2, quadpoints):
        """Fill ``g2`` of shape ``(len(quadpoints), 2)`` with the first angle derivative in turns."""
        cdofs = self.get_dofs()
        g2[:,:] =  self.gammadash_2d_pure(cdofs, quadpoints)

    def dgammadash_2d_by_dcoeff(self):
        """Return the Jacobian of the angle derivatives in turns per turn, shape ``(N, 2, C)``."""
        cdofs = self.get_dofs()
        return self.dgammadash_2d_by_dcoeff_jax(cdofs)

    def gammadash(self):
        """Return the first parameter derivative of position in metres, shape ``(N, 3)``."""
        return np.asarray(self.gammadash_jax(self.get_dofs(), self.surf.get_dofs()))

    def gammadash_impl(self, gammadash):
        """Fill ``gammadash`` of shape ``(N, 3)`` with the first parameter derivative in metres."""
        gammadash[:,:] = self.gammadash()

    def dgammadash_by_dcoeff(self):
        """Return the tangent Jacobian for curve coefficients in metres per turn, shape ``(N, 3, C)``."""
        return np.asarray(self.dgammadash_by_dcoeff_jax(self.get_dofs(), self.surf.get_dofs()))

    def dgammadash_by_dsurf(self):
        """Return the tangent Jacobian for surface coefficients in metres per metre, shape ``(N, 3, S)``."""
        return np.asarray(self.dgammadash_by_dsurf_jax(self.get_dofs(), self.surf.get_dofs()))

    def dgammadash_by_dcoeff_impl(self, v):
        """Fill ``v`` of shape ``(N, 3, C)`` with the tangent Jacobian in metres per turn."""
        v[:,:,:] = self.dgammadash_by_dcoeff()

    def dgammadash_by_dcoeff_vjp(self, v):
        """Pull back ``(N, 3)`` Cartesian tangent weights to a ``Derivative``.

        For dimensionless ``v``, the curve block has shape ``(C,)`` in metres
        per turn and the surface block has shape ``(S,)`` in metres per metre.
        """
        return Derivative({
            self: self.dgammadash_by_dcoeff_vjp_impl(v),
            self.surf: self.dgammadash_by_dsurf_vjp_impl(v),
        })

    def dgammadash_by_dcoeff_vjp_impl(self, v):
        """Contract ``(N, 3)`` weights with the tangent Jacobian for the ``(C,)`` curve block (metres per turn)."""
        return np.asarray(
            self.dgammadash_by_dcoeff_vjp_jax(self.get_dofs(), self.surf.get_dofs(), v)
        )

    def dgammadash_by_dsurf_vjp_impl(self, v):
        """Contract ``(N, 3)`` weights with the tangent Jacobian for the ``(S,)`` surface block (metres per metre)."""
        return np.asarray(
            self.dgammadash_by_dsurf_vjp_jax(self.get_dofs(), self.surf.get_dofs(), v)
        )


    def gammadashdash_2d(self):
        """Return the second parameter derivative of ``(phi, theta)`` in turns, shape ``(N, 2)``."""
        cdofs = self.get_dofs()
        return self.gammadashdash_2d_jax(cdofs)

    def gammadashdash_2d_impl(self, g2, quadpoints):
        """Fill ``g2`` of shape ``(len(quadpoints), 2)`` with the second angle derivative in turns."""
        cdofs = self.get_dofs()
        g2[:,:] =  self.gammadashdash_2d_pure(cdofs, quadpoints)

    def gammadashdash(self):
        """Return the second parameter derivative of position in metres, shape ``(N, 3)``."""
        return np.asarray(self.gammadashdash_jax(self.get_dofs(), self.surf.get_dofs()))


    def gammadashdash_impl(self, gammadashdash):
        """Fill ``gammadashdash`` of shape ``(N, 3)`` with the second parameter derivative in metres."""
        gammadashdash[:,:] = self.gammadashdash()

    def dgammadashdash_by_dcoeff(self):
        """Return the second derivative Jacobian for curve coefficients in metres per turn, shape ``(N, 3, C)``."""
        return np.asarray(self.dgammadashdash_by_dcoeff_jax(self.get_dofs(), self.surf.get_dofs()))

    def dgammadashdash_by_dsurf(self):
        """Return the second derivative Jacobian for surface coefficients in metres per metre, shape ``(N, 3, S)``."""
        return np.asarray(self.dgammadashdash_by_dsurf_jax(self.get_dofs(), self.surf.get_dofs()))

    def dgammadashdash_by_dcoeff_impl(self, v):
        """Fill ``v`` of shape ``(N, 3, C)`` with the second derivative Jacobian in metres per turn."""
        v[:,:,:] = self.dgammadashdash_by_dcoeff()

    def dgammadashdash_by_dcoeff_vjp(self, v):
        """Pull back ``(N, 3)`` Cartesian second derivative weights to a ``Derivative``.

        For dimensionless ``v``, the curve block has shape ``(C,)`` in metres
        per turn and the surface block has shape ``(S,)`` in metres per metre.
        """
        return Derivative({
            self: self.dgammadashdash_by_dcoeff_vjp_impl(v),
            self.surf: self.dgammadashdash_by_dsurf_vjp_impl(v),
        })

    def dgammadashdash_by_dcoeff_vjp_impl(self, v):
        """Contract ``(N, 3)`` weights with the second derivative Jacobian for the ``(C,)`` curve block (metres per turn)."""
        return np.asarray(
            self.dgammadashdash_by_dcoeff_vjp_jax(self.get_dofs(), self.surf.get_dofs(), v)
        )

    def dgammadashdash_by_dsurf_vjp_impl(self, v):
        """Contract ``(N, 3)`` weights with the second derivative Jacobian for the ``(S,)`` surface block (metres per metre)."""
        return np.asarray(
            self.dgammadashdash_by_dsurf_vjp_jax(self.get_dofs(), self.surf.get_dofs(), v)
        )

    def gammadashdashdash(self):
        """Return the third parameter derivative of position in metres, shape ``(N, 3)``."""
        return np.asarray(self.gammadashdashdash_jax(self.get_dofs(), self.surf.get_dofs()))

    def gammadashdashdash_impl(self, gammadashdashdash):
        """Fill ``gammadashdashdash`` of shape ``(N, 3)`` with the third parameter derivative in metres."""
        gammadashdashdash[:, :] = self.gammadashdashdash()

    def dgammadashdashdash_by_dcoeff_impl(self, v):
        """Fill ``v`` of shape ``(N, 3, C)`` with the third derivative Jacobian in metres per turn."""
        v[:, :, :] = np.asarray(self.dgammadashdashdash_by_dcoeff_jax(self.get_dofs(), self.surf.get_dofs()))

    def dgammadashdashdash_by_dcoeff_vjp(self, v):
        """Pull back ``(N, 3)`` Cartesian third derivative weights to a ``Derivative``.

        For dimensionless ``v``, the curve block has shape ``(C,)`` in metres
        per turn and the surface block has shape ``(S,)`` in metres per metre.
        """
        return Derivative({
            self: np.asarray(self.dgammadashdashdash_by_dcoeff_vjp_jax(self.get_dofs(), self.surf.get_dofs(), v)),
            self.surf: np.asarray(self.dgammadashdashdash_by_dsurf_vjp_jax(self.get_dofs(), self.surf.get_dofs(), v)),
        })


def _require_quadpoints(quadpoints):
    """Quadrature points as a float array, from a count or an array of curve parameters."""
    lower, upper = _QUADPOINT_COUNT_RANGE
    if isinstance(quadpoints, (bool, np.bool_)):
        raise ValueError(f"quadpoints must be an int or an array of floats; got {quadpoints!r}")
    if isinstance(quadpoints, (int, np.integer)):
        if not lower <= quadpoints <= upper:
            raise ValueError(f"quadpoints must lie in [{lower}, {upper}]; got {quadpoints!r}")
        return np.linspace(0, 1, int(quadpoints), endpoint=False)
    array = np.asarray(quadpoints)
    if array.dtype.kind not in "fiu" or array.ndim != 1:
        raise ValueError(f"quadpoints must be a 1-D array of real numbers; got dtype {array.dtype}, "
                         f"shape {array.shape}")
    array = np.asarray(array, dtype=np.float64)
    if not lower <= array.size <= upper or not np.all(np.isfinite(array)):
        raise ValueError(f"quadpoints must hold between {lower} and {upper} finite values; "
                         f"got {array.size} values")
    return array
