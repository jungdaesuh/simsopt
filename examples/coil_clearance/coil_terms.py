"""Coil-shape, buildability and reference-surface terms for the coil examples.

Every objective here is a plain simsopt ``Optimizable`` whose ``J`` and ``dJ``
use the same differentiable kernel, plus the signed-constraint helpers the ALM
drivers consume. Lengths are metres, angles radians and curvature 1/metres.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
from jax import grad
import jax.numpy as jnp
from scipy.spatial import cKDTree

import keepout
from simsopt._core import Optimizable
from simsopt._core.derivative import derivative_dec
from simsopt.geo import SurfaceRZFourier
from simsopt.geo.curveobjectives import CurveCurveDistance, CurveSurfaceDistance
from simsopt.geo.jit import jit

import constraint_table

_POSITIVE_MIN = 1e-12
_POSITIVE_MAX = 1e6
# Calibrates the covariance width to the literal narrow diameter of an
# ellipse-boundary projection; see the projected-width derivation.
_ELLIPSE_WIDTH_SCALE = 2.0 * math.sqrt(2.0)
_ELLIPSE_WIDTH_EPSILON = 1.0e-20
_ACTIVITY_BAND_TEMPERATURES = 4.0


def _finite(name: str, value: object) -> float:
    """``value`` as a finite float; bools and non-numbers are rejected."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a real number; got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite; got {value!r}")
    return number


def _positive(name: str, value: object) -> float:
    """``value`` as a finite float in [1e-12, 1e6]."""
    number = _finite(name, value)
    if not _POSITIVE_MIN <= number <= _POSITIVE_MAX:
        raise ValueError(f"{name} must lie in [1e-12, 1e6]; got {value!r}")
    return number


def _integer(name: str, value: object, low: int, high: int) -> int:
    """``value`` as an int in [low, high]; a Python bool is rejected."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an int; got {value!r}")
    number = int(value)
    if not low <= number <= high:
        raise ValueError(f"{name} must lie in [{low}, {high}]; got {value!r}")
    return number


def _curve(name: str, curve: object) -> object:
    if not hasattr(curve, "gamma") or not hasattr(curve, "dgamma_by_dcoeff_vjp"):
        raise ValueError(f"{name} must be a simsopt Curve; got {type(curve).__name__}")
    return curve


def _points(name: str, points: object) -> np.ndarray:
    """A non-empty finite ``(N, 3)`` point array."""
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 3 or array.shape[0] == 0:
        raise ValueError(f"{name} must have shape (N, 3) with N >= 1; got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


class OrderedCurveCurveDistance(CurveCurveDistance):
    """``CurveCurveDistance`` with a deterministic lexicographic candidate order.

    Upstream builds the candidate pair list in an OpenMP loop, so its order
    changes from call to call and the last bits of the pair sum change with it.
    This subclass sorts the pairs by ``(first curve index, second curve index)``
    after every candidate build, so ``J`` and ``dJ`` accumulate in one fixed
    order and repeated or restored evaluations are bit-for-bit reproducible.
    """

    def compute_candidates(self) -> None:
        super().compute_candidates()
        if self.candidates is not None:
            self.candidates = sorted(self.candidates)


class OrderedCurveSurfaceDistance(CurveSurfaceDistance):
    """``CurveSurfaceDistance`` with a deterministic lexicographic candidate order.

    Upstream builds the candidate pair list in an OpenMP loop, so its order
    changes from call to call and the last bits of the pair sum change with it.
    This subclass sorts the pairs by ``(curve index, surface cloud index)`` after
    every candidate build, so ``J`` and ``dJ`` accumulate in one fixed order and
    repeated or restored evaluations are bit-for-bit reproducible.
    """

    def compute_candidates(self) -> None:
        super().compute_candidates()
        if self.candidates is not None:
            self.candidates = sorted(self.candidates)


@jit
def _projected_ellipse_width_pure(gamma, gammadash, R_winding, a_winding, Z_winding):
    """Covariance ellipse width of the curve projected on the winding torus."""
    R = jnp.linalg.norm(gamma[:, :2], axis=-1)
    Z = gamma[:, 2]
    phi = jnp.arctan2(gamma[:, 1], gamma[:, 0])
    theta = jnp.arctan2(Z - Z_winding, -(R - R_winding))
    phi_ref = jnp.arctan2(jnp.mean(jnp.sin(phi)), jnp.mean(jnp.cos(phi)))
    dphi = jnp.mod(phi - phi_ref + jnp.pi, 2.0 * jnp.pi) - jnp.pi
    p = jnp.stack([R_winding * dphi, a_winding * theta], axis=-1)
    dl = jnp.linalg.norm(gammadash, axis=-1)
    w = dl / jnp.sum(dl)
    mu = jnp.sum(w[:, None] * p, axis=0)
    pc = p - mu
    cov = (w[:, None] * pc).T @ pc
    a = cov[0, 0]
    b = 0.5 * (cov[0, 1] + cov[1, 0])
    c = cov[1, 1]
    disc_sq = jnp.maximum((a - c) ** 2 + 4.0 * b ** 2, 0.0)
    lam_minor = 0.5 * (a + c - jnp.sqrt(disc_sq))
    return _ELLIPSE_WIDTH_SCALE * jnp.sqrt(
        jnp.maximum(lam_minor, _ELLIPSE_WIDTH_EPSILON)
    )


@jit
def _ellipse_width_pure(gamma, gammadash):
    """Narrow in-plane width from the middle covariance eigenvalue, metres."""
    arc_length = jnp.linalg.norm(gammadash, axis=-1)
    weights = arc_length / jnp.sum(arc_length)
    mean = jnp.sum(weights[:, None] * gamma, axis=0)
    centred = gamma - mean
    covariance = (weights[:, None] * centred).T @ centred
    eigenvalues = jnp.linalg.eigvalsh(covariance)
    return _ELLIPSE_WIDTH_SCALE * jnp.sqrt(
        jnp.maximum(eigenvalues[1], _ELLIPSE_WIDTH_EPSILON)
    )


class EllipseWidth(Optimizable):
    """Narrow in-plane width of a curve in physical metres.

    ``J = s * sqrt(lambda_mid)`` where ``lambda_mid`` is the middle eigenvalue
    of the arclength-weighted 3x3 Cartesian covariance: the smallest eigenvalue
    is out-of-plane scatter for a planar curve, and the middle one is its
    narrow in-plane direction. ``scale`` and ``epsilon`` are fixed private
    constants, so the objective has one definition. This is the single-stage
    acceptance operator; :class:`ProjectedEllipseWidth` remains for Stage 2.

    Args:
        curve: closed curve.
    """

    def __init__(self, curve):
        self.curve = _curve("curve", curve)
        super().__init__(depends_on=[curve])
        self._J_jax = jit(_ellipse_width_pure)
        self._dJ_dprimal = jit(lambda g, gd: grad(self._J_jax, argnums=(0, 1))(g, gd))

    def J(self) -> float:
        return float(self._J_jax(self.curve.gamma(), self.curve.gammadash()))

    @derivative_dec
    def dJ(self):
        dJ_dgamma, dJ_dgammadash = self._dJ_dprimal(
            self.curve.gamma(), self.curve.gammadash()
        )
        return self.curve.dgamma_by_dcoeff_vjp(
            np.asarray(dJ_dgamma)
        ) + self.curve.dgammadash_by_dcoeff_vjp(np.asarray(dJ_dgammadash))

    return_fn_map = {"J": J, "dJ": dJ}


class ProjectedEllipseWidth(Optimizable):
    """Narrow width of a curve projected onto a winding torus, in metres.

    ``J = s * sqrt(max(lambda_minus, eps))`` where ``lambda_minus`` is the
    smaller eigenvalue of the arclength-weighted two-dimensional covariance of
    the points in surface-meter coordinates ``(R_winding * dphi,
    a_winding * theta)``. ``scale`` and ``epsilon`` are fixed private
    constants, so the objective has one definition.

    Args:
        curve: closed curve on or near the winding torus.
        R_winding: winding-torus major radius, metres, in [1e-12, 1e6].
        a_winding: winding-torus minor radius, metres, in [1e-12, 1e6].
        Z_winding: winding-torus midplane height, metres, finite.
    """

    def __init__(self, curve, R_winding, a_winding, Z_winding=0.0):
        self.curve = _curve("curve", curve)
        self.R_winding = _positive("R_winding", R_winding)
        self.a_winding = _positive("a_winding", a_winding)
        self.Z_winding = _finite("Z_winding", Z_winding)
        super().__init__(depends_on=[curve])
        self._J_jax = jit(
            lambda g, gd, r0: _projected_ellipse_width_pure(
                g, gd, r0, self.a_winding, self.Z_winding
            )
        )
        self._dJ_dprimal = jit(
            lambda g, gd, r0: grad(self._J_jax, argnums=(0, 1, 2))(g, gd, r0)
        )

    def live_R_winding(self) -> float:
        """Live winding major radius the projection frame uses, metres."""
        return keepout.live_winding_r0([self.curve], self.R_winding)

    def J(self) -> float:
        return float(
            self._J_jax(self.curve.gamma(), self.curve.gammadash(), self.live_R_winding())
        )

    @derivative_dec
    def dJ(self):
        gamma = self.curve.gamma()
        gammadash = self.curve.gammadash()
        dJ_dgamma, dJ_dgammadash, dJ_dr0 = self._dJ_dprimal(
            gamma, gammadash, self.live_R_winding()
        )
        total = self.curve.dgamma_by_dcoeff_vjp(
            np.asarray(dJ_dgamma)
        ) + self.curve.dgammadash_by_dcoeff_vjp(np.asarray(dJ_dgammadash))
        frame_deriv = keepout.winding_r0_frame_derivative([self.curve], float(dJ_dr0))
        if frame_deriv is not None:
            total = total + frame_deriv
        return total

    return_fn_map = {"J": J, "dJ": dJ}


@jit
def _poloidal_extent_pure(gamma, gammadash, R_winding, Z_winding, theta_target, p):
    """Arclength-weighted p-norm of the inboard poloidal excess, radians."""
    R = jnp.linalg.norm(gamma[:, :2], axis=-1)
    Z = gamma[:, 2]
    theta_in = jnp.arctan2(Z - Z_winding, -(R - R_winding))
    arc_length = jnp.linalg.norm(gammadash, axis=-1)
    excess = jnp.maximum(jnp.abs(theta_in) - theta_target, 0.0)
    return (1.0 / p) * jnp.mean(excess**p * arc_length)


class PoloidalExtent(Optimizable):
    """p-norm penalty on the inboard poloidal extent above ``theta_target``.

    The angle is measured in the live winding-torus frame from the inboard
    midplane, in radians. ``p`` is the exponent of the hinge.

    Args:
        curve: closed curve on or near the winding torus.
        R_winding: winding-torus major radius, metres, in [1e-12, 1e6].
        theta_target: allowed inboard extent, radians, in (0, pi].
        p: hinge exponent, an int in [1, 32].
        Z_winding: winding-torus midplane height, metres, finite.
    """

    def __init__(self, curve, R_winding, theta_target, p=4, Z_winding=0.0):
        self.curve = _curve("curve", curve)
        self.R_winding = _positive("R_winding", R_winding)
        self.theta_target = _finite("theta_target", theta_target)
        if not 0.0 < self.theta_target <= math.pi:
            raise ValueError(f"theta_target must lie in (0, pi]; got {theta_target!r}")
        self.p = _integer("p", p, 1, 32)
        self.Z_winding = _finite("Z_winding", Z_winding)
        super().__init__(depends_on=[curve])
        self._J_jax = jit(
            lambda g, gd, r0: _poloidal_extent_pure(
                g, gd, r0, self.Z_winding, self.theta_target, self.p
            )
        )
        self._dJ_dprimal = jit(
            lambda g, gd, r0: grad(self._J_jax, argnums=(0, 1, 2))(g, gd, r0)
        )

    def live_R_winding(self) -> float:
        """Live winding major radius the poloidal frame uses, metres."""
        return keepout.live_winding_r0([self.curve], self.R_winding)

    def J(self) -> float:
        return float(
            self._J_jax(self.curve.gamma(), self.curve.gammadash(), self.live_R_winding())
        )

    @derivative_dec
    def dJ(self):
        gamma = self.curve.gamma()
        gammadash = self.curve.gammadash()
        dJ_dgamma, dJ_dgammadash, dJ_dr0 = self._dJ_dprimal(
            gamma, gammadash, self.live_R_winding()
        )
        total = self.curve.dgamma_by_dcoeff_vjp(
            np.asarray(dJ_dgamma)
        ) + self.curve.dgammadash_by_dcoeff_vjp(np.asarray(dJ_dgammadash))
        frame_deriv = keepout.winding_r0_frame_derivative([self.curve], float(dJ_dr0))
        if frame_deriv is not None:
            total = total + frame_deriv
        return total

    return_fn_map = {"J": J, "dJ": dJ}


def _poloidal_angles(gamma: np.ndarray, R_winding: float, Z_winding: float) -> np.ndarray:
    R = np.linalg.norm(gamma[:, :2], axis=-1)
    Z = gamma[:, 2]
    return np.arctan2(Z - Z_winding, -(R - R_winding))


def max_poloidal_extent_rad(curve, R_winding, Z_winding=0.0) -> float:
    """Maximum absolute inboard poloidal angle of ``curve``, radians.

    ``R_winding`` is the winding-torus major radius and ``Z_winding`` its
    midplane height, both in metres.
    """
    r0 = _positive("R_winding", R_winding)
    z0 = _finite("Z_winding", Z_winding)
    gamma = _points("curve.gamma()", curve.gamma())
    return float(np.max(np.abs(_poloidal_angles(gamma, r0, z0))))


def poloidal_extent_signed_constraint(
    curve, R_winding, theta_threshold, *, Z_winding=0.0, live_winding_frame: bool = False
):
    """Hard signed value and gradient of ``max|theta_in| - theta_threshold``.

    The gradient is with respect to the free DOFs of ``curve``; the value and
    angle are in radians. The gradient follows the single maximal sample.
    When ``live_winding_frame=True`` and ``curve`` lies on a winding surface,
    ``R_winding`` tracks ``surf.get_rc(0, 0)`` and its explicit frame derivative
    is included.
    """
    r0 = (
        keepout.live_winding_r0([curve], _positive("R_winding", R_winding))
        if live_winding_frame
        else _positive("R_winding", R_winding)
    )
    z0 = _finite("Z_winding", Z_winding)
    threshold = _finite("theta_threshold", theta_threshold)
    if not 0.0 < threshold <= math.pi:
        raise ValueError(f"theta_threshold must lie in (0, pi]; got {theta_threshold!r}")
    gamma = _points("curve.gamma()", curve.gamma())
    theta = _poloidal_angles(gamma, r0, z0)
    index = int(np.argmax(np.abs(theta)))
    signed_value = float(abs(theta[index]) - threshold)
    R = np.linalg.norm(gamma[:, :2], axis=-1)
    a = gamma[:, 2] - z0
    b = r0 - R
    denominator = np.maximum(a * a + b * b, np.finfo(float).eps)
    safe_R = np.maximum(R, np.finfo(float).eps)
    theta_grad = np.zeros_like(gamma)
    theta_grad[:, 0] = a * gamma[:, 0] / (safe_R * denominator)
    theta_grad[:, 1] = a * gamma[:, 1] / (safe_R * denominator)
    theta_grad[:, 2] = b / denominator
    point_gradient = np.zeros_like(gamma)
    d_r0 = 0.0
    if theta[index] != 0.0:
        sign_i = float(np.sign(theta[index]))
        point_gradient[index] = sign_i * theta_grad[index]
        d_r0 = sign_i * float(-a[index] / denominator[index])
    deriv = curve.dgamma_by_dcoeff_vjp(point_gradient)
    if live_winding_frame and d_r0 != 0.0:
        frame_deriv = keepout.winding_r0_frame_derivative([curve], d_r0)
        if frame_deriv is not None:
            deriv = deriv + frame_deriv
    grad_value = np.asarray(deriv(curve), dtype=float)
    return signed_value, grad_value


def smooth_max_poloidal_extent_signed_constraint(
    curve,
    R_winding,
    theta_threshold,
    temperature,
    objective_optimizable,
    *,
    Z_winding=0.0,
    live_winding_frame: bool = False,
):
    """Smooth, hard and gradient ``max|theta_in| - theta_threshold``, radians.

    The smooth value is a log-sum-exp maximum over both signs of every sampled
    inboard angle, so it is differentiable through the absolute-value corner at
    zero. Returns ``(smooth_signed_value, gradient, hard_signed_value)``; the
    gradient is taken over ``objective_optimizable``'s free DOFs.
    When ``live_winding_frame=True`` and ``curve`` lies on a winding surface,
    ``R_winding`` tracks ``surf.get_rc(0, 0)`` and its explicit frame derivative
    is included.
    """
    r0 = (
        keepout.live_winding_r0([curve], _positive("R_winding", R_winding))
        if live_winding_frame
        else _positive("R_winding", R_winding)
    )
    z0 = _finite("Z_winding", Z_winding)
    threshold = _finite("theta_threshold", theta_threshold)
    temperature_value = _positive("temperature", temperature)
    if not 0.0 < threshold <= math.pi:
        raise ValueError(f"theta_threshold must lie in (0, pi]; got {theta_threshold!r}")
    gamma = _points("curve.gamma()", curve.gamma())
    theta = _poloidal_angles(gamma, r0, z0)
    hard_max = float(np.max(np.abs(theta)))
    smooth_max, weights = smoothmax_selected(
        np.concatenate((theta, -theta)), temperature_value, float(np.finfo(float).eps)
    )
    R = np.linalg.norm(gamma[:, :2], axis=-1)
    a = gamma[:, 2] - z0
    b = r0 - R
    denominator = np.maximum(a * a + b * b, np.finfo(float).eps)
    safe_R = np.maximum(R, np.finfo(float).eps)
    theta_grad = np.zeros_like(gamma)
    theta_grad[:, 0] = a * gamma[:, 0] / (safe_R * denominator)
    theta_grad[:, 1] = a * gamma[:, 1] / (safe_R * denominator)
    theta_grad[:, 2] = b / denominator
    angle_weights = weights[: len(theta)] - weights[len(theta) :]
    deriv = curve.dgamma_by_dcoeff_vjp(angle_weights[:, None] * theta_grad)
    if live_winding_frame:
        d_r0 = float(np.sum(angle_weights * (-a / denominator)))
        frame_deriv = keepout.winding_r0_frame_derivative([curve], d_r0)
        if frame_deriv is not None:
            deriv = deriv + frame_deriv
    grad_value = np.asarray(deriv(objective_optimizable), dtype=float)
    return smooth_max - threshold, grad_value, hard_max - threshold


def _self_distance_pure(gamma, gammadash, minimum_distance, mask, normalize):
    dist_sq = jnp.sum((gamma[:, None, :] - gamma[None, :, :]) ** 2, axis=2)
    safe = jnp.where(dist_sq > 0.0, dist_sq, 1.0)
    dists = jnp.where(dist_sq > 0.0, jnp.sqrt(safe), 0.0)
    alen = jnp.linalg.norm(gammadash, axis=1)[:, None] * jnp.linalg.norm(
        gammadash, axis=1
    )[None, :]
    violation = jnp.maximum(minimum_distance - dists, 0.0) ** 2
    total = 0.5 * jnp.sum(mask * alen * violation)
    return total / (gamma.shape[0] ** 2) if normalize else total


def _periodic_arc_positions(gamma):
    segment_lengths = jnp.linalg.norm(jnp.roll(gamma, -1, axis=0) - gamma, axis=1)
    return (
        jnp.concatenate(
            (jnp.asarray([0.0], dtype=gamma.dtype), jnp.cumsum(segment_lengths[:-1]))
        ),
        jnp.sum(segment_lengths),
    )


def _periodic_arc_distance_mask(gamma, self_window_m):
    arc_positions, perimeter = _periodic_arc_positions(gamma)
    arc_delta = jnp.abs(arc_positions[:, None] - arc_positions[None, :])
    periodic_delta = jnp.minimum(arc_delta, perimeter - arc_delta)
    return (periodic_delta > self_window_m).astype(gamma.dtype)


def _periodic_arc_delta_np(gamma):
    segment_lengths = np.linalg.norm(np.roll(gamma, -1, axis=0) - gamma, axis=1)
    arc_positions = np.concatenate(([0.0], np.cumsum(segment_lengths[:-1])))
    perimeter = float(np.sum(segment_lengths))
    arc_delta = np.abs(arc_positions[:, None] - arc_positions[None, :])
    return np.minimum(arc_delta, perimeter - arc_delta)


def _self_distance_window_pure(gamma, gammadash, minimum_distance, self_window_m, normalize):
    mask = _periodic_arc_distance_mask(gamma, self_window_m)
    return _self_distance_pure(gamma, gammadash, minimum_distance, mask, normalize)


@jit
def _global_radius_values_pure(gamma, gammadash):
    speed = jnp.linalg.norm(gammadash, axis=1)
    safe_speed = jnp.where(speed > 0.0, speed, 1.0)
    tangent = gammadash / safe_speed[:, None]
    delta = gamma[None, :, :] - gamma[:, None, :]
    delta_sq = jnp.sum(delta * delta, axis=2)
    tangent_projection = jnp.sum(delta * tangent[:, None, :], axis=2)
    normal_component = delta - tangent_projection[:, :, None] * tangent[:, None, :]
    normal_sq = jnp.sum(normal_component * normal_component, axis=2)
    safe_normal = jnp.sqrt(jnp.where(normal_sq > 0.0, normal_sq, 1.0))
    radius = delta_sq / (2.0 * safe_normal)
    valid = (delta_sq > 0.0) & (normal_sq > 0.0)
    return jnp.where(valid, radius, jnp.inf)


def _global_radius_pure(gamma, gammadash, radius_floor, normalize):
    radii = _global_radius_values_pure(gamma, gammadash)
    speed = jnp.linalg.norm(gammadash, axis=1)
    weights = speed[:, None] * speed[None, :]
    violation = jnp.maximum(radius_floor - radii, 0.0) ** 2
    total = jnp.sum(weights * violation)
    return total / (gamma.shape[0] ** 2) if normalize else total


# The donor excludes the nearest ``int(factor * curve order)`` quadrature
# neighbours on each side of a banana curve from its self-distance pairs.
SELF_INTERSECT_SKIP_ORDER_FACTOR = 1.5


def _curve_order(curve) -> int:
    """Integer curve order, or ``ValueError`` naming the curve type chain.

    A curve may wrap another curve without exposing ``order`` itself, as a
    ``RotatedCurve`` from ``coils_via_symmetries`` does, so walk ``.curve``
    with a seen-set until an integer order is found. A cycle or a chain that
    ends without an integer order fails loudly.
    """
    source = curve
    seen = set()
    names = []
    while source is not None and id(source) not in seen:
        seen.add(id(source))
        names.append(type(source).__name__)
        if hasattr(source, "order"):
            order = source.order
            if isinstance(order, (bool, np.bool_)) or not isinstance(
                order, (int, np.integer)
            ):
                raise ValueError(
                    f"cannot resolve an integer curve order for {' -> '.join(names)}"
                )
            if int(order) < 1:
                raise ValueError(
                    f"curve order must be >= 1 for {' -> '.join(names)}; got {order!r}"
                )
            return int(order)
        source = getattr(source, "curve", None)
    raise ValueError(
        f"cannot resolve an integer curve order for {' -> '.join(names)}"
    )


def self_intersect_neighbor_skip(curve) -> int:
    """Donor index exclusion ``int(1.5 * curve order)`` for a banana curve.

    Both stages call this so their self-distance rules agree. The result is not
    clamped: :class:`CurveSelfIntersect` rejects a skip of ``N/2`` or more, and
    the caller must fix a curve too coarsely sampled for its order.
    """
    _curve("curve", curve)
    return int(SELF_INTERSECT_SKIP_ORDER_FACTOR * _curve_order(curve))


class CurveSelfIntersect(Optimizable):
    """Quadratic-hinge self-distance penalty with periodic index exclusion.

    ``J = 0.5 sum_ij mask_ij |gamma'_i| |gamma'_j|
    max(d_min - |gamma_i - gamma_j|, 0)^2`` in metres squared. ``mask`` drops
    the diagonal and ``neighbor_skip`` neighbours on each side. ``normalize``
    divides by ``N^2``.

    Args:
        curve: closed curve.
        minimum_distance: activation distance, metres, in [1e-12, 1e6].
        neighbor_skip: excluded neighbours per side, an int in [0, N/2).
        normalize: divide by the square of the quadrature count.
    """

    def __init__(self, curve, minimum_distance, neighbor_skip=3, normalize=False):
        self.curve = _curve("curve", curve)
        self.minimum_distance = _positive("minimum_distance", minimum_distance)
        self.normalize = _checked_bool("normalize", normalize)
        count = len(curve.quadpoints)
        self.neighbor_skip = _integer("neighbor_skip", neighbor_skip, 0, max(0, count // 2 - 1))
        if self.neighbor_skip >= count // 2:
            raise ValueError(
                f"neighbor_skip={neighbor_skip} must satisfy 0 <= neighbor_skip < N/2"
            )
        indices = np.arange(count)
        distance = np.abs(indices[:, None] - indices[None, :])
        distance = np.minimum(distance, count - distance)
        self._mask_np = (distance > self.neighbor_skip).astype(np.float64)
        self._mask = jnp.asarray(self._mask_np)
        super().__init__(depends_on=[curve])
        self._J_jax = jit(
            lambda g, gd: _self_distance_pure(
                g, gd, self.minimum_distance, self._mask, self.normalize
            )
        )
        self._dJ_dprimal = jit(lambda g, gd: grad(self._J_jax, argnums=(0, 1))(g, gd))

    def shortest_self_distance(self) -> float:
        """Smallest point distance over unmasked pairs, metres (``inf`` if none)."""
        diff = self.curve.gamma()[:, None, :] - self.curve.gamma()[None, :, :]
        distances = np.sqrt(np.sum(diff * diff, axis=2))
        distances = np.where(self._mask_np > 0, distances, np.inf)
        return float(np.min(distances))

    def J(self) -> float:
        return float(self._J_jax(self.curve.gamma(), self.curve.gammadash()))

    @derivative_dec
    def dJ(self):
        dJ_dgamma, dJ_dgammadash = self._dJ_dprimal(
            self.curve.gamma(), self.curve.gammadash()
        )
        return self.curve.dgamma_by_dcoeff_vjp(
            np.asarray(dJ_dgamma)
        ) + self.curve.dgammadash_by_dcoeff_vjp(np.asarray(dJ_dgammadash))

    return_fn_map = {"J": J, "dJ": dJ}


class CurveSelfDistance(Optimizable):
    """Self-distance hinge with a periodic arc-length exclusion window.

    Same hinge as :class:`CurveSelfIntersect`, but pairs closer than
    ``self_window_m`` along the curve are excluded in live arc length rather
    than by index. ``sampling_margin_m`` adds a conservative buffer to the
    activation distance.

    Args:
        curve: closed curve.
        minimum_distance: activation distance, metres, in [1e-12, 1e6].
        self_window_m: arc-length exclusion window, metres, in [1e-12, 1e6].
        sampling_margin_m: nonnegative additive activation buffer, metres.
        normalize: divide by the square of the quadrature count.
    """

    def __init__(
        self,
        curve,
        minimum_distance,
        *,
        self_window_m=0.06,
        sampling_margin_m=0.0,
        normalize=False,
    ):
        self.curve = _curve("curve", curve)
        self.minimum_distance = _positive("minimum_distance", minimum_distance)
        self.sampling_margin_m = _finite("sampling_margin_m", sampling_margin_m)
        if self.sampling_margin_m < 0.0:
            raise ValueError(f"sampling_margin_m must be >= 0; got {sampling_margin_m!r}")
        self.activation_distance = self.minimum_distance + self.sampling_margin_m
        self.self_window_m = _positive("self_window_m", self_window_m)
        self.normalize = _checked_bool("normalize", normalize)
        super().__init__(depends_on=[curve])
        self._J_jax = jit(
            lambda g, gd: _self_distance_window_pure(
                g, gd, self.activation_distance, self.self_window_m, self.normalize
            )
        )
        self._dJ_dprimal = jit(lambda g, gd: grad(self._J_jax, argnums=(0, 1))(g, gd))

    def shortest_self_distance(self) -> float:
        """Smallest point distance outside the live arc window, metres."""
        gamma = self.curve.gamma()
        diff = gamma[:, None, :] - gamma[None, :, :]
        distances = np.sqrt(np.sum(diff * diff, axis=2))
        mask = (_periodic_arc_delta_np(gamma) > self.self_window_m).astype(float)
        return float(np.min(np.where(mask > 0, distances, np.inf)))

    def J(self) -> float:
        return float(self._J_jax(self.curve.gamma(), self.curve.gammadash()))

    @derivative_dec
    def dJ(self):
        dJ_dgamma, dJ_dgammadash = self._dJ_dprimal(
            self.curve.gamma(), self.curve.gammadash()
        )
        return self.curve.dgamma_by_dcoeff_vjp(
            np.asarray(dJ_dgamma)
        ) + self.curve.dgammadash_by_dcoeff_vjp(np.asarray(dJ_dgammadash))

    return_fn_map = {"J": J, "dJ": dJ}


class CurveGlobalRadiusOfCurvature(Optimizable):
    """Quadratic-hinge penalty on the point-tangent global radius, metres.

    For each ordered point pair the point-tangent radius is
    ``|gamma_j - gamma_i|^2 / (2 dist(gamma_j, gamma_i + R t_i))``; values
    below ``radius_floor`` contribute
    ``|gamma'_i| |gamma'_j| max(floor - rho, 0)^2``.

    Args:
        curve: closed curve.
        radius_floor: minimum global radius, metres, in [1e-12, 1e6].
        normalize: divide by the square of the quadrature count.
    """

    def __init__(self, curve, radius_floor, *, normalize=False):
        self.curve = _curve("curve", curve)
        self.radius_floor = _positive("radius_floor", radius_floor)
        self.normalize = _checked_bool("normalize", normalize)
        super().__init__(depends_on=[curve])
        self._J_jax = jit(
            lambda g, gd: _global_radius_pure(g, gd, self.radius_floor, self.normalize)
        )
        self._dJ_dprimal = jit(lambda g, gd: grad(self._J_jax, argnums=(0, 1))(g, gd))

    def shortest_groc(self) -> float:
        """Smallest point-tangent global radius, metres."""
        return float(
            np.min(_global_radius_values_pure(self.curve.gamma(), self.curve.gammadash()))
        )

    def J(self) -> float:
        return float(self._J_jax(self.curve.gamma(), self.curve.gammadash()))

    @derivative_dec
    def dJ(self):
        dJ_dgamma, dJ_dgammadash = self._dJ_dprimal(
            self.curve.gamma(), self.curve.gammadash()
        )
        return self.curve.dgamma_by_dcoeff_vjp(
            np.asarray(dJ_dgamma)
        ) + self.curve.dgammadash_by_dcoeff_vjp(np.asarray(dJ_dgammadash))

    return_fn_map = {"J": J, "dJ": dJ}


@jit
def _lp_abs_hinge_pure(values, gammadash, p, threshold):
    arc_length = jnp.linalg.norm(gammadash, axis=1)
    return (1.0 / p) * jnp.mean(
        jnp.maximum(jnp.abs(values) - threshold, 0.0) ** p * arc_length
    )


class CurveSurfaceGeodesicCurvature(Optimizable):
    """Fold penalty on the surface-frame geodesic curvature of a curve.

    ``J = (1/p) mean(max(|kappa_g| - threshold, 0)^p |gamma'|)``; the curvature
    is ``frame_binormal_curvature`` of ``framedcurve`` in 1/metres.

    Args:
        framedcurve: a framed curve whose binormal curvature is finite.
        p: hinge exponent, an int in [1, 32].
        threshold: allowed absolute frame curvature, 1/metres, nonnegative.
    """

    def __init__(self, framedcurve, p=2, threshold=0.0):
        if not hasattr(framedcurve, "frame_binormal_curvature"):
            raise ValueError("framedcurve must expose frame_binormal_curvature")
        self.framedcurve = framedcurve
        self.curve = framedcurve.curve
        self.p = _integer("p", p, 1, 32)
        self.threshold = _finite("threshold", threshold)
        if self.threshold < 0.0:
            raise ValueError(f"threshold must be >= 0; got {threshold!r}")
        super().__init__(depends_on=[framedcurve])
        self._J_jax = jit(
            lambda curvature, gammadash: _lp_abs_hinge_pure(
                curvature, gammadash, self.p, self.threshold
            )
        )
        self._grad_primal = jit(
            lambda curvature, gammadash: grad(self._J_jax, argnums=(0, 1))(
                curvature, gammadash
            )
        )

    def geodesic_curvature(self) -> np.ndarray:
        """Frame binormal curvature at the quadrature points, 1/metres."""
        return np.asarray(self.framedcurve.frame_binormal_curvature(), dtype=float)

    def max_abs_geodesic_curvature(self) -> float:
        """Largest absolute frame binormal curvature, 1/metres."""
        return float(np.max(np.abs(self.geodesic_curvature())))

    def J(self) -> float:
        return float(
            self._J_jax(
                self.framedcurve.frame_binormal_curvature(), self.curve.gammadash()
            )
        )

    @derivative_dec
    def dJ(self):
        grad_curvature, grad_gammadash = self._grad_primal(
            self.framedcurve.frame_binormal_curvature(), self.curve.gammadash()
        )
        return self.framedcurve.dframe_binormal_curvature_by_dcoeff_vjp(
            grad_curvature
        ) + self.curve.dgammadash_by_dcoeff_vjp(grad_gammadash)

    return_fn_map = {"J": J, "dJ": dJ}


@jit
def _projected_reach_pure(gammadash, gammadashdash, frame_n, frame_b, half_n, half_b):
    tangent_norm = jnp.linalg.norm(gammadash, axis=1)
    tangent = gammadash / tangent_norm[:, None]
    curvature_vector = (
        gammadashdash - jnp.sum(gammadashdash * tangent, axis=1)[:, None] * tangent
    )
    bend_norm = jnp.linalg.norm(curvature_vector, axis=1)
    safe_bend_norm = jnp.where(bend_norm > 0.0, bend_norm, 1.0)
    bend_direction = jnp.where(
        (bend_norm > 0.0)[:, None],
        curvature_vector / safe_bend_norm[:, None],
        jnp.zeros_like(curvature_vector),
    )
    n_component = jnp.sum(bend_direction * frame_n, axis=1)
    b_component = jnp.sum(bend_direction * frame_b, axis=1)
    return half_n * jnp.abs(n_component) + half_b * jnp.abs(b_component)


@jit
def _rotation_aware_excess_pure(
    kappa, gammadash, gammadashdash, frame_n, frame_b, p, margin, half_n, half_b
):
    reach = _projected_reach_pure(
        gammadash, gammadashdash, frame_n, frame_b, half_n, half_b
    )
    cap = 1.0 / (margin + reach)
    arc_length = jnp.linalg.norm(gammadash, axis=1)
    excess = jnp.maximum(jnp.abs(kappa) - cap, 0.0) ** p
    return jnp.sum(excess * arc_length) / jnp.sum(arc_length)


class RotationAwareCurvatureExcessPenalty(Optimizable):
    """Curvature excess of the finite-build pack's inner filament.

    ``J = (1/L) sum relu(|kappa| - cap)^p |gamma'|`` with
    ``cap(theta) = 1 / (margin + reach(theta; alpha))``; ``reach`` is the
    rectangle support function of the live rotated outer-channel half-extents
    projected into the centerline bend plane. ``margin``, ``half_n_m`` and
    ``half_b_m`` are device inputs and therefore required keywords.

    Args:
        framedcurve: rotated surface-tangent frame on ``banana_curve``.
        banana_curve: centerline curve carrying ``kappa`` and its derivatives.
        finite_build: the filament pack the cap describes (kept for provenance).
        margin: inner-radius margin, metres, finite and nonnegative.
        half_n_m: outer half-depth along the rotated normal, metres.
        half_b_m: outer half-width along the rotated binormal, metres.
        p: hinge exponent, an int in [1, 32].
    """

    def __init__(
        self,
        framedcurve,
        banana_curve,
        finite_build,
        *,
        margin,
        half_n_m,
        half_b_m,
        p=6,
    ):
        if not hasattr(framedcurve, "rotated_frame"):
            raise ValueError("framedcurve must expose rotated_frame")
        self.framedcurve = framedcurve
        self.banana_curve = _curve("banana_curve", banana_curve)
        self.finite_build = finite_build
        self.margin = _finite("margin", margin)
        if self.margin < 0.0:
            raise ValueError(f"margin must be >= 0; got {margin!r}")
        self.half_n_m = _positive("half_n_m", half_n_m)
        self.half_b_m = _positive("half_b_m", half_b_m)
        self.p = _integer("p", p, 1, 32)
        super().__init__(depends_on=[framedcurve, banana_curve])
        self._J_jax = jit(
            lambda kappa, gammadash, gammadashdash, frame_n, frame_b: (
                _rotation_aware_excess_pure(
                    kappa,
                    gammadash,
                    gammadashdash,
                    frame_n,
                    frame_b,
                    self.p,
                    self.margin,
                    self.half_n_m,
                    self.half_b_m,
                )
            )
        )
        self._grad_primal = jit(
            lambda kappa, gammadash, gammadashdash, frame_n, frame_b: grad(
                self._J_jax, argnums=(0, 1, 2, 3, 4)
            )(kappa, gammadash, gammadashdash, frame_n, frame_b)
        )

    def _frame_axes(self):
        _, normal_axis, binormal_axis = (
            np.asarray(axis, dtype=float) for axis in self.framedcurve.rotated_frame()
        )
        return normal_axis, binormal_axis

    def J(self) -> float:
        normal_axis, binormal_axis = self._frame_axes()
        return float(
            self._J_jax(
                self.banana_curve.kappa(),
                self.banana_curve.gammadash(),
                self.banana_curve.gammadashdash(),
                normal_axis,
                binormal_axis,
            )
        )

    @derivative_dec
    def dJ(self):
        args = (
            self.banana_curve.kappa(),
            self.banana_curve.gammadash(),
            self.banana_curve.gammadashdash(),
            *self._frame_axes(),
        )
        g_kappa, g_gammadash, g_gammadashdash, g_frame_n, g_frame_b = (
            self._grad_primal(*args)
        )
        curve_path = (
            self.banana_curve.dkappa_by_dcoeff_vjp(g_kappa)
            + self.banana_curve.dgammadash_by_dcoeff_vjp(g_gammadash)
            + self.banana_curve.dgammadashdash_by_dcoeff_vjp(g_gammadashdash)
        )
        frame_path = self.framedcurve.rotated_frame_dcoeff_vjp3(
            np.zeros_like(g_frame_n), g_frame_n, g_frame_b
        )
        return curve_path + frame_path

    return_fn_map = {"J": J, "dJ": dJ}


@dataclasses.dataclass(frozen=True)
class ReferenceSurfaces:
    """Fixed vessel, LCFS clearance reference and coil winding surface, metres."""

    vessel: SurfaceRZFourier
    lcfs_clearance_reference: SurfaceRZFourier
    coil_winding_surface: SurfaceRZFourier


def _checked_bool(name: str, value: object) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a bool; got {value!r}")
    return value


def build_reference_surfaces(
    nfp: int,
    banana_surf_radius: float,
    banana_surf_major_radius: float,
    coil_winding_surface_mpol: int = 1,
    coil_winding_surface_ntor: int = 0,
    *,
    device,
):
    """Build the vessel, LCFS clearance reference and coil winding tori.

    All radii are metres. The vessel and the LCFS clearance reference are fixed
    by the DeviceSpec: the reference is the device winding surface shrunk by one
    coil-plasma gap, so a Stage-2 banana-surface sweep cannot move it. Only the
    coil winding torus follows the supplied ``banana_surf_*`` radii.
    ``mpol``/``ntor`` set the winding surface's Fourier resolution.
    """
    if isinstance(nfp, (bool, np.bool_)) or not isinstance(nfp, (int, np.integer)):
        raise ValueError(f"nfp must be an int; got {nfp!r}")
    if int(nfp) < 1:
        raise ValueError(f"nfp must be >= 1; got {nfp!r}")
    if not isinstance(device, constraint_table.DeviceSpec):
        raise ValueError("device must be a constraint_table.DeviceSpec")
    radius = _positive("banana_surf_radius", banana_surf_radius)
    major = _positive("banana_surf_major_radius", banana_surf_major_radius)
    mpol = _integer("coil_winding_surface_mpol", coil_winding_surface_mpol, 1, 64)
    ntor = _integer("coil_winding_surface_ntor", coil_winding_surface_ntor, 0, 64)
    lcfs_major = float(device.winding_surface_major_radius_m)
    lcfs_minor = (
        float(device.winding_minor_radius_m) - float(device.coil_plasma_min_dist_m)
    )
    if lcfs_minor <= 0.0:
        raise ValueError(
            "device.winding_minor_radius_m must exceed device.coil_plasma_min_dist_m; "
            f"got {device.winding_minor_radius_m!r} m"
        )

    vessel = SurfaceRZFourier(nfp=int(nfp), stellsym=True)
    vessel.set_rc(0, 0, device.vacuum_vessel_major_radius_m)
    vessel.set_rc(1, 0, device.vacuum_vessel_minor_radius_m)
    vessel.set_zs(1, 0, device.vacuum_vessel_minor_radius_m)

    lcfs = SurfaceRZFourier(nfp=int(nfp), stellsym=True)
    lcfs.set_rc(0, 0, lcfs_major)
    lcfs.set_rc(1, 0, lcfs_minor)
    lcfs.set_zs(1, 0, lcfs_minor)

    winding = SurfaceRZFourier(
        nfp=int(nfp), stellsym=True, mpol=mpol, ntor=ntor
    )
    winding.set_rc(0, 0, major)
    winding.set_rc(1, 0, radius)
    winding.set_zs(1, 0, radius)
    return ReferenceSurfaces(
        vessel=vessel,
        lcfs_clearance_reference=lcfs,
        coil_winding_surface=winding,
    )


def softmin_selection_window(temperature: float) -> float:
    """ALM distance activity band ``4 * temperature``, metres."""
    return _ACTIVITY_BAND_TEMPERATURES * _positive("temperature", temperature)


def point_tree(points):
    """A ``cKDTree`` over ``points`` of shape ``(N, 3)``."""
    return cKDTree(_points("points", points))


def surface_points_and_tree(surface):
    """Flattened ``(N, 3)`` surface points and their ``cKDTree``."""
    gamma = np.asarray(surface.gamma(), dtype=np.float64)
    if gamma.ndim != 3 or gamma.shape[2] != 3:
        raise ValueError(f"surface.gamma() must have shape (n, m, 3); got {gamma.shape}")
    points = _points("surface points", gamma.reshape((-1, 3)))
    return points, point_tree(points)


def pairwise_block_min(left_points, right_points, *, right_tree=None) -> float:
    """Minimum Euclidean distance from every ``left`` point to ``right``, metres."""
    left = _points("left_points", left_points)
    right = _points("right_points", right_points)
    tree = point_tree(right) if right_tree is None else right_tree
    distances, _ = tree.query(left, k=1)
    return float(np.min(distances))


def smoothmax_selected(values, temperature: float, smoothing_eps: float):
    """Stable log-sum-exp maximum and its softmax weights.

    ``values`` is a non-empty 1-D array. The temperature is at least
    ``smoothing_eps``; the returned weights sum to one.
    """
    eps = max(_finite("smoothing_eps", smoothing_eps), _POSITIVE_MIN)
    bounded_temperature = max(_finite("temperature", temperature), eps)
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"values must be a non-empty 1-D array; got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError("values must be finite")
    maximum = float(np.max(array))
    exp_shifted = np.exp((array - maximum) / bounded_temperature)
    total = max(float(np.sum(exp_shifted)), eps)
    weights = exp_shifted / total
    return maximum + bounded_temperature * float(np.log(total)), weights


def smoothmin_selected(values, temperature: float, smoothing_eps: float):
    """Stable log-sum-exp minimum and its softmin weights.

    ``values`` is a non-empty 1-D array. The temperature is at least
    ``smoothing_eps``; the returned weights sum to one.
    """
    eps = max(_finite("smoothing_eps", smoothing_eps), _POSITIVE_MIN)
    bounded_temperature = max(_finite("temperature", temperature), eps)
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"values must be a non-empty 1-D array; got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError("values must be finite")
    minimum = float(np.min(array))
    exp_shifted = np.exp(-(array - minimum) / bounded_temperature)
    total = max(float(np.sum(exp_shifted)), eps)
    weights = exp_shifted / total
    return minimum - bounded_temperature * float(np.log(total)), weights
