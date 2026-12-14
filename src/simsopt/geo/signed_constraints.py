"""
Smooth signed constraints ``g <= 0`` on coil geometry: the largest curvature of a
coil and the smallest distance between coils, within one coil, and between coils
and a surface.

Every constraint returns ``(signed_value, grad, hard_signed_value)``:

- ``hard_signed_value`` is the constraint evaluated with the exact maximum or
  minimum over the sampled points (the quadrature points of the curves and of
  the surface).
- ``signed_value`` replaces that maximum or minimum by a log-sum-exp at the
  smoothing temperature ``T``, so it is a smooth function of the sample points.
  Two points at distance ``d`` enter through ``s(d) = sqrt(d^2 + T^2) - T``,
  which lies in ``[d - T, d]`` and stays differentiable when the points
  coincide.
- ``grad`` is the gradient of ``signed_value`` with respect to the free dofs of
  ``objective_optimizable`` (an empty array if it has none).

With ``N`` terms the smooth value exceeds the hard one by at most ``T log N``
for curvature and ``T (log N + 1)`` for distances, so a smooth value ``<= 0``
implies a hard value ``<= 0``. The one exception is the self distance with an
arc shield (below), whose hard value also sees crossings between samples.

The distance of a curve to itself has to ignore pairs that are close only
because they are neighbours along the curve. ``neighbor_skip`` drops pairs
whose periodic index separation is at most ``neighbor_skip``. ``arc_mask_m``
instead adds a smooth penalty to pairs closer than about ``arc_mask_m`` in arc
length (at most a quarter of the perimeter), gated by how sharply the curve
turns back between them. A real crossing of two distant parts of the curve, or
a small fold, keeps its true distance. In that mode the hard value also takes
the exact minimum distance between non-adjacent edges of the closed polyline,
to the relative tolerance ``HARD_SELF_CLEARANCE_REL_TOL``, so a crossing
between two samples is not missed.

The public functions check their inputs before computing anything: distances,
thresholds, the smoothing temperature and ``arc_mask_m`` must be finite real
numbers in ``[1e-12, 1e6]``, ``neighbor_skip`` a non-negative int, and the
sample coordinates finite with ``|x| <= 1e100``.
"""


from fractions import Fraction
import math

import numpy as np

from .._core.derivative import Derivative

__all__ = [
    "SEGMENT_SPACING_PRIMITIVE_ID",
    "smooth_max_curvature_signed_constraint",
    "smooth_min_curve_curve_signed_constraint",
    "smooth_min_curve_self_signed_constraint",
    "smooth_min_curve_surface_signed_constraint",
]

SEGMENT_SPACING_PRIMITIVE_ID = "periodic_segment_min_v1"


# Point pairs evaluated per vectorized block; bounds the scratch memory independently
# of the number of pairs.
_PAIR_BLOCK = 1 << 16

PAIR_BLOCK_SIZE = 256

# Largest accepted coordinate magnitude. Below it every distance, sqrt(d^2 + T^2)
# and T log N is representable in float64.
COORDINATE_BOUND = 1.0e100
# Range of the physical scalars accepted by the public functions, in their own units.
_PUBLIC_SCALAR_RANGE = (1.0e-12, 1.0e6)
HARD_SELF_CLEARANCE_REL_TOL = 1.0e-12
HARD_SELF_CLEARANCE_ABS_FLOOR_M = 1.0e-6
_SUBNORMAL_LB_CUTOFF = 1.0e-300
_F64_EPS = float(np.finfo(np.float64).eps)
_TWO_PROD_SPLIT = float((1 << 27) + 1)


# Error-free transformations (Knuth two-sum, Dekker two-product): each returns the
# rounded result and its exact rounding error, for compensated sums and determinants.
def _two_sum(a, b):
    s = a + b
    bb = s - a
    err = (a - (s - bb)) + (b - bb)
    return s, err


def _two_diff(a, b):
    s = a - b
    bb = s - a
    err = (a - (s - bb)) - (b + bb)
    return s, err


def _two_prod(a, b):
    p = a * b
    ca = _TWO_PROD_SPLIT * a
    a_hi = ca - (ca - a)
    a_lo = a - a_hi
    cb = _TWO_PROD_SPLIT * b
    b_hi = cb - (cb - b)
    b_lo = b - b_hi
    err = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    return p, err


def _comp_det2(a_hi, a_lo, b_hi, b_lo, c_hi, c_lo, d_hi, d_lo):
    p1_hi, p1_lo = _two_prod(a_hi, b_hi)
    p1_lo = p1_lo + a_hi * b_lo + a_lo * b_hi
    p2_hi, p2_lo = _two_prod(c_hi, d_hi)
    p2_lo = p2_lo + c_hi * d_lo + c_lo * d_hi
    s_hi, s_lo = _two_diff(p1_hi, p2_hi)
    return s_hi + (s_lo + p1_lo - p2_lo)


def _dot2_diff_with_err(a: np.ndarray, b: np.ndarray, w: np.ndarray):
    v_hi, v_lo = _two_diff(a, b)
    p_hi, p_lo = _two_prod(v_hi, w)
    s1, e1 = _two_sum(p_hi[:, 0], p_hi[:, 1])
    s2, e2 = _two_sum(s1, p_hi[:, 2])
    res = (
        (e1 + e2)
        + (p_lo[:, 0] + p_lo[:, 1] + p_lo[:, 2])
        + (v_lo[:, 0] * w[:, 0] + v_lo[:, 1] * w[:, 1] + v_lo[:, 2] * w[:, 2])
    )
    dot = s2 + res
    cond = np.sum((np.abs(v_hi) + np.abs(v_lo)) * np.abs(w), axis=-1)
    err = 4.0e-15 * np.abs(dot) + 1.0e-29 * cond + 1.0e-318
    return dot, err


def _separating_axis_lb_along(
    p0: np.ndarray,
    p1: np.ndarray,
    q0: np.ndarray,
    q1: np.ndarray,
    axis_vec: np.ndarray,
) -> np.ndarray:
    ax_max = np.max(np.abs(axis_vec), axis=-1)
    ax_ok = ax_max > 0.0
    if not np.any(ax_ok):
        return np.zeros(len(axis_vec), dtype=float)
    ax_scaled = np.divide(axis_vec, np.where(ax_ok, ax_max, 1.0)[:, None])
    ax_norm = np.hypot(np.hypot(ax_scaled[:, 0], ax_scaled[:, 1]), ax_scaled[:, 2])
    norm_ok = ax_ok & (ax_norm > 0.0)
    ax_hat = np.divide(ax_scaled, np.where(norm_ok, ax_norm, 1.0)[:, None])
    u_p0, e_p0 = _dot2_diff_with_err(p0, q0, ax_hat)
    u_p1, e_p1 = _dot2_diff_with_err(p1, q0, ax_hat)
    u_q1, e_q1 = _dot2_diff_with_err(q1, q0, ax_hat)
    p_lo = np.minimum(u_p0 - e_p0, u_p1 - e_p1)
    p_hi = np.maximum(u_p0 + e_p0, u_p1 + e_p1)
    q_lo = np.minimum(0.0, u_q1 - e_q1)
    q_hi = np.maximum(0.0, u_q1 + e_q1)
    sep_num = np.maximum(0.0, np.maximum(p_lo - q_hi, q_lo - p_hi))
    hat_norm_hi = (
        np.hypot(np.hypot(ax_hat[:, 0], ax_hat[:, 1]), ax_hat[:, 2])
        * (1.0 + 1.0e-14)
    )
    # sep_num already subtracts the absolute error floor of _dot2_diff_with_err, which is far
    # above the rounding of subnormal products, so a positive value is a valid bound at any size.
    valid_ax = norm_ok & (hat_norm_hi > 0.0) & (sep_num > 0.0)
    return np.where(
        valid_ax,
        np.divide(sep_num, hat_norm_hi, out=np.zeros_like(sep_num), where=valid_ax),
        0.0,
    )


def _separating_axis_lb_chunk(
    p0: np.ndarray,
    p1: np.ndarray,
    q0: np.ndarray,
    q1: np.ndarray,
    best_s: np.ndarray,
    best_t: np.ndarray,
    cross: np.ndarray,
    d_est: np.ndarray,
) -> np.ndarray:
    near_p1 = best_s > 0.5
    near_q1 = best_t > 0.5
    a_ref = np.where(near_p1[:, None], p1, p0)
    b_ref = np.where(near_q1[:, None], q1, q0)
    off_p = np.where(near_p1, best_s - 1.0, best_s)[:, None]
    off_q = np.where(near_q1, best_t - 1.0, best_t)[:, None]
    ab_hi, ab_lo = _two_diff(a_ref, b_ref)
    dp_hi, dp_lo = _two_diff(p1, p0)
    dq_hi, dq_lo = _two_diff(q1, q0)
    sp_hi, sp_lo = _two_prod(off_p, dp_hi)
    sq_hi, sq_lo = _two_prod(off_q, dq_hi)
    s1, e1 = _two_sum(ab_hi, sp_hi)
    s2, e2 = _two_diff(s1, sq_hi)
    w_vec = s2 + (e1 + e2 + ab_lo + sp_lo - sq_lo + off_p * dp_lo - off_q * dq_lo)
    sep_lb = _separating_axis_lb_along(p0, p1, q0, q1, w_vec)

    need_orth = sep_lb < 0.9 * d_est
    if np.any(need_orth):
        dp_o = dp_hi[need_orth]
        dq_o = dq_hi[need_orth]
        w_o = w_vec[need_orth]
        dp_n = np.hypot(np.hypot(dp_o[:, 0], dp_o[:, 1]), dp_o[:, 2])
        dq_n = np.hypot(np.hypot(dq_o[:, 0], dq_o[:, 1]), dq_o[:, 2])
        w_n = np.hypot(np.hypot(w_o[:, 0], w_o[:, 1]), w_o[:, 2])
        u1 = np.divide(dp_o, np.where(dp_n > 0.0, dp_n, 1.0)[:, None])
        u2 = np.divide(dq_o, np.where(dq_n > 0.0, dq_n, 1.0)[:, None])
        w_hat = np.divide(w_o, np.where(w_n > 0.0, w_n, 1.0)[:, None])
        align = np.where(np.einsum("ij,ij->i", u1, u2) >= 0.0, 1.0, -1.0)[:, None]
        u_avg = u1 + align * u2
        u_avg_n = np.hypot(np.hypot(u_avg[:, 0], u_avg[:, 1]), u_avg[:, 2])
        u_ok = (u_avg_n > 0.0) & (w_n > 0.0)
        u_hat = np.divide(u_avg, np.where(u_ok, u_avg_n, 1.0)[:, None])
        w_orth = w_hat - np.einsum("ij,ij->i", w_hat, u_hat)[:, None] * u_hat
        w_orth = w_orth - np.einsum("ij,ij->i", w_orth, u_hat)[:, None] * u_hat
        lb_orth = _separating_axis_lb_along(
            p0[need_orth], p1[need_orth], q0[need_orth], q1[need_orth], w_orth
        )
        sep_lb[need_orth] = np.maximum(sep_lb[need_orth], lb_orth)

    rem = (sep_lb < 0.9 * d_est) & (np.max(np.abs(cross), axis=-1) > 0.0)
    if np.any(rem):
        lb_cr = _separating_axis_lb_along(
            p0[rem], p1[rem], q0[rem], q1[rem], cross[rem]
        )
        sep_lb[rem] = np.maximum(sep_lb[rem], lb_cr)
    return sep_lb


def _iter_edge_blocks(count: int, block: int):
    for start in range(0, count, block):
        yield start, start
    for row_start in range(0, count, block):
        for col_start in range(row_start + block, count, block):
            yield row_start, col_start


def _require_public_scalar(name, value):
    """Return ``value`` as a float if it is a finite real number in ``_PUBLIC_SCALAR_RANGE``."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number; got {value!r}")
    number = float(np.asarray(value, dtype=np.float64))
    lower, upper = _PUBLIC_SCALAR_RANGE
    if not lower <= number <= upper:
        raise ValueError(f"{name} must be finite and lie in [{lower:g}, {upper:g}]; got {value!r}")
    return number


def _require_public_points(name, points):
    """Reject complex, boolean, object and string coordinate arrays."""
    kind = np.asarray(points).dtype.kind
    if kind not in "fiu":
        raise ValueError(f"{name} must hold real coordinates; got dtype {np.asarray(points).dtype}")


def _require_index_skip(neighbor_skip):
    if isinstance(neighbor_skip, (bool, np.bool_)) or not isinstance(neighbor_skip, (int, np.integer)) \
            or neighbor_skip < 0:
        raise ValueError(f"neighbor_skip must be a non-negative int; got {neighbor_skip!r}")
    return int(neighbor_skip)


def require_sample_coordinates(points) -> np.ndarray:
    """Return the points as a float array if every coordinate is finite with ``|x| <= COORDINATE_BOUND``."""
    array = np.asarray(points, dtype=float)
    largest = float(np.max(np.abs(array), initial=0.0))
    if not largest <= COORDINATE_BOUND:
        raise ValueError(
            f"sample coordinates must be finite with |x| <= {COORDINATE_BOUND:g}; "
            f"got max |x| = {largest!r}"
        )
    return array


def _smooth_hinge(u: np.ndarray | float, delta: float):
    if delta <= 0.0:
        if np.ndim(u) == 0:
            val = float(u)
            return (val, 1.0) if val > 0.0 else (0.0, 0.0)
        arr = np.asarray(u, dtype=float)
        pos = arr > 0.0
        return np.where(pos, arr, 0.0), np.where(pos, 1.0, 0.0)
    if np.ndim(u) == 0:
        val = float(u)
        if val <= 0.0:
            return 0.0, 0.0
        if val < delta:
            q = val / delta
            return 0.5 * val * q, q
        return val - 0.5 * delta, 1.0
    arr = np.asarray(u, dtype=float)
    val = np.zeros_like(arr)
    du = np.zeros_like(arr)
    mid = (arr > 0.0) & (arr < delta)
    if np.any(mid):
        u_mid = arr[mid]
        q_mid = u_mid / delta
        val[mid] = 0.5 * u_mid * q_mid
        du[mid] = q_mid
    hi = arr >= delta
    if np.any(hi):
        val[hi] = arr[hi] - 0.5 * delta
        du[hi] = 1.0
    return val, du


def _effective_arc_mask(arc_mask_val: float, perimeter: float) -> tuple[float, float]:
    if perimeter <= 0.0:
        return 0.0, 0.0
    alpha = 0.25
    scaled = alpha * perimeter
    knot = 0.95 * arc_mask_val
    band = 0.10 * arc_mask_val
    u = scaled - knot
    if u <= 0.0:
        return float(scaled), alpha
    if u >= band:
        return float(arc_mask_val), 0.0
    q = u / band
    w_eff = min(float(scaled - 0.5 * u * q), float(arc_mask_val), float(scaled))
    return w_eff, float(alpha * (1.0 - q))


def _regularized_segment_lengths(
    seg_vecs: np.ndarray, seg_eps: float
) -> tuple[np.ndarray, np.ndarray]:
    raw = np.hypot(np.hypot(seg_vecs[:, 0], seg_vecs[:, 1]), seg_vecs[:, 2])
    if seg_eps <= 0.0:
        dvec = np.zeros_like(seg_vecs)
        nonzero = raw > 0.0
        if np.any(nonzero):
            dvec[nonzero] = seg_vecs[nonzero] / raw[nonzero, None]
        return raw, dvec
    seg_len = raw.copy()
    dvec = np.zeros_like(seg_vecs)
    small = raw < seg_eps
    if np.any(small):
        r_small = raw[small]
        ratio = r_small / seg_eps
        seg_len[small] = r_small * ratio * (2.0 - ratio)
        dvec[small] = (seg_vecs[small] / seg_eps) * (4.0 - 3.0 * ratio)[:, None]
    large = ~small
    if np.any(large):
        dvec[large] = seg_vecs[large] / raw[large, None]
    return seg_len, dvec


def _turnback_gate_and_partials(
    pair_distances: np.ndarray, periodic_arc: np.ndarray, eta: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    c0 = 0.30
    c1 = 0.50
    span = c1 - c0
    if eta <= 0.0:
        q = np.asarray(pair_distances, dtype=float)
        b = np.asarray(periodic_arc, dtype=float)
        need_div = (b > 0.0) & (q < b)
        u = np.ones(np.broadcast_shapes(q.shape, b.shape), dtype=float)
        if np.any(need_div):
            np.divide(q, b, out=u, where=need_div)
    else:
        q = np.hypot(pair_distances, eta)
        b = periodic_arc + eta
        need_div = q < b
        u = np.ones(np.broadcast_shapes(q.shape, b.shape), dtype=float)
        if np.any(need_div):
            np.divide(q, b, out=u, where=need_div)
    t = np.clip((u - c0) / span, 0.0, 1.0)
    gate = t * t * (3.0 - 2.0 * t)
    dg_du = np.zeros_like(u)
    mid = (u > c0) & (u < c1)
    if np.any(mid):
        tm = t[mid]
        dg_du[mid] = (6.0 * tm * (1.0 - tm)) / span
    return gate, dg_du, q, b, u


def _arc_shield_and_partials(
    w_eff: float, periodic_arc: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if w_eff <= 0.0:
        zeros = np.zeros_like(periodic_arc)
        return zeros, zeros, zeros
    c = 0.05
    delta = c * w_eff
    u = w_eff - periodic_arc
    sh = np.zeros_like(periodic_arc)
    dsh_dw = np.zeros_like(periodic_arc)
    dsh_da = np.zeros_like(periodic_arc)
    mid = (u > 0.0) & (u < delta)
    if np.any(mid):
        u_mid = u[mid]
        q_mid = u_mid / delta
        sh[mid] = 0.5 * u_mid * q_mid
        dsh_da[mid] = -q_mid
        dsh_dw[mid] = q_mid * (1.0 - 0.5 * c * q_mid)
    hi = u >= delta
    if np.any(hi):
        sh[hi] = u[hi] - 0.5 * delta
        dsh_da[hi] = -1.0
        dsh_dw[hi] = 1.0 - 0.5 * c
    return sh, dsh_dw, dsh_da


def _build_sum_tree(values: np.ndarray) -> tuple[np.ndarray, int]:
    n = len(values)
    size = 1
    while size < n:
        size <<= 1
    tree = np.zeros(2 * size, dtype=float)
    if n > 0:
        tree[size : size + n] = values
    step = size >> 1
    while step > 0:
        tree[step : 2 * step] = (
            tree[2 * step : 4 * step : 2] + tree[2 * step + 1 : 4 * step : 2]
        )
        step >>= 1
    return tree, size


def _query_sum_tree(
    tree: np.ndarray, size: int, left: np.ndarray, right: np.ndarray
) -> np.ndarray:
    n_queries = len(left)
    if n_queries == 0:
        return np.zeros(0, dtype=float)
    l_idx = np.asarray(left, dtype=np.intp) + size
    r_idx = np.asarray(right, dtype=np.intp) + size
    total = np.zeros(n_queries, dtype=float)
    while True:
        active = l_idx < r_idx
        if not np.any(active):
            break
        odd_l = active & ((l_idx & 1) == 1)
        if np.any(odd_l):
            total[odd_l] += tree[l_idx[odd_l]]
            l_idx[odd_l] += 1
        odd_r = active & ((r_idx & 1) == 1)
        if np.any(odd_r):
            r_idx[odd_r] -= 1
            total[odd_r] += tree[r_idx[odd_r]]
        l_idx >>= 1
        r_idx >>= 1
    return total


def _exact_sqrt_fraction(val: Fraction) -> float:
    if val <= 0:
        return 0.0
    num = val.numerator
    den = val.denominator
    shift = (num.bit_length() - den.bit_length()) & ~1
    if shift > 0:
        scaled = num / (den << shift)
    elif shift < 0:
        scaled = (num << (-shift)) / den
    else:
        scaled = num / den
    result = math.ldexp(math.sqrt(scaled), shift >> 1)
    if result == 0.0:
        return math.nextafter(0.0, 1.0)
    return result


def _exact_segment_pair_qp(
    p0_f, p1_f, q0_f, q1_f
) -> tuple[Fraction, Fraction, Fraction, list[tuple[Fraction, Fraction]]]:
    zero = Fraction(0)
    one = Fraction(1)
    p0 = (Fraction(float(p0_f[0])), Fraction(float(p0_f[1])), Fraction(float(p0_f[2])))
    p1 = (Fraction(float(p1_f[0])), Fraction(float(p1_f[1])), Fraction(float(p1_f[2])))
    q0 = (Fraction(float(q0_f[0])), Fraction(float(q0_f[1])), Fraction(float(q0_f[2])))
    q1 = (Fraction(float(q1_f[0])), Fraction(float(q1_f[1])), Fraction(float(q1_f[2])))
    d1 = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
    d2 = (q1[0] - q0[0], q1[1] - q0[1], q1[2] - q0[2])
    r = (p0[0] - q0[0], p0[1] - q0[1], p0[2] - q0[2])

    def _dot(u, v):
        return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]

    def _dist2(s_val: Fraction, t_val: Fraction) -> Fraction:
        wx = r[0] + s_val * d1[0] - t_val * d2[0]
        wy = r[1] + s_val * d1[1] - t_val * d2[1]
        wz = r[2] + s_val * d1[2] - t_val * d2[2]
        return wx * wx + wy * wy + wz * wz

    def _clip01(val: Fraction) -> Fraction:
        if val <= zero:
            return zero
        if val >= one:
            return one
        return val

    a = _dot(d1, d1)
    e = _dot(d2, d2)
    b = _dot(d1, d2)
    c = _dot(d1, r)
    f = _dot(d2, r)

    if a == zero and e == zero:
        d2_val = _dot(r, r)
        return d2_val, zero, zero, ([(zero, zero)] if d2_val == zero else [])
    if a == zero:
        t_star = _clip01(f / e)
        d2_val = _dist2(zero, t_star)
        return d2_val, zero, t_star, ([(zero, t_star)] if d2_val == zero else [])
    if e == zero:
        s_star = _clip01(-c / a)
        d2_val = _dist2(s_star, zero)
        return d2_val, s_star, zero, ([(s_star, zero)] if d2_val == zero else [])

    det = a * e - b * b
    if det > zero:
        s_num = b * f - c * e
        t_num = a * f - b * c
        if zero <= s_num <= det and zero <= t_num <= det:
            s_star = s_num / det
            t_star = t_num / det
            d2_val = _dist2(s_star, t_star)
            return d2_val, s_star, t_star, ([(s_star, t_star)] if d2_val == zero else [])
        candidates = (
            (zero, _clip01(f / e)),
            (one, _clip01((f + b) / e)),
            (_clip01(-c / a), zero),
            (_clip01((b - c) / a), one),
        )
        best_s, best_t = candidates[0]
        best_d2 = _dist2(best_s, best_t)
        for cand_s, cand_t in candidates[1:]:
            cand_d2 = _dist2(cand_s, cand_t)
            if cand_d2 < best_d2:
                best_d2 = cand_d2
                best_s = cand_s
                best_t = cand_t
        return best_d2, best_s, best_t, ([(best_s, best_t)] if best_d2 == zero else [])

    u0 = -c / a
    u1 = (b - c) / a
    u_lo = u0 if u0 <= u1 else u1
    u_hi = u1 if u0 <= u1 else u0
    s_lo = zero if u_lo <= zero else u_lo
    s_hi = one if u_hi >= one else u_hi
    if s_lo <= s_hi:
        t_lo = _clip01((a * s_lo + c) / b)
        t_hi = _clip01((a * s_hi + c) / b)
        d2_val = _dist2(s_lo, t_lo)
        if d2_val == zero:
            endpoints = (
                [(s_lo, t_lo)]
                if (s_lo == s_hi and t_lo == t_hi)
                else [(s_lo, t_lo), (s_hi, t_hi)]
            )
            return zero, s_lo, t_lo, endpoints
        return d2_val, s_lo, t_lo, []
    if u_hi < zero:
        t_star = zero if u0 >= u1 else one
        return _dist2(zero, t_star), zero, t_star, []
    t_star = zero if u0 <= u1 else one
    return _dist2(one, t_star), one, t_star, []


def _segment_pair_distances_and_params_core(
    p0,
    p1,
    q0,
    q1,
    *,
    active_mask=None,
    return_exact_map: bool = False,
    return_exact_candidates: bool = False,
):
    p0_orig, p1_orig, q0_orig, q1_orig = (
        np.asarray(points, dtype=float) for points in (p0, p1, q0, q1)
    )
    shape = np.broadcast_shapes(
        p0_orig.shape[:-1], p1_orig.shape[:-1], q0_orig.shape[:-1], q1_orig.shape[:-1]
    )
    if np.prod(shape, dtype=int) == 0:
        zeros = np.zeros(shape)
        if return_exact_candidates:
            return zeros, zeros.copy(), zeros.copy(), np.zeros(shape, dtype=bool), zeros.copy()
        if return_exact_map:
            return zeros, zeros.copy(), zeros.copy(), {}
        return zeros, zeros.copy(), zeros.copy()
    full_shape = shape + (3,)
    p0_b, p1_b, q0_b, q1_b = (
        np.broadcast_to(points, full_shape)
        for points in (p0_orig, p1_orig, q0_orig, q1_orig)
    )
    d1 = p1_b - p0_b
    d2 = q1_b - q0_b
    r = p0_b - q0_b
    d1_inf = np.max(np.abs(d1), axis=-1)
    d2_inf = np.max(np.abs(d2), axis=-1)
    scale = np.maximum.reduce([d1_inf, d2_inf, np.max(np.abs(r), axis=-1)])
    nonzero = scale > 0.0
    divisor = np.where(nonzero, scale, 1.0)[..., None]
    d1 = d1 / divisor
    d2 = d2 / divisor
    r = r / divisor
    del divisor, nonzero
    a = np.einsum("...i,...i->...", d1, d1)
    e = np.einsum("...i,...i->...", d2, d2)
    c = np.einsum("...i,...i->...", d1, r)
    f = np.einsum("...i,...i->...", d2, r)
    a_zero = a <= 0.0
    e_zero = e <= 0.0
    a_safe = np.where(a_zero, 1.0, a)
    e_safe = np.where(e_zero, 1.0, e)

    best_s = np.zeros(shape, dtype=float)
    best_t = np.where(e_zero, 0.0, np.clip(f / e_safe, 0.0, 1.0))
    diff = r - best_t[..., None] * d2
    best_d2 = np.einsum("...i,...i->...", diff, diff)
    del diff

    r_p1 = r + d1
    t_c = np.where(
        e_zero,
        0.0,
        np.clip(np.einsum("...i,...i->...", d2, r_p1) / e_safe, 0.0, 1.0),
    )
    diff = r_p1 - t_c[..., None] * d2
    d2_c = np.einsum("...i,...i->...", diff, diff)
    better = (~a_zero) & (d2_c < best_d2)
    best_d2 = np.where(better, d2_c, best_d2)
    best_s = np.where(better, 1.0, best_s)
    best_t = np.where(better, t_c, best_t)
    del r_p1, t_c, diff, d2_c, better

    s_c = np.where(a_zero, 0.0, np.clip(-c / a_safe, 0.0, 1.0))
    diff = r + s_c[..., None] * d1
    d2_c = np.einsum("...i,...i->...", diff, diff)
    better = (~a_zero) & (d2_c < best_d2)
    best_d2 = np.where(better, d2_c, best_d2)
    best_s = np.where(better, s_c, best_s)
    best_t = np.where(better, 0.0, best_t)
    del s_c, diff, d2_c, better

    r_q1 = r - d2
    s_c = np.where(
        a_zero,
        0.0,
        np.clip(-np.einsum("...i,...i->...", d1, r_q1) / a_safe, 0.0, 1.0),
    )
    diff = r_q1 + s_c[..., None] * d1
    d2_c = np.einsum("...i,...i->...", diff, diff)
    better = (~e_zero) & (d2_c < best_d2)
    best_d2 = np.where(better, d2_c, best_d2)
    best_s = np.where(better, s_c, best_s)
    best_t = np.where(better, 1.0, best_t)
    del r_q1, s_c, diff, d2_c, better, c, f

    cross = np.cross(d1, d2)
    cross_scale = np.max(np.abs(cross), axis=-1)
    valid = (~a_zero) & (~e_zero) & (cross_scale > 0.0)
    if np.any(valid):
        n_hat = cross / np.where(valid, cross_scale, 1.0)[..., None]
        n_dot_n = np.einsum("...i,...i->...", n_hat, n_hat)
        denom = cross_scale * n_dot_n
        s_dot = np.einsum("...i,...i->...", np.cross(d2, r), n_hat)
        t_dot = np.einsum("...i,...i->...", np.cross(d1, r), n_hat)
        in_box = (
            valid
            & (denom > 0.0)
            & (s_dot >= 0.0)
            & (s_dot <= denom)
            & (t_dot >= 0.0)
            & (t_dot <= denom)
        )
        if np.any(in_box):
            s_int = np.divide(
                s_dot, denom, out=np.zeros(shape, dtype=float), where=in_box
            )
            t_int = np.divide(
                t_dot, denom, out=np.zeros(shape, dtype=float), where=in_box
            )
            diff = r + s_int[..., None] * d1 - t_int[..., None] * d2
            d2_int = np.einsum("...i,...i->...", diff, diff)
            better = in_box & (d2_int <= best_d2)
            best_d2 = np.where(better, d2_int, best_d2)
            best_s = np.where(better, s_int, best_s)
            best_t = np.where(better, t_int, best_t)
            del s_int, t_int, diff, d2_int, better
        del n_hat, n_dot_n, denom, s_dot, t_dot, in_box

    distances = np.array(scale * np.sqrt(np.maximum(best_d2, 0.0)), dtype=float)
    best_s = np.array(best_s, dtype=float)
    best_t = np.array(best_t, dtype=float)

    both_point = (d1_inf == 0.0) & (d2_inf == 0.0)
    max_ae = np.maximum(a, e)
    min_ae = np.minimum(a, e)
    cross_sq = cross_scale * cross_scale
    sin2_proxy = np.divide(
        cross_sq,
        a_safe * e_safe,
        out=np.zeros(shape, dtype=float),
        where=(~a_zero) & (~e_zero),
    )
    needs_exact = (~both_point) & (
        (best_d2 <= 1.0e-10 * max_ae)
        | (
            (~a_zero)
            & (~e_zero)
            & (sin2_proxy <= 1.0e-6)
            & (best_d2 <= 1.0e12 * min_ae * np.maximum(sin2_proxy, 1.0e-20))
        )
        | (a_zero & (d1_inf > 0.0))
        | (e_zero & (d2_inf > 0.0))
    )
    if active_mask is not None:
        needs_exact = needs_exact & np.asarray(active_mask, dtype=bool)

    if return_exact_candidates:
        p_min = np.minimum(p0_orig, p1_orig)
        p_max = np.maximum(p0_orig, p1_orig)
        q_min = np.minimum(q0_orig, q1_orig)
        q_max = np.maximum(q0_orig, q1_orig)
        gx = np.maximum(0.0, np.maximum(p_min[..., 0] - q_max[..., 0], q_min[..., 0] - p_max[..., 0]))
        gy = np.maximum(0.0, np.maximum(p_min[..., 1] - q_max[..., 1], q_min[..., 1] - p_max[..., 1]))
        gz = np.maximum(0.0, np.maximum(p_min[..., 2] - q_max[..., 2], q_min[..., 2] - p_max[..., 2]))
        raw_aabb_lb = np.hypot(np.hypot(gx, gy), gz)
        # The hypot of a subnormal gap vector can round up past its exact length, and the
        # relative safety factor does not shrink a subnormal, so such gaps give no bound.
        dist_lb = np.where(
            raw_aabb_lb > _SUBNORMAL_LB_CUTOFF, (1.0 - 1.0e-12) * raw_aabb_lb, 0.0
        )
        del gx, gy, gz, p_min, p_max, q_min, q_max, raw_aabb_lb

        if np.any(needs_exact):
            ex_idx = np.nonzero(needs_exact)
            n_ex = len(ex_idx[0])
            sep_vals = np.empty(n_ex, dtype=float)
            chunk = 8192
            for start in range(0, n_ex, chunk):
                stop = min(start + chunk, n_ex)
                sl = tuple(arr[start:stop] for arr in ex_idx)
                sep_vals[start:stop] = _separating_axis_lb_chunk(
                    p0_b[sl],
                    p1_b[sl],
                    q0_b[sl],
                    q1_b[sl],
                    best_s[sl],
                    best_t[sl],
                    cross[sl],
                    distances[sl],
                )
            dist_lb[ex_idx] = np.maximum(dist_lb[ex_idx], sep_vals)
            del ex_idx, sep_vals

        del cross, cross_scale, valid, a_zero, e_zero, a, e, a_safe, e_safe, d1, d2, r
        return distances, best_s, best_t, needs_exact, dist_lb

    exact_map: dict[
        tuple[int, ...],
        tuple[Fraction, Fraction, Fraction, list[tuple[Fraction, Fraction]]],
    ] = {}
    if np.any(needs_exact):
        indices = np.argwhere(needs_exact)
        for idx_arr in indices:
            idx = tuple(int(v) for v in idx_arr)
            d2_ex, s_ex, t_ex, overlap = _exact_segment_pair_qp(
                p0_b[idx], p1_b[idx], q0_b[idx], q1_b[idx]
            )
            distances[idx] = _exact_sqrt_fraction(d2_ex)
            best_s[idx] = float(s_ex)
            best_t[idx] = float(t_ex)
            if return_exact_map:
                exact_map[idx] = (d2_ex, s_ex, t_ex, overlap)

    del cross, cross_scale, valid, a_zero, e_zero, a, e, a_safe, e_safe, d1, d2, r
    if return_exact_map:
        return distances, best_s, best_t, exact_map
    return distances, best_s, best_t


def _segment_pair_distances_and_params(p0, p1, q0, q1):
    return _segment_pair_distances_and_params_core(p0, p1, q0, q1)


def _segment_pair_distances(p0, p1, q0, q1):
    distances, _s, _t = _segment_pair_distances_and_params(p0, p1, q0, q1)
    return distances


def _level_endpoint_residual(
    a0,
    a1,
    da,
    len_a,
    a_pos,
    len_a_safe,
    b0,
    b1,
    db,
    len_b,
    b_pos,
    len_b_safe,
    d_a,
    d_b,
    *,
    a1_exact=None,
    b1_exact=None,
    da_lo=None,
    db_lo=None,
    len_a_lo=None,
    len_b_lo=None,
    d_a_lo=None,
    d_b_lo=None,
):
    n_pairs = len(d_a)
    zeros = np.zeros(n_pairs, dtype=float)
    dal = zeros if d_a_lo is None else d_a_lo
    dbl = zeros if d_b_lo is None else d_b_lo
    lal = zeros if len_a_lo is None else len_a_lo
    lbl = zeros if len_b_lo is None else len_b_lo

    near_a1 = a_pos & (d_a > 0.5 * len_a)
    if a1_exact is not None:
        near_a1 = near_a1 & a1_exact
    near_b1 = b_pos & (d_b > 0.5 * len_b)
    if b1_exact is not None:
        near_b1 = near_b1 & b1_exact
    a_ref = np.where(near_a1[:, None], a1, a0)
    b_ref = np.where(near_b1[:, None], b1, b0)

    rem_a_hi, rem_a_lo = _two_diff(len_a, d_a)
    rem_a_lo = rem_a_lo + lal - dal
    past_a = (rem_a_hi + rem_a_lo) < 0.0
    rem_a_hi = np.where(past_a, 0.0, rem_a_hi)
    rem_a_lo = np.where(past_a, 0.0, rem_a_lo)

    rem_b_hi, rem_b_lo = _two_diff(len_b, d_b)
    rem_b_lo = rem_b_lo + lbl - dbl
    past_b = (rem_b_hi + rem_b_lo) < 0.0
    rem_b_hi = np.where(past_b, 0.0, rem_b_hi)
    rem_b_lo = np.where(past_b, 0.0, rem_b_lo)

    num_a_hi = np.where(near_a1, -rem_a_hi, d_a)
    num_a_lo = np.where(near_a1, -rem_a_lo, dal)
    num_b_hi = np.where(near_b1, -rem_b_hi, d_b)
    num_b_lo = np.where(near_b1, -rem_b_lo, dbl)

    off_a_hi = np.where(a_pos, num_a_hi / len_a_safe, 0.0)
    pa_hi, pa_lo = _two_prod(off_a_hi, len_a_safe)
    off_a_lo = np.where(
        a_pos,
        ((num_a_hi - pa_hi) - pa_lo + num_a_lo - off_a_hi * lal) / len_a_safe,
        0.0,
    )

    off_b_hi = np.where(b_pos, num_b_hi / len_b_safe, 0.0)
    pb_hi, pb_lo = _two_prod(off_b_hi, len_b_safe)
    off_b_lo = np.where(
        b_pos,
        ((num_b_hi - pb_hi) - pb_lo + num_b_lo - off_b_hi * lbl) / len_b_safe,
        0.0,
    )

    ab_hi, ab_lo = _two_diff(a_ref, b_ref)
    sa_hi, sa_lo = _two_prod(off_a_hi[:, None], da)
    sb_hi, sb_lo = _two_prod(off_b_hi[:, None], db)
    s1, e1 = _two_sum(ab_hi, sa_hi)
    s2, e2 = _two_diff(s1, sb_hi)
    extra = (
        e1
        + e2
        + ab_lo
        + sa_lo
        - sb_lo
        + off_a_lo[:, None] * da
        - off_b_lo[:, None] * db
    )
    if da_lo is not None:
        extra = extra + off_a_hi[:, None] * da_lo
    if db_lo is not None:
        extra = extra - off_b_hi[:, None] * db_lo
    return _two_sum(s2, extra)


def _min_distances_on_arc_level_set(
    a0, da, len_a, b0, db, len_b, delta, *, a1=None, b1=None
):
    n_pairs = len(delta)
    if n_pairs == 0:
        return np.zeros(0, dtype=float)
    chunk_size = 4096
    if n_pairs > chunk_size:
        out = np.empty(n_pairs, dtype=float)
        for start in range(0, n_pairs, chunk_size):
            stop = min(start + chunk_size, n_pairs)
            out[start:stop] = _min_distances_on_arc_level_set(
                a0[start:stop],
                da[start:stop],
                len_a[start:stop],
                b0[start:stop],
                db[start:stop],
                len_b[start:stop],
                delta[start:stop],
                a1=None if a1 is None else a1[start:stop],
                b1=None if b1 is None else b1[start:stop],
            )
        return out
    a_pos = len_a > 0.0
    b_pos = len_b > 0.0
    len_a_safe = np.where(a_pos, len_a, 1.0)
    len_b_safe = np.where(b_pos, len_b, 1.0)
    if a1 is None:
        a1_arr, a1_err = _two_sum(a0, da)
        a1_exact = np.all(a1_err == 0.0, axis=-1)
        da_lo = None
        len_a_lo = np.zeros(n_pairs, dtype=float)
    else:
        a1_arr = a1
        a1_exact = None
        da_hi_ex, da_lo = _two_diff(a1_arr, a0)
        len_a_lo = np.where(
            a_pos, np.einsum("ij,ij->i", da_hi_ex, da_lo) / len_a_safe, 0.0
        )
    if b1 is None:
        b1_arr, b1_err = _two_sum(b0, db)
        b1_exact = np.all(b1_err == 0.0, axis=-1)
        db_lo = None
        len_b_lo = np.zeros(n_pairs, dtype=float)
    else:
        b1_arr = b1
        b1_exact = None
        db_hi_ex, db_lo = _two_diff(b1_arr, b0)
        len_b_lo = np.where(
            b_pos, np.einsum("ij,ij->i", db_hi_ex, db_lo) / len_b_safe, 0.0
        )

    le_a = delta <= len_a
    le_b = delta <= len_b
    c1 = le_a & le_b
    c2 = (~le_b) & le_a
    c3 = (~le_a) & le_b
    c4 = (~le_a) & (~le_b)

    w0_hi = np.zeros((n_pairs, 3), dtype=float)
    w0_lo = np.zeros((n_pairs, 3), dtype=float)
    w1_hi = np.zeros((n_pairs, 3), dtype=float)
    w1_lo = np.zeros((n_pairs, 3), dtype=float)

    def _endpoint_res(mask, d_a_m, d_b_m, *, d_a_lo_m=None, d_b_lo_m=None):
        return _level_endpoint_residual(
            a0[mask],
            a1_arr[mask],
            da[mask],
            len_a[mask],
            a_pos[mask],
            len_a_safe[mask],
            b0[mask],
            b1_arr[mask],
            db[mask],
            len_b[mask],
            b_pos[mask],
            len_b_safe[mask],
            d_a_m,
            d_b_m,
            a1_exact=None if a1_exact is None else a1_exact[mask],
            b1_exact=None if b1_exact is None else b1_exact[mask],
            da_lo=None if da_lo is None else da_lo[mask],
            db_lo=None if db_lo is None else db_lo[mask],
            len_a_lo=len_a_lo[mask],
            len_b_lo=len_b_lo[mask],
            d_a_lo=d_a_lo_m,
            d_b_lo=d_b_lo_m,
        )

    if np.any(c1):
        zeros_c = np.zeros(int(np.sum(c1)), dtype=float)
        d_c = delta[c1]
        w0_hi[c1], w0_lo[c1] = _endpoint_res(c1, zeros_c, d_c)
        w1_hi[c1], w1_lo[c1] = _endpoint_res(c1, d_c, zeros_c)

    if np.any(c2):
        zeros_c = np.zeros(int(np.sum(c2)), dtype=float)
        d_c = delta[c2]
        lb_c = len_b[c2]
        lbl_c = len_b_lo[c2]
        w0_hi[c2], w0_lo[c2] = _endpoint_res(c2, d_c, zeros_c)
        da1_hi, da1_lo = _two_diff(d_c, lb_c)
        da1_lo = da1_lo - lbl_c
        w1_hi[c2], w1_lo[c2] = _endpoint_res(
            c2, da1_hi, lb_c, d_a_lo_m=da1_lo, d_b_lo_m=lbl_c
        )

    if np.any(c3):
        zeros_c = np.zeros(int(np.sum(c3)), dtype=float)
        d_c = delta[c3]
        la_c = len_a[c3]
        lal_c = len_a_lo[c3]
        w0_hi[c3], w0_lo[c3] = _endpoint_res(c3, zeros_c, d_c)
        db1_hi, db1_lo = _two_diff(d_c, la_c)
        db1_lo = db1_lo - lal_c
        w1_hi[c3], w1_lo[c3] = _endpoint_res(
            c3, la_c, db1_hi, d_a_lo_m=lal_c, d_b_lo_m=db1_lo
        )

    if np.any(c4):
        d_c = delta[c4]
        la_c = len_a[c4]
        lb_c = len_b[c4]
        lal_c = len_a_lo[c4]
        lbl_c = len_b_lo[c4]
        db0_hi, db0_lo = _two_diff(d_c, la_c)
        db0_lo = db0_lo - lal_c
        w0_hi[c4], w0_lo[c4] = _endpoint_res(
            c4, la_c, db0_hi, d_a_lo_m=lal_c, d_b_lo_m=db0_lo
        )
        da1_hi, da1_lo = _two_diff(d_c, lb_c)
        da1_lo = da1_lo - lbl_c
        w1_hi[c4], w1_lo[c4] = _endpoint_res(
            c4, da1_hi, lb_c, d_a_lo_m=da1_lo, d_b_lo_m=lbl_c
        )

    dw_hi, dw_e = _two_diff(w1_hi, w0_hi)
    dw_hi, dw_lo = _two_sum(dw_hi, dw_e + (w1_lo - w0_lo))
    d_w0 = np.hypot(np.hypot(w0_hi[:, 0], w0_hi[:, 1]), w0_hi[:, 2])
    d_w1 = np.hypot(np.hypot(w1_hi[:, 0], w1_hi[:, 1]), w1_hi[:, 2])
    d_end = np.minimum(d_w0, d_w1)
    use_w1 = d_w1 < d_w0
    wb_hi = np.where(use_w1[:, None], w1_hi, w0_hi)
    wb_lo = np.where(use_w1[:, None], w1_lo, w0_lo)
    st_hi = np.where(use_w1[:, None], -dw_hi, dw_hi)
    st_lo = np.where(use_w1[:, None], -dw_lo, dw_lo)

    scale = np.maximum(np.max(np.abs(wb_hi), axis=-1), np.max(np.abs(st_hi), axis=-1))
    nonzero = scale > 0.0
    _, exp_s = np.frexp(np.where(nonzero, scale, 1.0))
    shift = np.clip(exp_s, -1000, 1000)
    inv_pow2 = np.ldexp(np.ones(n_pairs, dtype=float), -shift)[:, None]
    scale_pow2 = np.ldexp(np.ones(n_pairs, dtype=float), shift)
    w_s_hi = wb_hi * inv_pow2
    w_s_lo = wb_lo * inv_pow2
    s_s_hi = st_hi * inv_pow2
    s_s_lo = st_lo * inv_pow2
    dw2 = np.einsum("ij,ij->i", s_s_hi, s_s_hi)
    num = -(
        np.einsum("ij,ij->i", w_s_hi, s_s_hi)
        + np.einsum("ij,ij->i", w_s_lo, s_s_hi)
        + np.einsum("ij,ij->i", w_s_hi, s_s_lo)
    )
    interior = nonzero & (dw2 > 0.0) & (num > 0.0) & (num < dw2)
    out = d_end.copy()
    if np.any(interior):
        wi_hi = w_s_hi[interior]
        wi_lo = w_s_lo[interior]
        si_hi = s_s_hi[interior]
        si_lo = s_s_lo[interior]
        cx = _comp_det2(
            wi_hi[:, 1], wi_lo[:, 1], si_hi[:, 2], si_lo[:, 2],
            wi_hi[:, 2], wi_lo[:, 2], si_hi[:, 1], si_lo[:, 1],
        )
        cy = _comp_det2(
            wi_hi[:, 2], wi_lo[:, 2], si_hi[:, 0], si_lo[:, 0],
            wi_hi[:, 0], wi_lo[:, 0], si_hi[:, 2], si_lo[:, 2],
        )
        cz = _comp_det2(
            wi_hi[:, 0], wi_lo[:, 0], si_hi[:, 1], si_lo[:, 1],
            wi_hi[:, 1], wi_lo[:, 1], si_hi[:, 0], si_lo[:, 0],
        )
        cross_norm = np.hypot(np.hypot(cx, cy), cz)
        st_norm = np.hypot(np.hypot(si_hi[:, 0], si_hi[:, 1]), si_hi[:, 2])
        d_int = scale_pow2[interior] * (cross_norm / st_norm)
        out[interior] = np.minimum(d_end[interior], d_int)
    return out


def _min_distance_on_arc_level_set(a0, da, len_a, b0, db, len_b, delta, *, a1=None, b1=None):
    if len(delta) == 0:
        return np.inf
    return float(
        np.min(
            _min_distances_on_arc_level_set(
                a0, da, len_a, b0, db, len_b, delta, a1=a1, b1=b1
            )
        )
    )


def _eval_shielded_objective(
    dists: np.ndarray, arc: np.ndarray, w_eff: float, gate_eta: float
) -> np.ndarray:
    if w_eff <= 0.0:
        return np.asarray(dists, dtype=float)
    sh, _dsh_dw, _dsh_da = _arc_shield_and_partials(w_eff, arc)
    gate, _dg_du, _q, _b, _u = _turnback_gate_and_partials(dists, arc, gate_eta)
    return dists + sh * gate


def _min_ratio_on_linear_piece(
    a1: np.ndarray,
    a2: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    slope: np.ndarray,
    gate_eta: float,
) -> np.ndarray:
    if gate_eta <= 0.0:
        u1 = np.where((a1 > 0.0) & (d1 < a1), np.divide(d1, a1, out=np.ones_like(d1), where=a1 > 0.0), 1.0)
        u2 = np.where((a2 > 0.0) & (d2 < a2), np.divide(d2, a2, out=np.ones_like(d2), where=a2 > 0.0), 1.0)
        return np.minimum(u1, u2)
    y1 = a1 + gate_eta
    y2 = a2 + gate_eta
    u1 = np.hypot(d1, gate_eta) / y1
    u2 = np.hypot(d2, gate_eta) / y2
    u_min = np.minimum(u1, u2)
    c0 = d1 - slope * y1
    prod = slope * c0
    has_stat = prod < 0.0
    if np.any(has_stat):
        c0_h = c0[has_stat]
        s_h = slope[has_stat]
        y1_h = y1[has_stat]
        y2_h = y2[has_stat]
        y_star = (c0_h * c0_h + gate_eta * gate_eta) / (-s_h * c0_h)
        in_seg = (y_star > y1_h) & (y_star < y2_h)
        if np.any(in_seg):
            ys = y_star[in_seg]
            ds = np.maximum(d1[has_stat][in_seg] + s_h[in_seg] * (ys - y1_h[in_seg]), 0.0)
            us = np.hypot(ds, gate_eta) / ys
            sub_idx = np.nonzero(has_stat)[0][in_seg]
            u_min[sub_idx] = np.minimum(u_min[sub_idx], us)
    return u_min


def _min_linear_plus_shield(
    a1: np.ndarray,
    a2: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    slope: np.ndarray,
    m_g: np.ndarray,
    w_eff: float,
) -> np.ndarray:
    sh1, _, _ = _arc_shield_and_partials(w_eff, a1)
    sh2, _, _ = _arc_shield_and_partials(w_eff, a2)
    best = np.minimum(d1 + m_g * sh1, d2 + m_g * sh2)
    if w_eff <= 0.0:
        return best
    join = 0.95 * w_eff
    q_lo = np.maximum(a1, join)
    q_hi = np.minimum(a2, w_eff)
    in_quad = (q_hi > q_lo) & (m_g > 0.0)
    if np.any(in_quad):
        s_q = slope[in_quad]
        mg_q = m_g[in_quad]
        a_star = w_eff * (1.0 - 0.05 * (s_q / mg_q))
        a_star = np.clip(a_star, q_lo[in_quad], q_hi[in_quad])
        d_star = np.maximum(d1[in_quad] + s_q * (a_star - a1[in_quad]), 0.0)
        sh_star, _, _ = _arc_shield_and_partials(w_eff, a_star)
        val_star = d_star + mg_q * sh_star
        best[in_quad] = np.minimum(best[in_quad], val_star)
    straddles = (a1 < join) & (a2 > join)
    if np.any(straddles):
        d_join = np.maximum(d1[straddles] + slope[straddles] * (join - a1[straddles]), 0.0)
        sh_join = np.full(int(np.sum(straddles)), 0.025 * w_eff, dtype=float)
        best[straddles] = np.minimum(best[straddles], d_join + m_g[straddles] * sh_join)
    return best


def _concave_piece_lower_bound(
    a1: np.ndarray,
    a2: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    f1: np.ndarray,
    f2: np.ndarray,
    slope: np.ndarray,
    w_eff: float,
    gate_eta: float,
) -> np.ndarray:
    lb = np.full_like(f1, -np.inf)
    h = np.maximum(a2 - a1, 0.0)
    y1 = a1 + gate_eta
    zero_h = h <= 0.0
    if np.any(zero_h):
        lb[zero_h] = np.minimum(f1[zero_h], f2[zero_h])
    # A piece that starts closer than _SUBNORMAL_LB_CUTOFF to the shield origin would
    # overflow the ratios below into inf * 0; it gets no lower bound.
    ok = (~zero_h) & (y1 > _SUBNORMAL_LB_CUTOFF)
    if not np.any(ok):
        return lb
    h_o = h[ok]
    y1_o = y1[ok]
    d1_o = d1[ok]
    s_o = slope[ok]
    c_abs = np.abs(d1_o - s_o * y1_o) + 1.0e-14 * (d1_o + np.abs(s_o) * y1_o)
    num_c = c_abs + gate_eta
    r_c = num_c / y1_o
    r_hy = h_o / y1_o
    rc_hy = r_c * r_hy
    sh_1, _, _ = _arc_shield_and_partials(w_eff, a1[ok])
    term_s2 = np.where(a2[ok] > 0.95 * w_eff, (20.0 / w_eff) * h_o * h_o, 0.0)
    term_sp = 15.0 * rc_hy * h_o
    term_hpp = 150.0 * (rc_hy * rc_hy) * sh_1
    if gate_eta > 0.0:
        eta_ratio = np.minimum(1.0, gate_eta / (0.30 * y1_o))
        upp_eta = (10.0 / 3.0) * (s_o * eta_ratio * r_hy) ** 2
    else:
        upp_eta = 0.0
    term_upp = 7.5 * (upp_eta + 2.0 * rc_hy * r_hy) * sh_1
    m_pos_h2 = (1.0 + 1.0e-12) * (term_s2 + term_sp + term_hpp + term_upp)
    # With coordinates near COORDINATE_BOUND the squared ratios can still overflow, and an
    # infinite term times a zero shield leaves the curvature bound undefined; such a piece
    # gets no lower bound.
    fin = np.isfinite(m_pos_h2)
    f1_o = f1[ok]
    f2_o = f2[ok]
    df = np.abs(f2_o - f1_o)
    res = np.where(fin, np.minimum(f1_o, f2_o), -np.inf)
    in_quad = fin & (m_pos_h2 > 0.0) & (df < 0.5 * m_pos_h2)
    if np.any(in_quad):
        qm = m_pos_h2[in_quad]
        qdf = df[in_quad]
        res[in_quad] = (
            0.5 * (f1_o[in_quad] + f2_o[in_quad])
            - 0.125 * qm
            - 0.5 * qdf * (qdf / qm)
        )
    lb[ok] = np.where(fin, res - 1.0e-14 * np.maximum(f1_o, f2_o), -np.inf)
    return lb


def _shielded_interval_bounds(
    a_lo: np.ndarray,
    a_hi: np.ndarray,
    d_lo: np.ndarray,
    d_hi: np.ndarray,
    w_eff: float,
    gate_eta: float,
    s_lo: np.ndarray | None = None,
    s_hi: np.ndarray | None = None,
    f_lo: np.ndarray | None = None,
    f_hi: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    span = np.maximum(a_hi - a_lo, 0.0)
    pos_span = span > 0.0
    s_sec = np.where(
        pos_span,
        np.divide(d_hi - d_lo, span, out=np.zeros_like(d_lo), where=pos_span),
        0.0,
    )
    if s_lo is None:
        sl = np.where(d_hi >= d_lo, 0.0, -1.0)
    else:
        sl = np.clip(np.asarray(s_lo, dtype=float), -1.0, s_sec)
    if s_hi is None:
        sh = np.ones_like(d_lo)
    else:
        sh = np.clip(np.asarray(s_hi, dtype=float), s_sec, 1.0)

    ds_slope = sh - sl
    has_kink = pos_span & (ds_slope > 0.0)
    frac = np.where(
        has_kink,
        np.clip(
            np.divide(sh - s_sec, ds_slope, out=np.ones_like(d_lo), where=has_kink),
            0.0,
            1.0,
        ),
        1.0,
    )
    a_kink = a_lo + frac * span
    d_kink_raw = d_lo + sl * (a_kink - a_lo)
    d_kink_guard = np.where(
        sl < 0.0, 1.0e-14 * np.maximum(np.maximum(d_lo, d_hi), span), 0.0
    )
    d_kink_raw = d_kink_raw - d_kink_guard
    d_kink = np.maximum(d_kink_raw, 0.0)
    if w_eff <= 0.0:
        ones = np.ones_like(d_lo)
        return np.minimum(np.minimum(d_lo, d_hi), d_kink), ones, ones
    hits_zero = d_kink_raw < 0.0
    a_k1 = np.where(
        hits_zero,
        np.clip(
            a_lo - np.divide(d_lo, np.where(sl < 0.0, sl, -1.0)),
            a_lo,
            a_hi,
        ),
        a_kink,
    )
    a_k2 = np.where(
        hits_zero,
        np.clip(
            np.where(
                sh > 0.0,
                a_hi - np.divide(d_hi, np.where(sh > 0.0, sh, 1.0)),
                a_hi,
            ),
            a_k1,
            a_hi,
        ),
        a_kink,
    )

    u_min_1 = _min_ratio_on_linear_piece(a_lo, a_k1, d_lo, d_kink, sl, gate_eta)
    u_min_2 = _min_ratio_on_linear_piece(a_k2, a_hi, d_kink, d_hi, sh, gate_eta)
    u_min = np.minimum(u_min_1, u_min_2)
    if np.any(hits_zero):
        u_zero = (
            np.zeros_like(a_k2)
            if gate_eta <= 0.0
            else gate_eta / (a_k2 + gate_eta)
        )
        u_min = np.where(hits_zero, np.minimum(u_min, u_zero), u_min)
    u_min = u_min * (1.0 - 1.0e-12)

    if gate_eta <= 0.0:
        u_lo_e = np.where(
            (a_lo > 0.0) & (d_lo < a_lo),
            np.divide(d_lo, a_lo, out=np.ones_like(d_lo), where=a_lo > 0.0),
            1.0,
        )
        u_hi_e = np.where(
            (a_hi > 0.0) & (d_hi < a_hi),
            np.divide(d_hi, a_hi, out=np.ones_like(d_hi), where=a_hi > 0.0),
            1.0,
        )
        u_max = np.maximum(u_lo_e, u_hi_e) * (1.0 + 1.0e-12)
    else:
        u_lo_e = np.hypot(d_lo, gate_eta) / (a_lo + gate_eta)
        u_hi_e = np.hypot(d_hi, gate_eta) / (a_hi + gate_eta)
        u_max = np.maximum(u_lo_e, u_hi_e) * (1.0 + 1.0e-12)

    t = np.clip((u_min - 0.30) / 0.20, 0.0, 1.0)
    m_g = t * t * (3.0 - 2.0 * t)
    lb1 = _min_linear_plus_shield(a_lo, a_k1, d_lo, d_kink, sl, m_g, w_eff)
    lb2 = _min_linear_plus_shield(a_k2, a_hi, d_kink, d_hi, sh, m_g, w_eff)
    lb = np.minimum(lb1, lb2)
    if np.any(hits_zero):
        sh_k2, _, _ = _arc_shield_and_partials(w_eff, a_k2)
        lb = np.where(hits_zero, np.minimum(lb, m_g * sh_k2), lb)

    if f_lo is not None and f_hi is not None:
        use_conc = pos_span & (sl >= 0.0) & (a_lo + gate_eta > 0.0)
        if np.any(use_conc):
            f_kink = _eval_shielded_objective(
                d_kink[use_conc], a_kink[use_conc], w_eff, gate_eta
            )
            c_lb1 = _concave_piece_lower_bound(
                a_lo[use_conc],
                a_kink[use_conc],
                d_lo[use_conc],
                d_kink[use_conc],
                f_lo[use_conc],
                f_kink,
                sl[use_conc],
                w_eff,
                gate_eta,
            )
            c_lb2 = _concave_piece_lower_bound(
                a_kink[use_conc],
                a_hi[use_conc],
                d_kink[use_conc],
                d_hi[use_conc],
                f_kink,
                f_hi[use_conc],
                sh[use_conc],
                w_eff,
                gate_eta,
            )
            lb[use_conc] = np.maximum(lb[use_conc], np.minimum(c_lb1, c_lb2))

    return lb, u_min, u_max


def _minimize_convex_shielded_intervals(
    a0: np.ndarray,
    da: np.ndarray,
    len_a: np.ndarray,
    b0: np.ndarray,
    db: np.ndarray,
    len_b: np.ndarray,
    gap: np.ndarray,
    iv_pair: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    f_lo: np.ndarray,
    f_hi: np.ndarray,
    w_eff: float,
    gate_eta: float,
    best_min: float,
    rel_tol: float,
    *,
    a1: np.ndarray | None = None,
    b1: np.ndarray | None = None,
) -> float:
    if len(iv_pair) == 0 or best_min <= 0.0:
        return best_min
    inv_phi = 0.5 * (math.sqrt(5.0) - 1.0)
    inv_phi2 = 1.0 - inv_phi

    def _eval(pairs: np.ndarray, deltas: np.ndarray) -> np.ndarray:
        dists = _min_distances_on_arc_level_set(
            a0[pairs],
            da[pairs],
            len_a[pairs],
            b0[pairs],
            db[pairs],
            len_b[pairs],
            deltas,
            a1=None if a1 is None else a1[pairs],
            b1=None if b1 is None else b1[pairs],
        )
        return _eval_shielded_objective(dists, gap[pairs] + deltas, w_eff, gate_eta)

    def _eval_narrow_interior(
        pairs_n: np.ndarray, lo_n: np.ndarray, hi_n: np.ndarray, cur_best: float
    ) -> float:
        x_cur = np.nextafter(lo_n, hi_n)
        while len(pairs_n) > 0 and cur_best > 0.0:
            inside = x_cur < hi_n
            if not np.any(inside):
                break
            pairs_n = pairs_n[inside]
            hi_n = hi_n[inside]
            x_cur = x_cur[inside]
            vals = _eval(pairs_n, x_cur)
            cur_best = min(cur_best, float(np.min(vals)))
            x_cur = np.nextafter(x_cur, hi_n)
        return cur_best

    span = hi - lo
    x1 = lo + inv_phi2 * span
    x2 = lo + inv_phi * span
    valid = (x1 > lo) & (x2 > x1) & (hi > x2)
    if not np.all(valid):
        narrow = ~valid
        best_min = _eval_narrow_interior(
            iv_pair[narrow], lo[narrow], hi[narrow], best_min
        )
        if best_min <= 0.0 or not np.any(valid):
            return max(best_min, 0.0)
        iv_pair = iv_pair[valid]
        lo, hi = lo[valid], hi[valid]
        f_lo, f_hi = f_lo[valid], f_hi[valid]
        x1, x2 = x1[valid], x2[valid]
    f1 = _eval(iv_pair, x1)
    f2 = _eval(iv_pair, x2)
    best_min = min(best_min, float(np.min(f1)), float(np.min(f2)))
    if best_min <= 0.0:
        return 0.0

    while len(iv_pair) > 0 and best_min > 0.0:
        go_left = f1 <= f2
        dx_mid = x2 - x1
        lb_left = np.minimum(
            f1 - ((x1 - lo) / dx_mid) * np.maximum(f2 - f1, 0.0),
            f1 - (dx_mid / (x1 - lo)) * np.maximum(f_lo - f1, 0.0),
        )
        lb_right = np.minimum(
            f2 - ((hi - x2) / dx_mid) * np.maximum(f1 - f2, 0.0),
            f2 - (dx_mid / (hi - x2)) * np.maximum(f_hi - f2, 0.0),
        )
        lb = np.where(go_left, lb_left, lb_right)
        new_lo = np.where(go_left, lo, x1)
        new_hi = np.where(go_left, x2, hi)
        new_f_lo = np.where(go_left, f_lo, f1)
        new_f_hi = np.where(go_left, f2, f_hi)
        keep = lb < best_min * (1.0 - rel_tol)
        if not np.any(keep):
            break
        go_left = go_left[keep]
        iv_pair = iv_pair[keep]
        lo = new_lo[keep]
        hi = new_hi[keep]
        f_lo = new_f_lo[keep]
        f_hi = new_f_hi[keep]
        old_x1 = x1[keep]
        old_x2 = x2[keep]
        old_f1 = f1[keep]
        old_f2 = f2[keep]

        new_span = hi - lo
        cand_x1 = lo + inv_phi2 * new_span
        cand_x2 = lo + inv_phi * new_span
        x1 = np.where(go_left, cand_x1, old_x2)
        x2 = np.where(go_left, old_x1, cand_x2)
        valid = (x1 > lo) & (x2 > x1) & (hi > x2)
        if not np.all(valid):
            narrow = ~valid
            best_min = _eval_narrow_interior(
                iv_pair[narrow], lo[narrow], hi[narrow], best_min
            )
            if best_min <= 0.0 or not np.any(valid):
                break
            go_left = go_left[valid]
            iv_pair = iv_pair[valid]
            lo, hi = lo[valid], hi[valid]
            f_lo, f_hi = f_lo[valid], f_hi[valid]
            x1, x2 = x1[valid], x2[valid]
            old_f1, old_f2 = old_f1[valid], old_f2[valid]

        eval_x = np.where(go_left, x1, x2)
        eval_f = _eval(iv_pair, eval_x)
        f1 = np.where(go_left, eval_f, old_f2)
        f2 = np.where(go_left, old_f1, eval_f)
        best_min = min(best_min, float(np.min(eval_f)))
    return max(best_min, 0.0)


def _certify_transition_intervals(
    a0: np.ndarray,
    da: np.ndarray,
    len_a: np.ndarray,
    b0: np.ndarray,
    db: np.ndarray,
    len_b: np.ndarray,
    gap: np.ndarray,
    iv_pair: np.ndarray,
    iv_lo: np.ndarray,
    iv_hi: np.ndarray,
    iv_d_lo: np.ndarray,
    iv_d_hi: np.ndarray,
    iv_f_lo: np.ndarray,
    iv_f_hi: np.ndarray,
    iv_s_lo: np.ndarray,
    iv_s_hi: np.ndarray,
    iv_lb: np.ndarray,
    w_eff: float,
    gate_eta: float,
    best_min: float,
    rel_tol: float,
    *,
    a1: np.ndarray | None = None,
    b1: np.ndarray | None = None,
    batch_size: int = 1024,
) -> float:
    while len(iv_pair) > 0 and best_min > 0.0:
        thresh = best_min * (1.0 - rel_tol)
        alive = iv_lb < thresh
        if not np.any(alive):
            break
        if not np.all(alive):
            iv_pair = iv_pair[alive]
            iv_lo, iv_hi = iv_lo[alive], iv_hi[alive]
            iv_d_lo, iv_d_hi = iv_d_lo[alive], iv_d_hi[alive]
            iv_f_lo, iv_f_hi = iv_f_lo[alive], iv_f_hi[alive]
            iv_s_lo, iv_s_hi = iv_s_lo[alive], iv_s_hi[alive]
            iv_lb = iv_lb[alive]

        n_iv = len(iv_pair)
        if n_iv > batch_size:
            half = batch_size // 2
            lb_idx = np.argpartition(iv_lb, half)[:half]
            take_mask = np.zeros(n_iv, dtype=bool)
            take_mask[lb_idx] = True
            rem_idx = np.nonzero(~take_mask)[0]
            need = batch_size - int(np.sum(take_mask))
            if need > 0 and len(rem_idx) > 0:
                widths_rem = iv_hi[rem_idx] - iv_lo[rem_idx]
                if len(rem_idx) > need:
                    narrow_rel = np.argpartition(widths_rem, need)[:need]
                    take_mask[rem_idx[narrow_rel]] = True
                else:
                    take_mask[rem_idx] = True
            rest_mask = ~take_mask
            b_pair = iv_pair[take_mask]
            b_lo, b_hi = iv_lo[take_mask], iv_hi[take_mask]
            b_d_lo, b_d_hi = iv_d_lo[take_mask], iv_d_hi[take_mask]
            b_f_lo, b_f_hi = iv_f_lo[take_mask], iv_f_hi[take_mask]
            b_s_lo, b_s_hi = iv_s_lo[take_mask], iv_s_hi[take_mask]
            r_pair = iv_pair[rest_mask]
            r_lo, r_hi = iv_lo[rest_mask], iv_hi[rest_mask]
            r_d_lo, r_d_hi = iv_d_lo[rest_mask], iv_d_hi[rest_mask]
            r_f_lo, r_f_hi = iv_f_lo[rest_mask], iv_f_hi[rest_mask]
            r_s_lo, r_s_hi = iv_s_lo[rest_mask], iv_s_hi[rest_mask]
            r_lb = iv_lb[rest_mask]
        else:
            b_pair = iv_pair
            b_lo, b_hi = iv_lo, iv_hi
            b_d_lo, b_d_hi = iv_d_lo, iv_d_hi
            b_f_lo, b_f_hi = iv_f_lo, iv_f_hi
            b_s_lo, b_s_hi = iv_s_lo, iv_s_hi
            r_pair = np.zeros(0, dtype=np.intp)
            r_lo = r_hi = r_d_lo = r_d_hi = r_f_lo = r_f_hi = np.zeros(0, dtype=float)
            r_s_lo = r_s_hi = r_lb = np.zeros(0, dtype=float)

        b_mid = b_lo + 0.5 * (b_hi - b_lo)
        splittable = (b_mid > b_lo) & (b_mid < b_hi)
        if not np.any(splittable):
            iv_pair, iv_lo, iv_hi = r_pair, r_lo, r_hi
            iv_d_lo, iv_d_hi = r_d_lo, r_d_hi
            iv_f_lo, iv_f_hi = r_f_lo, r_f_hi
            iv_s_lo, iv_s_hi, iv_lb = r_s_lo, r_s_hi, r_lb
            continue
        if not np.all(splittable):
            b_pair = b_pair[splittable]
            b_lo, b_hi, b_mid = b_lo[splittable], b_hi[splittable], b_mid[splittable]
            b_d_lo, b_d_hi = b_d_lo[splittable], b_d_hi[splittable]
            b_f_lo, b_f_hi = b_f_lo[splittable], b_f_hi[splittable]
            b_s_lo, b_s_hi = b_s_lo[splittable], b_s_hi[splittable]

        d_mid = _min_distances_on_arc_level_set(
            a0[b_pair],
            da[b_pair],
            len_a[b_pair],
            b0[b_pair],
            db[b_pair],
            len_b[b_pair],
            b_mid,
            a1=None if a1 is None else a1[b_pair],
            b1=None if b1 is None else b1[b_pair],
        )
        b_gap = gap[b_pair]
        f_mid = _eval_shielded_objective(d_mid, b_gap + b_mid, w_eff, gate_eta)
        best_min = min(best_min, float(np.min(f_mid)))
        if best_min <= 0.0:
            return 0.0

        h_l = b_mid - b_lo
        h_r = b_hi - b_mid
        s_l = (d_mid - b_d_lo) / h_l
        s_r = (b_d_hi - d_mid) / h_r
        err_l = 1.0e-12 * (np.maximum(np.maximum(d_mid, b_d_lo), b_mid) / h_l + 1.0)
        err_r = 1.0e-12 * (np.maximum(np.maximum(b_d_hi, d_mid), b_hi) / h_r + 1.0)
        left_s_lo = np.where(
            b_s_lo >= 0.0,
            np.maximum(0.0, np.minimum(b_s_lo, s_l)),
            np.minimum(b_s_lo, s_l),
        )
        left_s_hi = np.minimum(b_s_hi, np.minimum(1.0, s_r + err_r))
        left_s_hi = np.maximum(left_s_hi, s_l)
        right_s_lo = np.maximum(b_s_lo, np.maximum(0.0, s_l - err_l))
        right_s_lo = np.minimum(right_s_lo, s_r)
        right_s_hi = np.maximum(b_s_hi, s_r)

        c_pair = np.concatenate([b_pair, b_pair])
        c_lo = np.concatenate([b_lo, b_mid])
        c_hi = np.concatenate([b_mid, b_hi])
        c_d_lo = np.concatenate([b_d_lo, d_mid])
        c_d_hi = np.concatenate([d_mid, b_d_hi])
        c_f_lo = np.concatenate([b_f_lo, f_mid])
        c_f_hi = np.concatenate([f_mid, b_f_hi])
        c_s_lo = np.concatenate([left_s_lo, right_s_lo])
        c_s_hi = np.concatenate([left_s_hi, right_s_hi])
        c_gap = gap[c_pair]
        c_lb, c_umin, c_umax = _shielded_interval_bounds(
            c_gap + c_lo,
            c_gap + c_hi,
            c_d_lo,
            c_d_hi,
            w_eff,
            gate_eta,
            c_s_lo,
            c_s_hi,
            c_f_lo,
            c_f_hi,
        )
        thresh = best_min * (1.0 - rel_tol)
        c_active = (c_lb < thresh) & (c_umax > 0.30)
        c_cvx = c_active & (c_umin >= 0.50)
        if np.any(c_cvx):
            best_min = _minimize_convex_shielded_intervals(
                a0,
                da,
                len_a,
                b0,
                db,
                len_b,
                gap,
                c_pair[c_cvx],
                c_lo[c_cvx],
                c_hi[c_cvx],
                c_f_lo[c_cvx],
                c_f_hi[c_cvx],
                w_eff,
                gate_eta,
                best_min,
                rel_tol,
                a1=a1,
                b1=b1,
            )
            if best_min <= 0.0:
                return 0.0
            thresh = best_min * (1.0 - rel_tol)
        c_tr = (c_lb < thresh) & (c_umax > 0.30) & (c_umin < 0.50)
        iv_pair = np.concatenate([r_pair, c_pair[c_tr]])
        iv_lo = np.concatenate([r_lo, c_lo[c_tr]])
        iv_hi = np.concatenate([r_hi, c_hi[c_tr]])
        iv_d_lo = np.concatenate([r_d_lo, c_d_lo[c_tr]])
        iv_d_hi = np.concatenate([r_d_hi, c_d_hi[c_tr]])
        iv_f_lo = np.concatenate([r_f_lo, c_f_lo[c_tr]])
        iv_f_hi = np.concatenate([r_f_hi, c_f_hi[c_tr]])
        iv_s_lo = np.concatenate([r_s_lo, c_s_lo[c_tr]])
        iv_s_hi = np.concatenate([r_s_hi, c_s_hi[c_tr]])
        iv_lb = np.concatenate([r_lb, c_lb[c_tr]])
    return best_min


def _shielded_band_hard_min(
    a0: np.ndarray,
    da: np.ndarray,
    len_a: np.ndarray,
    b0: np.ndarray,
    db: np.ndarray,
    len_b: np.ndarray,
    gap: np.ndarray,
    delta_start: np.ndarray,
    delta_hi: np.ndarray,
    d_start: np.ndarray,
    w_eff: float,
    gate_eta: float,
    best_min: float,
    *,
    a1: np.ndarray | None = None,
    b1: np.ndarray | None = None,
) -> float:
    n_pairs = len(delta_start)
    if n_pairs == 0 or best_min <= 0.0:
        return best_min
    d_hi_all = _min_distances_on_arc_level_set(
        a0, da, len_a, b0, db, len_b, delta_hi, a1=a1, b1=b1
    )
    phi_hi_all = _eval_shielded_objective(d_hi_all, gap + delta_hi, w_eff, gate_eta)
    best_min = min(best_min, float(np.min(phi_hi_all)))
    if best_min <= 0.0:
        return 0.0

    lb0, _u0_min, _u0_max = _shielded_interval_bounds(
        gap + delta_start, gap + delta_hi, d_start, d_hi_all, w_eff, gate_eta
    )
    rel_tol = HARD_SELF_CLEARANCE_REL_TOL
    keep_pair = (delta_hi > delta_start) & (lb0 < best_min * (1.0 - rel_tol))
    if not np.any(keep_pair):
        return best_min

    p_idx = np.nonzero(keep_pair)[0]
    n_keep = len(p_idx)
    d0_k = delta_start[p_idx]
    d1_k = delta_hi[p_idx]
    g_k = gap[p_idx]
    q_k = np.hypot(d_start[p_idx], gate_eta) if gate_eta > 0.0 else d_start[p_idx]
    k_join = np.clip(0.95 * w_eff - g_k, d0_k, d1_k)
    k_la = np.clip(len_a[p_idx], d0_k, d1_k)
    k_lb = np.clip(len_b[p_idx], d0_k, d1_k)
    k_g1 = np.clip((q_k / 0.50 - gate_eta) - g_k, d0_k, d1_k)
    k_g0 = np.clip((q_k / 0.30 - gate_eta) - g_k, d0_k, d1_k)
    knots = np.stack([d0_k, k_la, k_lb, k_join, k_g1, k_g0, d1_k], axis=1)
    knots.sort(axis=1)
    n_knots = knots.shape[1]

    k_d = np.empty((n_keep, n_knots), dtype=float)
    k_phi = np.empty((n_keep, n_knots), dtype=float)
    k_d[:, 0] = d_start[p_idx]
    k_phi[:, 0] = _eval_shielded_objective(d_start[p_idx], g_k + d0_k, w_eff, gate_eta)
    k_d[:, -1] = d_hi_all[p_idx]
    k_phi[:, -1] = phi_hi_all[p_idx]
    best_min = min(best_min, float(np.min(k_phi[:, 0])))
    if best_min <= 0.0:
        return 0.0
    a0_k, da_k, la_k = a0[p_idx], da[p_idx], len_a[p_idx]
    b0_k, db_k, lb_k = b0[p_idx], db[p_idx], len_b[p_idx]
    a1_k = None if a1 is None else a1[p_idx]
    b1_k = None if b1 is None else b1[p_idx]
    for col in range(1, n_knots - 1):
        dk = _min_distances_on_arc_level_set(
            a0_k, da_k, la_k, b0_k, db_k, lb_k, knots[:, col], a1=a1_k, b1=b1_k
        )
        phik = _eval_shielded_objective(dk, g_k + knots[:, col], w_eff, gate_eta)
        k_d[:, col] = dk
        k_phi[:, col] = phik
        best_min = min(best_min, float(np.min(phik)))
        if best_min <= 0.0:
            return 0.0

    cvx_pair_list, cvx_lo_list, cvx_hi_list, cvx_flo_list, cvx_fhi_list = [], [], [], [], []
    tr_pair_list, tr_lo_list, tr_hi_list, tr_dlo_list, tr_dhi_list = [], [], [], [], []
    tr_flo_list, tr_fhi_list, tr_slo_list, tr_shi_list, tr_lb_list = [], [], [], [], []
    min_ab_k = np.minimum(la_k, lb_k)
    thresh = best_min * (1.0 - rel_tol)
    for col in range(n_knots - 1):
        lo_c = knots[:, col]
        hi_c = knots[:, col + 1]
        non_empty = hi_c > lo_c
        if not np.any(non_empty):
            continue
        sub = np.nonzero(non_empty)[0]
        lo_s = lo_c[sub]
        hi_s = hi_c[sub]
        d_lo_s = k_d[sub, col]
        d_hi_s = k_d[sub, col + 1]
        f_lo_s = k_phi[sub, col]
        f_hi_s = k_phi[sub, col + 1]
        g_s = g_k[sub]

        origin_linear = np.zeros(len(sub), dtype=bool)
        if gate_eta <= 0.0:
            origin_linear = (
                (g_s == 0.0)
                & (lo_s == 0.0)
                & (d_lo_s == 0.0)
                & (hi_s <= min_ab_k[sub])
                & (hi_s <= 0.95 * w_eff)
            )
            if np.any(origin_linear):
                c0 = d_hi_s[origin_linear] / hi_s[origin_linear]
                t0 = np.clip((c0 - 0.30) / 0.20, 0.0, 1.0)
                g0 = t0 * t0 * (3.0 - 2.0 * t0)
                sh0 = 0.975 * w_eff
                best_min = min(
                    best_min,
                    float(np.min(g0 * sh0)),
                    float(np.min(f_hi_s[origin_linear])),
                )
                if best_min <= 0.0:
                    return 0.0
                thresh = best_min * (1.0 - rel_tol)
                keep_non_orig = ~origin_linear
                if not np.any(keep_non_orig):
                    continue
                sub = sub[keep_non_orig]
                lo_s, hi_s = lo_s[keep_non_orig], hi_s[keep_non_orig]
                d_lo_s, d_hi_s = d_lo_s[keep_non_orig], d_hi_s[keep_non_orig]
                f_lo_s, f_hi_s = f_lo_s[keep_non_orig], f_hi_s[keep_non_orig]
                g_s = g_s[keep_non_orig]

        s_lo_s = np.where(d_hi_s >= d_lo_s, 0.0, -1.0)
        if col > 0:
            h_prev = lo_s - knots[sub, col - 1]
            has_prev = h_prev > 0.0
            if np.any(has_prev):
                dp = d_lo_s[has_prev] - k_d[sub[has_prev], col - 1]
                hp = h_prev[has_prev]
                err_p = 1.0e-12 * (
                    np.maximum(d_lo_s[has_prev], k_d[sub[has_prev], col - 1]) / hp + 1.0
                )
                s_lo_s[has_prev] = np.maximum(s_lo_s[has_prev], dp / hp - err_p)
        s_hi_s = np.ones(len(sub), dtype=float)
        if col + 2 < n_knots:
            h_next = knots[sub, col + 2] - hi_s
            has_next = h_next > 0.0
            if np.any(has_next):
                dn = k_d[sub[has_next], col + 2] - d_hi_s[has_next]
                hn = h_next[has_next]
                err_n = 1.0e-12 * (
                    np.maximum(k_d[sub[has_next], col + 2], d_hi_s[has_next]) / hn + 1.0
                )
                s_hi_s[has_next] = np.minimum(s_hi_s[has_next], dn / hn + err_n)

        lb_s, u_min_s, u_max_s = _shielded_interval_bounds(
            g_s + lo_s,
            g_s + hi_s,
            d_lo_s,
            d_hi_s,
            w_eff,
            gate_eta,
            s_lo_s,
            s_hi_s,
            f_lo_s,
            f_hi_s,
        )
        active = (lb_s < thresh) & (u_max_s > 0.30)
        if not np.any(active):
            continue
        is_cvx = active & (u_min_s >= 0.50)
        if np.any(is_cvx):
            cvx_pair_list.append(p_idx[sub[is_cvx]])
            cvx_lo_list.append(lo_s[is_cvx])
            cvx_hi_list.append(hi_s[is_cvx])
            cvx_flo_list.append(f_lo_s[is_cvx])
            cvx_fhi_list.append(f_hi_s[is_cvx])
        is_tr = active & (~is_cvx)
        if np.any(is_tr):
            tr_pair_list.append(p_idx[sub[is_tr]])
            tr_lo_list.append(lo_s[is_tr])
            tr_hi_list.append(hi_s[is_tr])
            tr_dlo_list.append(d_lo_s[is_tr])
            tr_dhi_list.append(d_hi_s[is_tr])
            tr_flo_list.append(f_lo_s[is_tr])
            tr_fhi_list.append(f_hi_s[is_tr])
            tr_slo_list.append(s_lo_s[is_tr])
            tr_shi_list.append(s_hi_s[is_tr])
            tr_lb_list.append(lb_s[is_tr])

    if cvx_pair_list:
        best_min = _minimize_convex_shielded_intervals(
            a0,
            da,
            len_a,
            b0,
            db,
            len_b,
            gap,
            np.concatenate(cvx_pair_list),
            np.concatenate(cvx_lo_list),
            np.concatenate(cvx_hi_list),
            np.concatenate(cvx_flo_list),
            np.concatenate(cvx_fhi_list),
            w_eff,
            gate_eta,
            best_min,
            rel_tol,
            a1=a1,
            b1=b1,
        )
        if best_min <= 0.0:
            return 0.0

    if not tr_pair_list:
        return best_min

    iv_pair = np.concatenate(tr_pair_list)
    iv_lo = np.concatenate(tr_lo_list)
    iv_hi = np.concatenate(tr_hi_list)
    iv_d_lo = np.concatenate(tr_dlo_list)
    iv_d_hi = np.concatenate(tr_dhi_list)
    iv_f_lo = np.concatenate(tr_flo_list)
    iv_f_hi = np.concatenate(tr_fhi_list)
    iv_s_lo = np.concatenate(tr_slo_list)
    iv_s_hi = np.concatenate(tr_shi_list)
    iv_lb = np.concatenate(tr_lb_list)

    probe_pair = int(iv_pair[int(np.argmin(iv_lb))])
    is_probe = iv_pair == probe_pair
    best_min = _certify_transition_intervals(
        a0,
        da,
        len_a,
        b0,
        db,
        len_b,
        gap,
        iv_pair[is_probe],
        iv_lo[is_probe],
        iv_hi[is_probe],
        iv_d_lo[is_probe],
        iv_d_hi[is_probe],
        iv_f_lo[is_probe],
        iv_f_hi[is_probe],
        iv_s_lo[is_probe],
        iv_s_hi[is_probe],
        iv_lb[is_probe],
        w_eff,
        gate_eta,
        best_min,
        rel_tol,
        a1=a1,
        b1=b1,
    )
    if best_min <= 0.0:
        return 0.0

    rem = (~is_probe) & (iv_lb < best_min * (1.0 - rel_tol))
    if not np.any(rem):
        return best_min
    iv_pair = iv_pair[rem]
    iv_lo, iv_hi = iv_lo[rem], iv_hi[rem]
    iv_d_lo, iv_d_hi = iv_d_lo[rem], iv_d_hi[rem]
    iv_f_lo, iv_f_hi = iv_f_lo[rem], iv_f_hi[rem]
    iv_s_lo, iv_s_hi = iv_s_lo[rem], iv_s_hi[rem]
    iv_lb = iv_lb[rem]

    order = np.argsort(iv_lb, kind="mergesort")
    chunk_size = 512
    for start in range(0, len(order), chunk_size):
        idx_chunk = order[start : start + chunk_size]
        alive_c = iv_lb[idx_chunk] < best_min * (1.0 - rel_tol)
        if not np.any(alive_c):
            continue
        idx_c = idx_chunk[alive_c]
        best_min = _certify_transition_intervals(
            a0,
            da,
            len_a,
            b0,
            db,
            len_b,
            gap,
            iv_pair[idx_c],
            iv_lo[idx_c],
            iv_hi[idx_c],
            iv_d_lo[idx_c],
            iv_d_hi[idx_c],
            iv_f_lo[idx_c],
            iv_f_hi[idx_c],
            iv_s_lo[idx_c],
            iv_s_hi[idx_c],
            iv_lb[idx_c],
            w_eff,
            gate_eta,
            best_min,
            rel_tol,
            a1=a1,
            b1=b1,
        )
        if best_min <= 0.0:
            return 0.0
    return best_min


def _nonadjacent_edge_block_hard_min(
    points,
    endpoints,
    raw_seg_lengths,
    cum_arc,
    rev_arc,
    seg_tree,
    seg_tree_size,
    raw_perimeter,
    w_eff,
    gate_eta,
    rows,
    columns,
    keep,
    current_best,
):
    distances, s_param, t_param, needs_exact, dist_lb = (
        _segment_pair_distances_and_params_core(
            points[rows][:, None, :],
            endpoints[rows][:, None, :],
            points[columns][None, :, :],
            endpoints[columns][None, :, :],
            active_mask=keep,
            return_exact_candidates=True,
        )
    )
    length_rows = raw_seg_lengths[rows][:, None]
    length_columns = raw_seg_lengths[columns][None, :]

    gap_w = rev_arc[columns + 1][None, :] + cum_arc[rows][:, None]
    cum_col = cum_arc[columns][None, :]
    gap_f = np.maximum(cum_col - cum_arc[rows + 1][:, None], 0.0)
    err_f = (2.0 * columns[None, :] + 2.0) * _F64_EPS * np.maximum(cum_col, 1.0e-300)
    ambiguous_gap = keep & (
        (gap_f <= 1.0e-4 * np.maximum(cum_col, 1.0e-300))
        | (gap_f <= err_f)
        | ((w_eff > 0.0) & (gap_f <= w_eff + err_f) & (err_f > 1.0e-13 * gap_f))
    )
    if np.any(ambiguous_gap):
        ri_g, ci_g = np.nonzero(ambiguous_gap)
        gap_f[ri_g, ci_g] = _query_sum_tree(
            seg_tree, seg_tree_size, rows[ri_g] + 1, columns[ci_g]
        )
    if w_eff > 0.0:
        n_pts = len(points)
        err_w = (2.0 * n_pts + 2.0) * _F64_EPS * np.maximum(gap_w, 1.0e-300)
        ambiguous_wrap = keep & (gap_w <= w_eff + err_w) & (err_w > 1.0e-13 * gap_w)
        if np.any(ambiguous_wrap):
            ri_w, ci_w = np.nonzero(ambiguous_wrap)
            n_arr = np.full(len(ri_w), n_pts, dtype=int)
            z_arr = np.zeros(len(ri_w), dtype=int)
            gap_w[ri_w, ci_w] = _query_sum_tree(
                seg_tree, seg_tree_size, columns[ci_w] + 1, n_arr
            ) + _query_sum_tree(seg_tree, seg_tree_size, z_arr, rows[ri_w])

    distances = np.maximum(distances, dist_lb)
    pt_coincident = (
        keep
        & (length_rows == 0.0)
        & (length_columns == 0.0)
        & (distances == 0.0)
        & (gap_f > 0.0)
        & (gap_w > 0.0)
    )
    if np.any(pt_coincident):
        return 0.0

    if w_eff > 0.0:
        a_max_hi = (
            np.minimum(gap_f, gap_w) + (length_rows + length_columns)
        ) * (1.0 + 1.0e-11)
        sh_lb, _, _ = _arc_shield_and_partials(w_eff, a_max_hi)
        if gate_eta <= 0.0:
            u_lb = np.where(
                a_max_hi > 0.0,
                np.minimum(
                    1.0,
                    np.divide(
                        dist_lb,
                        a_max_hi,
                        out=np.zeros_like(dist_lb),
                        where=a_max_hi > 0.0,
                    )
                    * (1.0 - 1.0e-12),
                ),
                1.0,
            )
        else:
            u_lb = (
                np.hypot(dist_lb, gate_eta)
                / (a_max_hi + gate_eta)
                * (1.0 - 1.0e-12)
            )
        t_lb = np.clip((u_lb - 0.30) / 0.20, 0.0, 1.0)
        gate_lb = t_lb * t_lb * (3.0 - 2.0 * t_lb)
        raw_phi_lb = (dist_lb + sh_lb * gate_lb) * (1.0 - 1.0e-12)
        phi_lb = np.where(dist_lb > 0.0, raw_phi_lb, 0.0)
        del a_max_hi, sh_lb, u_lb, t_lb, gate_lb, raw_phi_lb
    else:
        phi_lb = dist_lb

    one_minus_s = 1.0 - s_param
    one_minus_t = 1.0 - t_param
    keep_eval = keep.copy()

    if np.any(needs_exact):
        live_cutoff = float(current_best)
        cheap_ok = keep & (~needs_exact)
        if np.any(cheap_ok):
            ri_ch, ci_ch = np.nonzero(cheap_ok)
            lr_ch = raw_seg_lengths[rows[ri_ch]]
            lc_ch = raw_seg_lengths[columns[ci_ch]]
            fwd_c = gap_f[ri_ch, ci_ch] + (
                one_minus_s[ri_ch, ci_ch] * lr_ch + t_param[ri_ch, ci_ch] * lc_ch
            )
            wrap_c = gap_w[ri_ch, ci_ch] + (
                s_param[ri_ch, ci_ch] * lr_ch + one_minus_t[ri_ch, ci_ch] * lc_ch
            )
            arc_c = np.minimum(fwd_c, wrap_c)
            eff_c = _eval_shielded_objective(distances[ri_ch, ci_ch], arc_c, w_eff, gate_eta)
            cheap_min = float(np.min(eff_c))
            if np.isfinite(cheap_min):
                live_cutoff = min(live_cutoff, cheap_min * (1.0 + 1.0e-7))

        cand_mask = needs_exact & (phi_lb <= live_cutoff)
        pruned_initial = needs_exact & (~cand_mask)
        if np.any(pruned_initial):
            keep_eval[pruned_initial] = False

        if np.any(cand_mask):
            ri_c, ci_c = np.nonzero(cand_mask)
            lb_c = phi_lb[ri_c, ci_c]
            d_c = distances[ri_c, ci_c]
            order = np.lexsort((d_c, lb_c))
            one_frac = Fraction(1)
            zero_frac = Fraction(0)
            for pos in range(len(order)):
                k = int(order[pos])
                ri = int(ri_c[k])
                ci = int(ci_c[k])
                if lb_c[k] > live_cutoff:
                    rem_k = order[pos:]
                    keep_eval[ri_c[rem_k], ci_c[rem_k]] = False
                    break
                r_idx = int(rows[ri])
                c_idx = int(columns[ci])
                d2_ex, s_ex, t_ex, overlap = _exact_segment_pair_qp(
                    points[r_idx], endpoints[r_idx], points[c_idx], endpoints[c_idx]
                )
                d_ex = _exact_sqrt_fraction(d2_ex)
                s_f = float(s_ex)
                t_f = float(t_ex)
                oms_f = float(one_frac - s_ex)
                omt_f = float(one_frac - t_ex)
                distances[ri, ci] = d_ex
                s_param[ri, ci] = s_f
                t_param[ri, ci] = t_f
                one_minus_s[ri, ci] = oms_f
                one_minus_t[ri, ci] = omt_f
                if d2_ex == zero_frac:
                    edge_r_pos = raw_seg_lengths[r_idx] > 0.0
                    edge_c_pos = raw_seg_lengths[c_idx] > 0.0
                    fwd_bridge_pos = gap_f[ri, ci] > 0.0
                    wrap_bridge_pos = gap_w[ri, ci] > 0.0
                    for s_ep, t_ep in overlap:
                        fwd_pos = (
                            fwd_bridge_pos
                            or (edge_r_pos and s_ep < one_frac)
                            or (edge_c_pos and t_ep > zero_frac)
                        )
                        wrap_pos = (
                            wrap_bridge_pos
                            or (edge_r_pos and s_ep > zero_frac)
                            or (edge_c_pos and t_ep < one_frac)
                        )
                        if fwd_pos and wrap_pos:
                            return 0.0
                lr = float(raw_seg_lengths[r_idx])
                lc = float(raw_seg_lengths[c_idx])
                arc_ex = min(
                    float(gap_f[ri, ci]) + oms_f * lr + t_f * lc,
                    float(gap_w[ri, ci]) + s_f * lr + omt_f * lc,
                )
                eff_ex = float(
                    _eval_shielded_objective(
                        np.array([d_ex]), np.array([arc_ex]), w_eff, gate_eta
                    )[0]
                )
                if eff_ex == 0.0:
                    return 0.0
                live_cutoff = min(live_cutoff, eff_ex * (1.0 + 1.0e-12))

    if not np.any(keep_eval):
        return current_best

    delta_fwd = one_minus_s * length_rows + t_param * length_columns
    delta_wrap = s_param * length_rows + one_minus_t * length_columns
    forward_arc = gap_f + delta_fwd
    wrap_arc = gap_w + delta_wrap
    closest_arc = np.minimum(forward_arc, wrap_arc)

    effective = _eval_shielded_objective(distances, closest_arc, w_eff, gate_eta)
    block_min = min(current_best, float(np.min(effective, where=keep_eval, initial=np.inf)))
    if block_min <= 0.0:
        return 0.0

    band_cap = min(w_eff, 0.5 * raw_perimeter)
    if band_cap > 0.0:
        band_thresh = block_min * (1.0 - HARD_SELF_CLEARANCE_REL_TOL)
        fwd_masked = (
            keep_eval
            & (forward_arc < band_cap)
            & (distances < block_min)
            & (phi_lb < band_thresh)
        )
        if np.any(fwd_masked):
            ri, ci = np.nonzero(fwd_masked)
            r_idx = rows[ri]
            c_idx = columns[ci]
            g_sub = gap_f[ri, ci]
            len_r = raw_seg_lengths[r_idx]
            len_c = raw_seg_lengths[c_idx]
            d_hi = np.minimum(len_r + len_c, np.maximum(band_cap - g_sub, 0.0))
            d_start = np.minimum(delta_fwd[ri, ci], d_hi)
            ok = d_hi > d_start
            if np.any(ok):
                r_idx, c_idx = r_idx[ok], c_idx[ok]
                block_min = _shielded_band_hard_min(
                    endpoints[r_idx],
                    points[r_idx] - endpoints[r_idx],
                    len_r[ok],
                    points[c_idx],
                    endpoints[c_idx] - points[c_idx],
                    len_c[ok],
                    g_sub[ok],
                    d_start[ok],
                    d_hi[ok],
                    distances[ri[ok], ci[ok]],
                    w_eff,
                    gate_eta,
                    block_min,
                    a1=points[r_idx],
                    b1=endpoints[c_idx],
                )
                if block_min <= 0.0:
                    return 0.0

        band_thresh = block_min * (1.0 - HARD_SELF_CLEARANCE_REL_TOL)
        wrap_masked = (
            keep_eval
            & (wrap_arc < band_cap)
            & (distances < block_min)
            & (phi_lb < band_thresh)
        )
        if np.any(wrap_masked):
            ri, ci = np.nonzero(wrap_masked)
            r_idx = rows[ri]
            c_idx = columns[ci]
            g_sub = gap_w[ri, ci]
            len_r = raw_seg_lengths[r_idx]
            len_c = raw_seg_lengths[c_idx]
            d_hi = np.minimum(len_r + len_c, np.maximum(band_cap - g_sub, 0.0))
            d_start = np.minimum(delta_wrap[ri, ci], d_hi)
            ok = d_hi > d_start
            if np.any(ok):
                r_idx, c_idx = r_idx[ok], c_idx[ok]
                block_min = _shielded_band_hard_min(
                    points[r_idx],
                    endpoints[r_idx] - points[r_idx],
                    len_r[ok],
                    endpoints[c_idx],
                    points[c_idx] - endpoints[c_idx],
                    len_c[ok],
                    g_sub[ok],
                    d_start[ok],
                    d_hi[ok],
                    distances[ri[ok], ci[ok]],
                    w_eff,
                    gate_eta,
                    block_min,
                    a1=endpoints[r_idx],
                    b1=points[c_idx],
                )
    return block_min


def _nonadjacent_edge_hard_min(
    points,
    seg_lengths,
    arc_positions,
    perimeter,
    w_eff,
    gate_eta,
    *,
    endpoints=None,
    raw_seg_lengths=None,
    cum_arc=None,
    rev_arc=None,
    seg_tree=None,
    seg_tree_size: int = 0,
    raw_perimeter: float | None = None,
):
    count = len(points)
    if count < 4 or not np.isfinite(perimeter) or perimeter <= 0.0:
        return np.inf
    if endpoints is None:
        endpoints = np.roll(points, -1, axis=0)
    if raw_seg_lengths is None:
        edge_vecs = endpoints - points
        raw_seg_lengths = np.hypot(
            np.hypot(edge_vecs[:, 0], edge_vecs[:, 1]), edge_vecs[:, 2]
        )
    if cum_arc is None:
        cum_arc = np.empty(count + 1, dtype=float)
        cum_arc[0] = 0.0
        np.cumsum(raw_seg_lengths, out=cum_arc[1:])
    if rev_arc is None:
        rev_arc = np.empty(count + 1, dtype=float)
        rev_arc[count] = 0.0
        rev_arc[:count] = np.cumsum(raw_seg_lengths[::-1])[::-1]
    if seg_tree is None:
        seg_tree, seg_tree_size = _build_sum_tree(raw_seg_lengths)
    if raw_perimeter is None:
        raw_perimeter = float(seg_tree[1])
    if not np.isfinite(raw_perimeter) or raw_perimeter <= 0.0:
        return np.inf
    block = max(1, int(PAIR_BLOCK_SIZE))
    hard_min = np.inf
    for row_start, column_start in _iter_edge_blocks(count, block):
        row_stop = min(row_start + block, count)
        column_stop = min(column_start + block, count)
        rows = np.arange(row_start, row_stop)
        columns = np.arange(column_start, column_stop)
        keep = columns[None, :] > rows[:, None] + 1
        if row_start == 0:
            keep &= ~((rows[:, None] == 0) & (columns[None, :] == count - 1))
        if not np.any(keep):
            continue
        hard_min = _nonadjacent_edge_block_hard_min(
            points,
            endpoints,
            raw_seg_lengths,
            cum_arc,
            rev_arc,
            seg_tree,
            seg_tree_size,
            raw_perimeter,
            w_eff,
            gate_eta,
            rows,
            columns,
            keep,
            hard_min,
        )
        if hard_min == 0.0:
            return 0.0
    return hard_min


def soft_min_pair_distance(
    point_sets,
    set_pairs,
    temperature: float,
    *,
    neighbor_skip: int = 0,
    arc_mask_m: float | None = None,
):
    """
    Smallest and soft-minimum distance over the point pairs of the listed point sets.

    Args:
        point_sets: sequence of ``(n_k, 3)`` arrays of points.
        set_pairs: pairs ``(a, b)`` of indices into ``point_sets``. Every point of set
            ``a`` is paired with every point of set ``b``. A pair ``(a, a)`` treats set
            ``a`` as the samples of one closed curve; see ``neighbor_skip`` and
            ``arc_mask_m``.
        temperature: smoothing temperature ``T``, in units of length, in ``[1e-12, 1e6]``.
        neighbor_skip: for a self pair without ``arc_mask_m``, ignore point pairs whose
            periodic index separation is at most this; ``0 <= neighbor_skip < n // 2``.
        arc_mask_m: for a self pair, use the arc-length shield of width ``arc_mask_m``,
            in units of length and in ``[1e-12, 1e6]``, instead of the index rule.

    Returns:
        tuple: ``(hard_min, soft_min, point_gradients)``. ``hard_min`` is the smallest
        pair distance (with an arc shield, also over non-adjacent polyline edges),
        ``soft_min = -T log sum exp(-s / T)`` over the sampled pairs, with ``s`` the
        smooth distance plus any shield, and ``point_gradients[k]`` the derivative of
        ``soft_min`` with respect to the points of set ``k``.
    """
    temperature = _require_public_scalar("temperature", temperature)
    neighbor_skip = _require_index_skip(neighbor_skip)
    arc_mask_val = None if arc_mask_m is None else _require_public_scalar("arc_mask_m", arc_mask_m)
    for k, points in enumerate(point_sets):
        _require_public_points(f"point_sets[{k}]", points)
    point_sets = [require_sample_coordinates(points) for points in point_sets]
    for left_index, right_index in set_pairs:
        sample_count = len(point_sets[left_index])
        if (
            left_index == right_index
            and arc_mask_val is None
            and not 0 <= neighbor_skip < sample_count // 2
        ):
            raise ValueError(
                f"neighbor_skip must satisfy 0 <= neighbor_skip < n // 2 = {sample_count // 2}; "
                f"got {neighbor_skip!r}"
            )
    gradients = [np.zeros_like(points) for points in point_sets]
    arc_seg_diffs: dict[int, np.ndarray] = {}
    arc_all_seg_grads: dict[int, float] = {}
    arc_seg_vectors: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    shift = np.inf
    hard_min = np.inf
    weight_sum = 0.0
    for left_index, right_index in set_pairs:
        left, right = point_sets[left_index], point_sets[right_index]
        if len(left) == 0 or len(right) == 0:
            continue
        self_pair = left_index == right_index
        arc_positions = None
        rev_seg_arc = None
        reg_seg_tree = None
        reg_seg_tree_size = 0
        perimeter = 0.0
        w_eff = 0.0
        dw_eff_dP = 0.0
        gate_eta = 0.0
        use_arc_shield = self_pair and arc_mask_val is not None
        raw_seg_lengths = None
        raw_cum_arc = None
        raw_rev_arc = None
        raw_seg_tree = None
        raw_seg_tree_size = 0
        raw_w_eff = 0.0
        raw_matches_reg = True
        if use_arc_shield:
            if len(left) < 2:
                continue
            endpoints_left = np.roll(left, -1, axis=0)
            seg_vecs = endpoints_left - left
            raw_seg_lengths = np.hypot(
                np.hypot(seg_vecs[:, 0], seg_vecs[:, 1]), seg_vecs[:, 2]
            )
            seg_eps = 1.0e-3 * arc_mask_val
            seg, dseg_dvec = _regularized_segment_lengths(seg_vecs, seg_eps)
            arc_positions = np.concatenate(([0.0], np.cumsum(seg[:-1])))
            rev_seg_arc = np.cumsum(seg[::-1])[::-1]
            reg_seg_tree, reg_seg_tree_size = _build_sum_tree(seg)
            perimeter = float(reg_seg_tree[1])
            w_eff, dw_eff_dP = _effective_arc_mask(arc_mask_val, perimeter)
            gate_eta = 1.0e-5 * arc_mask_val
            raw_matches_reg = bool(np.all(raw_seg_lengths >= seg_eps))
            if raw_matches_reg:
                raw_cum_arc = np.empty(len(left) + 1, dtype=float)
                raw_cum_arc[0] = 0.0
                raw_cum_arc[1:] = np.cumsum(raw_seg_lengths)
                raw_rev_arc = np.empty(len(left) + 1, dtype=float)
                raw_rev_arc[len(left)] = 0.0
                raw_rev_arc[: len(left)] = rev_seg_arc
                raw_seg_tree = reg_seg_tree
                raw_seg_tree_size = reg_seg_tree_size
                raw_perimeter = perimeter
                raw_w_eff = w_eff
            else:
                raw_cum_arc = np.empty(len(left) + 1, dtype=float)
                raw_cum_arc[0] = 0.0
                np.cumsum(raw_seg_lengths, out=raw_cum_arc[1:])
                raw_rev_arc = np.empty(len(left) + 1, dtype=float)
                raw_rev_arc[len(left)] = 0.0
                raw_rev_arc[: len(left)] = np.cumsum(raw_seg_lengths[::-1])[::-1]
                raw_seg_tree, raw_seg_tree_size = _build_sum_tree(raw_seg_lengths)
                raw_perimeter = float(raw_seg_tree[1])
                raw_w_eff, _ = _effective_arc_mask(arc_mask_val, raw_perimeter)
            if left_index not in arc_seg_diffs:
                arc_seg_diffs[left_index] = np.zeros(len(left), dtype=float)
                arc_all_seg_grads[left_index] = 0.0
                arc_seg_vectors[left_index] = (seg_vecs, dseg_dvec)
            hard_min = min(
                hard_min,
                _nonadjacent_edge_hard_min(
                    left,
                    seg,
                    arc_positions,
                    raw_perimeter,
                    raw_w_eff,
                    0.0,
                    endpoints=endpoints_left,
                    raw_seg_lengths=raw_seg_lengths,
                    cum_arc=raw_cum_arc,
                    rev_arc=raw_rev_arc,
                    seg_tree=raw_seg_tree,
                    seg_tree_size=raw_seg_tree_size,
                    raw_perimeter=raw_perimeter,
                ),
            )
            del endpoints_left
        column_step = min(len(right), _PAIR_BLOCK)
        row_step = max(1, _PAIR_BLOCK // column_step)
        for row_start in range(0, len(left), row_step):
            rows = slice(row_start, row_start + row_step)
            for column_start in range(0, len(right), column_step):
                columns = slice(column_start, column_start + column_step)
                left_block, right_block = left[rows], right[columns]
                counted = True
                arc_delta = None
                periodic_arc = None
                shield = None
                dsh_dw = None
                dsh_da = None
                gated_shield = None
                dh_dw = None
                dh_da = None
                gate_dg_du = None
                gate_q = None
                gate_b = None
                if self_pair:
                    offsets = (
                        np.arange(column_start, column_start + len(right_block))[None, :]
                        - np.arange(row_start, row_start + len(left_block))[:, None]
                    )
                    if use_arc_shield:
                        counted = offsets > 0
                        if not np.any(counted):
                            continue
                        col_arc = arc_positions[None, columns]
                        arc_delta = np.maximum(col_arc - arc_positions[rows, None], 0.0)
                        col_idx_blk = np.arange(
                            column_start, column_start + len(right_block)
                        )[None, :]
                        err_arc = (
                            (2.0 * col_idx_blk + 2.0)
                            * _F64_EPS
                            * np.maximum(col_arc, 1.0e-300)
                        )
                        ambig_arc = counted & (
                            (arc_delta <= 1.0e-4 * np.maximum(col_arc, 1.0e-300))
                            | (arc_delta <= err_arc)
                            | (
                                (w_eff > 0.0)
                                & (arc_delta <= w_eff + err_arc)
                                & (err_arc > 1.0e-13 * arc_delta)
                            )
                        )
                        if np.any(ambig_arc):
                            ri_a, ci_a = np.nonzero(ambig_arc)
                            arc_delta[ri_a, ci_a] = _query_sum_tree(
                                reg_seg_tree,
                                reg_seg_tree_size,
                                row_start + ri_a,
                                column_start + ci_a,
                            )
                        wrap_seg_arc = rev_seg_arc[None, columns] + arc_positions[rows, None]
                        if w_eff > 0.0:
                            err_wrap = (
                                (2.0 * len(left) + 2.0)
                                * _F64_EPS
                                * np.maximum(wrap_seg_arc, 1.0e-300)
                            )
                            ambig_wrap = (
                                counted
                                & (wrap_seg_arc <= w_eff + err_wrap)
                                & (err_wrap > 1.0e-13 * wrap_seg_arc)
                            )
                            if np.any(ambig_wrap):
                                ri_w, ci_w = np.nonzero(ambig_wrap)
                                n_arr = np.full(len(ri_w), len(left), dtype=int)
                                z_arr = np.zeros(len(ri_w), dtype=int)
                                wrap_seg_arc[ri_w, ci_w] = _query_sum_tree(
                                    reg_seg_tree,
                                    reg_seg_tree_size,
                                    column_start + ci_w,
                                    n_arr,
                                ) + _query_sum_tree(
                                    reg_seg_tree,
                                    reg_seg_tree_size,
                                    z_arr,
                                    row_start + ri_w,
                                )
                        periodic_arc = np.minimum(arc_delta, wrap_seg_arc)
                        shield, dsh_dw, dsh_da = _arc_shield_and_partials(
                            w_eff, periodic_arc
                        )
                    else:
                        counted = (offsets > neighbor_skip) & (offsets < len(left) - neighbor_skip)
                        if not np.any(counted):
                            continue
                differences = [
                    np.subtract.outer(left_block[:, axis], right_block[:, axis])
                    for axis in range(3)
                ]
                pair_distances = np.hypot(np.hypot(differences[0], differences[1]), differences[2])
                if shield is not None:
                    if w_eff > 0.0 and gate_eta > 0.0:
                        gate, gate_dg_du, gate_q, gate_b, gate_u = (
                            _turnback_gate_and_partials(
                                pair_distances, periodic_arc, gate_eta
                            )
                        )
                        gated_shield = shield * gate
                        dh_dw = dsh_dw * gate
                        gate_da_term = np.zeros_like(shield)
                        active_gate_da = (
                            (shield != 0.0) & (gate_dg_du != 0.0) & (gate_b > 0.0)
                        )
                        if np.any(active_gate_da):
                            gate_da_term[active_gate_da] = (
                                (shield[active_gate_da] / gate_b[active_gate_da])
                                * gate_dg_du[active_gate_da]
                                * gate_u[active_gate_da]
                            )
                        dh_da = dsh_da * gate - gate_da_term
                    else:
                        gated_shield = shield
                        dh_dw = dsh_dw
                        dh_da = dsh_da
                    if raw_matches_reg:
                        hard_periodic_arc = periodic_arc
                        hard_shield = shield
                    else:
                        raw_arc_pos = raw_cum_arc[:-1]
                        raw_rev_pos = raw_rev_arc[:-1]
                        raw_col_arc = raw_arc_pos[None, columns]
                        raw_arc_delta = np.maximum(
                            raw_col_arc - raw_arc_pos[rows, None], 0.0
                        )
                        raw_err_arc = (
                            (2.0 * col_idx_blk + 2.0)
                            * _F64_EPS
                            * np.maximum(raw_col_arc, 1.0e-300)
                        )
                        raw_ambig = counted & (
                            (
                                raw_arc_delta
                                <= 1.0e-4 * np.maximum(raw_col_arc, 1.0e-300)
                            )
                            | (raw_arc_delta <= raw_err_arc)
                            | (
                                (raw_w_eff > 0.0)
                                & (raw_arc_delta <= raw_w_eff + raw_err_arc)
                                & (raw_err_arc > 1.0e-13 * raw_arc_delta)
                            )
                        )
                        if np.any(raw_ambig):
                            ri_r, ci_r = np.nonzero(raw_ambig)
                            raw_arc_delta[ri_r, ci_r] = _query_sum_tree(
                                raw_seg_tree,
                                raw_seg_tree_size,
                                row_start + ri_r,
                                column_start + ci_r,
                            )
                        raw_wrap_arc = (
                            raw_rev_pos[None, columns] + raw_arc_pos[rows, None]
                        )
                        if raw_w_eff > 0.0:
                            raw_err_wrap = (
                                (2.0 * len(left) + 2.0)
                                * _F64_EPS
                                * np.maximum(raw_wrap_arc, 1.0e-300)
                            )
                            raw_ambig_wrap = (
                                counted
                                & (raw_wrap_arc <= raw_w_eff + raw_err_wrap)
                                & (raw_err_wrap > 1.0e-13 * raw_wrap_arc)
                            )
                            if np.any(raw_ambig_wrap):
                                ri_rw, ci_rw = np.nonzero(raw_ambig_wrap)
                                n_arr = np.full(len(ri_rw), len(left), dtype=int)
                                z_arr = np.zeros(len(ri_rw), dtype=int)
                                raw_wrap_arc[ri_rw, ci_rw] = _query_sum_tree(
                                    raw_seg_tree,
                                    raw_seg_tree_size,
                                    column_start + ci_rw,
                                    n_arr,
                                ) + _query_sum_tree(
                                    raw_seg_tree,
                                    raw_seg_tree_size,
                                    z_arr,
                                    row_start + ri_rw,
                                )
                        hard_periodic_arc = np.minimum(raw_arc_delta, raw_wrap_arc)
                        hard_shield, _, _ = _arc_shield_and_partials(
                            raw_w_eff, hard_periodic_arc
                        )
                    if raw_w_eff > 0.0:
                        hard_gate, _, _, _, _ = _turnback_gate_and_partials(
                            pair_distances, hard_periodic_arc, 0.0
                        )
                        effective_hard_distances = pair_distances + hard_shield * hard_gate
                    else:
                        effective_hard_distances = pair_distances
                else:
                    effective_hard_distances = pair_distances
                hard_min = min(
                    hard_min,
                    float(np.min(effective_hard_distances, where=counted, initial=np.inf)),
                )
                roots = np.hypot(pair_distances, temperature)
                distances = pair_distances / roots
                distances /= 1.0 + temperature / roots
                distances *= pair_distances
                if gated_shield is not None:
                    distances = distances + gated_shield
                if self_pair:
                    distances[~counted] = np.inf
                block_min = float(np.min(distances))
                if block_min < shift:
                    rescale = float(np.exp((block_min - shift) / temperature))
                    weight_sum *= rescale
                    for gradient in gradients:
                        gradient *= rescale
                    for idx in arc_seg_diffs:
                        arc_seg_diffs[idx] *= rescale
                        arc_all_seg_grads[idx] *= rescale
                    shift = block_min
                weights = np.subtract(shift, distances)
                weights /= temperature
                np.exp(weights, out=weights)
                weight_sum += float(np.sum(weights))
                gate_dir_weight = None
                if (
                    shield is not None
                    and gate_dg_du is not None
                    and gate_q is not None
                    and gate_b is not None
                    and np.any(gate_dg_du != 0.0)
                ):
                    gate_coeff = np.zeros_like(shield)
                    active_gate_dir = (
                        (shield != 0.0) & (gate_dg_du != 0.0) & (gate_b > 0.0)
                    )
                    if np.any(active_gate_dir):
                        gate_coeff[active_gate_dir] = (
                            (shield[active_gate_dir] / gate_b[active_gate_dir])
                            * gate_dg_du[active_gate_dir]
                        )
                    gate_dir_weight = weights * gate_coeff
                for axis, directions in enumerate(differences):
                    if gate_dir_weight is not None:
                        gate_dirs = directions / gate_q
                        gradients[left_index][rows, axis] += np.einsum(
                            "ij,ij->i", gate_dir_weight, gate_dirs
                        )
                        gradients[right_index][columns, axis] -= np.einsum(
                            "ij,ij->j", gate_dir_weight, gate_dirs
                        )
                    directions /= roots
                    gradients[left_index][rows, axis] += np.einsum("ij,ij->i", weights, directions)
                    gradients[right_index][columns, axis] -= np.einsum(
                        "ij,ij->j", weights, directions
                    )
                if gated_shield is not None and w_eff > 0.0:
                    active = counted & ((dh_da != 0.0) | (dh_dw != 0.0))
                    if np.any(active):
                        w_active = weights[active]
                        if dw_eff_dP != 0.0:
                            arc_all_seg_grads[left_index] += float(
                                np.sum(w_active * dh_dw[active]) * dw_eff_dP
                            )
                        w_da = w_active * dh_da[active]
                        rel_i, rel_j = np.nonzero(active)
                        abs_i = row_start + rel_i
                        abs_j = column_start + rel_j
                        fwd = arc_delta[active] <= wrap_seg_arc[active]
                        seg_diff = arc_seg_diffs[left_index]
                        if np.any(fwd):
                            np.add.at(seg_diff, abs_i[fwd], w_da[fwd])
                            np.add.at(seg_diff, abs_j[fwd], -w_da[fwd])
                        bwd = ~fwd
                        if np.any(bwd):
                            arc_all_seg_grads[left_index] += float(np.sum(w_da[bwd]))
                            np.add.at(seg_diff, abs_i[bwd], -w_da[bwd])
                            np.add.at(seg_diff, abs_j[bwd], w_da[bwd])
    if weight_sum == 0.0:
        return np.inf, np.inf, gradients
    for idx, seg_diff in arc_seg_diffs.items():
        _seg_vecs, dseg_dvec = arc_seg_vectors[idx]
        seg_grad = np.cumsum(seg_diff) + arc_all_seg_grads[idx]
        if np.any(seg_grad):
            contrib = seg_grad[:, None] * dseg_dvec
            gradients[idx] -= contrib
            gradients[idx] += np.roll(contrib, 1, axis=0)
    for gradient in gradients:
        gradient /= weight_sum
    soft_min = shift - temperature * float(np.log(weight_sum))
    return hard_min, soft_min, gradients


def surface_dgamma_by_dcoeff_derivative(surface, point_gradient):
    """
    Pull a gradient with respect to the surface quadrature points back to the surface dofs.

    Args:
        surface: the surface.
        point_gradient: array shaped like ``surface.gamma()``.

    Returns:
        Derivative: the surface dof derivative, whatever form the surface's
        ``dgamma_by_dcoeff_vjp`` returns.
    """
    surface_vjp = surface.dgamma_by_dcoeff_vjp(point_gradient)
    if isinstance(surface_vjp, Derivative):
        return surface_vjp
    return Derivative({surface: np.asarray(surface_vjp, dtype=float)})


def _no_pair_result(minimum_distance, objective_optimizable):
    signed_value = -float(minimum_distance)
    return (
        signed_value,
        np.zeros_like(np.asarray(objective_optimizable.x)),
        signed_value,
    )


def _gradient_over_free_dofs(derivative: Derivative, objective_optimizable) -> np.ndarray:
    if isinstance(derivative, Derivative) and np.size(objective_optimizable.x) == 0:
        return np.zeros(0)
    return np.asarray(derivative(objective_optimizable), dtype=float)


def _curve_derivative(curves, point_gradients):
    derivative = None
    for curve, point_gradient in zip(curves, point_gradients):
        if np.any(point_gradient):
            vjp = curve.dgamma_by_dcoeff_vjp(point_gradient)
            derivative = vjp if derivative is None else derivative + vjp
    return Derivative({}) if derivative is None else derivative


def _finite_curvature_output(curve, quantity: str, values: np.ndarray) -> np.ndarray:
    if not np.all(np.isfinite(values)):
        raise ValueError(
            f"simsopt returned a nonfinite {quantity} for curve {curve.name}; the "
            "curvature row takes simsopt's curvature as given"
        )
    return values


def smooth_max_curvature_signed_constraint(
    curve,
    threshold,
    temperature,
    objective_optimizable,
    *,
    kappa=None,
):
    """
    Signed constraint ``max(kappa) - threshold`` on the curvature of one curve.

    Args:
        curve: the curve; the maximum runs over its quadrature points.
        threshold: largest allowed curvature, in 1/length, in ``[1e-12, 1e6]``.
        temperature: smoothing temperature, in 1/length, in ``[1e-12, 1e6]``.
        objective_optimizable: the gradient is taken over its free dofs.
        kappa: optionally ``curve.kappa()`` already evaluated at the current dofs.

    Returns:
        tuple: ``(signed_value, grad, hard_signed_value)``; see the module docstring.
    """
    threshold = _require_public_scalar("threshold", threshold)
    temperature = _require_public_scalar("temperature", temperature)
    require_sample_coordinates(curve.gamma())
    kappa = _finite_curvature_output(
        curve, "curvature", np.asarray(curve.kappa() if kappa is None else kappa, dtype=float)
    )
    hard_max = float(np.max(kappa))
    exp_shifted = np.exp((kappa - hard_max) / temperature)
    weight_sum = float(np.sum(exp_shifted))
    smooth_max = hard_max + temperature * float(np.log(weight_sum))
    grad = _finite_curvature_output(
        curve,
        "curvature derivative",
        _gradient_over_free_dofs(
            curve.dkappa_by_dcoeff_vjp(exp_shifted / weight_sum), objective_optimizable
        ),
    )
    signed_value = smooth_max - float(threshold)
    hard_signed_value = hard_max - float(threshold)
    return signed_value, grad, hard_signed_value


def smooth_min_curve_curve_signed_constraint(
    curves,
    minimum_distance,
    temperature,
    objective_optimizable,
):
    """
    Signed constraint ``minimum_distance - min dist(curve_i, curve_j)`` over all pairs of
    distinct curves, measured between their quadrature points.

    ``minimum_distance`` and the smoothing ``temperature``, both in units of length,
    must lie in ``[1e-12, 1e6]``. With fewer than two curves there is no pair: the
    result is ``-minimum_distance`` with a zero gradient.

    Returns:
        tuple: ``(signed_value, grad, hard_signed_value)``; see the module docstring.
    """
    minimum_distance = _require_public_scalar("minimum_distance", minimum_distance)
    temperature = _require_public_scalar("temperature", temperature)
    curve_points = [require_sample_coordinates(curve.gamma()) for curve in curves]
    if len(curves) < 2:
        return _no_pair_result(minimum_distance, objective_optimizable)
    hard_min, smooth_min, point_gradients = soft_min_pair_distance(
        curve_points,
        [(i, j) for i in range(len(curve_points)) for j in range(i)],
        temperature,
    )
    grad = _gradient_over_free_dofs(
        _curve_derivative(curves, point_gradients), objective_optimizable
    )
    signed_value = float(minimum_distance) - smooth_min
    hard_signed_value = float(minimum_distance) - hard_min
    return signed_value, -grad, hard_signed_value


def smooth_min_curve_self_signed_constraint(
    curve,
    minimum_distance,
    neighbor_skip,
    temperature,
    objective_optimizable,
    *,
    arc_mask_m: float | None = None,
):
    """
    Signed constraint ``minimum_distance - min dist(gamma_i, gamma_j)`` over pairs of the
    curve's own quadrature points.

    Neighbouring pairs are excluded by ``neighbor_skip`` (periodic index separation,
    ``0 <= neighbor_skip < n // 2``) or, when ``arc_mask_m`` is given, shielded over arc
    length; see the module docstring. ``minimum_distance``, ``temperature`` and
    ``arc_mask_m``, all in units of length, must lie in ``[1e-12, 1e6]``.

    Returns:
        tuple: ``(signed_value, grad, hard_signed_value)``; see the module docstring.
    """
    minimum_distance = _require_public_scalar("minimum_distance", minimum_distance)
    hard_min, smooth_min, point_gradients = soft_min_pair_distance(
        [curve.gamma()],
        [(0, 0)],
        temperature,
        neighbor_skip=neighbor_skip,
        arc_mask_m=arc_mask_m,
    )
    if np.isinf(hard_min):
        return _no_pair_result(minimum_distance, objective_optimizable)
    grad = _gradient_over_free_dofs(
        _curve_derivative([curve], point_gradients), objective_optimizable
    )
    signed_value = float(minimum_distance) - smooth_min
    hard_signed_value = float(minimum_distance) - hard_min
    return signed_value, -grad, hard_signed_value


def smooth_min_curve_surface_signed_constraint(
    curves,
    surface,
    minimum_distance,
    temperature,
    objective_optimizable,
):
    """
    Signed constraint ``minimum_distance - min dist(curve_i, surface)`` between the
    quadrature points of the curves and of the surface.

    ``minimum_distance`` and the smoothing ``temperature``, both in units of length,
    must lie in ``[1e-12, 1e6]``. The gradient includes the surface dofs if
    ``objective_optimizable`` depends on them. With no curves the result is
    ``-minimum_distance`` with a zero gradient.

    Returns:
        tuple: ``(signed_value, grad, hard_signed_value)``; see the module docstring.
    """
    minimum_distance = _require_public_scalar("minimum_distance", minimum_distance)
    temperature = _require_public_scalar("temperature", temperature)
    surface_gamma = require_sample_coordinates(surface.gamma())
    point_sets = [require_sample_coordinates(curve.gamma()) for curve in curves]
    if not curves:
        return _no_pair_result(minimum_distance, objective_optimizable)
    point_sets.append(surface_gamma.reshape((-1, 3)))
    surface_index = len(curves)
    hard_min, smooth_min, point_gradients = soft_min_pair_distance(
        point_sets,
        [(curve_index, surface_index) for curve_index in range(len(curves))],
        temperature,
    )
    derivative = _curve_derivative(curves, point_gradients[:surface_index])
    surface_gradient = point_gradients[surface_index]
    if np.any(surface_gradient):
        derivative += surface_dgamma_by_dcoeff_derivative(
            surface,
            surface_gradient.reshape(surface_gamma.shape),
        )
    grad = _gradient_over_free_dofs(derivative, objective_optimizable)
    signed_value = float(minimum_distance) - smooth_min
    hard_signed_value = float(minimum_distance) - hard_min
    return signed_value, -grad, hard_signed_value
