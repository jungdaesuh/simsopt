"""JIT-compilable, float64 Biot-Savart magnetic field kernels and Optimizable wrapper."""

from __future__ import annotations

import copy
from enum import Enum
from functools import lru_cache, partial
import sys
from typing import NoReturn

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
from scipy import constants as _scipy_constants

from simsopt._core.derivative import Derivative
from simsopt._core.json import GSONDecoder
from simsopt._core.optimizable import Optimizable

from ._device import _device_context, ensure_x64, jit, resolve_device, to_device_f64

_MU0_OVER_4PI = _scipy_constants.mu_0 / (4.0 * np.pi)

# Default tiling sizes for coil chunks, quadrature blocks, and point chunks.
COIL_CHUNK_SIZE = 64
QUADRATURE_BLOCK_SIZE = 64
POINT_CHUNK_SIZE = 256
_HESSIAN_POINT_CHUNK_DIVISOR = 8
_SYM6_PAIRS = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
_SYM6_UNPACK_INDEX = ((0, 1, 2), (1, 3, 4), (2, 4, 5))


def hessian_point_chunk_size(point_chunk_size: int) -> int:
    """Return the spatial-Hessian point tile size for a value tile size.

    Analytical spatial-Hessian kernels materialize 6 symmetric derivative pairs
    (18 components for ``d2B/dXdX``) per point-quadrature pair, so they tile
    points at one eighth of ``point_chunk_size`` (or ``0`` when tiling is disabled).

    Args:
        point_chunk_size (int): Value/Jacobian point tile size (non-positive disables tiling).

    Returns:
        int: Derived point tile size for spatial-Hessian kernels (``0`` if disabled).
    """
    return 0 if point_chunk_size <= 0 else max(1, point_chunk_size // _HESSIAN_POINT_CHUNK_DIVISOR)


class _Integrand(Enum):
    B = "B"
    A = "A"


class _DiffMode(Enum):
    VALUE = "value"
    JACOBIAN = "jacobian"
    HESSIAN = "hessian"
    VALUE_AND_JACOBIAN = "value_and_jacobian"


def _slice_block(array: jax.Array, axis: int, start, size: int) -> jax.Array:
    zero = jnp.asarray(0, dtype=jnp.int64)
    starts = (zero,) * axis + (jnp.asarray(start, dtype=jnp.int64),) + (zero,) * (array.ndim - axis - 1)
    sizes = array.shape[:axis] + (size,) + array.shape[axis + 1 :]
    return lax.dynamic_slice(array, starts, sizes)


def _pairwise_sum_axis1(array: jax.Array) -> jax.Array:
    """Sum ``array`` along axis 1 using a fixed binary tree without transposing."""
    n = array.shape[1]
    if n == 0:
        return jnp.sum(array, axis=1)
    if n == 1:
        return array[:, 0, ...]
    pow2 = 1 << (n - 1).bit_length()
    reduced = array
    if pow2 > n:
        pad = jnp.zeros((array.shape[0], pow2 - n) + array.shape[2:], dtype=array.dtype)
        reduced = jnp.concatenate((array, pad), axis=1)
    while reduced.shape[1] > 1:
        pair_shape = (reduced.shape[0], reduced.shape[1] // 2, 2) + reduced.shape[2:]
        reduced = jnp.sum(jnp.reshape(reduced, pair_shape), axis=2)
    return reduced[:, 0, ...]


def _tree_add(left, right):
    return jax.tree.map(lambda a, b: a + b, left, right)


def _block_sum(arrays, *, axis: int, block_size: int, zero, reduce_block):
    """Sum block reductions of ``arrays`` along ``axis``; nonpositive size disables tiling."""
    count = arrays[0].shape[axis]
    if block_size <= 0 or count <= block_size:
        return reduce_block(*arrays)
    if count <= 2 * block_size:
        first = tuple(_slice_block(a, axis, 0, block_size) for a in arrays)
        second = tuple(_slice_block(a, axis, block_size, count - block_size) for a in arrays)
        return _tree_add(reduce_block(*first), reduce_block(*second))

    full_blocks, tail_size = divmod(count, block_size)

    def body(block_idx, acc):
        start = block_idx * block_size
        return _tree_add(acc, reduce_block(*(_slice_block(a, axis, start, block_size) for a in arrays)))

    total = lax.fori_loop(0, full_blocks, body, zero)
    if tail_size:
        tail = (slice(None),) * axis + (slice(full_blocks * block_size, None),)
        total = _tree_add(total, reduce_block(*(a[tail] for a in arrays)))
    return total


def _quadrature_block_sum(
    x, gammas, gammadashs, currents, *, block_size: int, integrand, num_components: int = 3
):
    """Return current-weighted quadrature sums as component-major scalars."""

    def block_sum(block_gammas, block_gammadashs):
        # Contract each block's per-coil sum with currents before any stack, add,
        # or 1/Q scale so XLA does not fuse a length-3 axis into the Q reduction
        # (`openxla/xla#52437`).
        return tuple(
            jnp.einsum(
                "c,c->",
                currents,
                _pairwise_sum_axis1(component),
                precision=lax.Precision.HIGHEST,
            )
            for component in integrand(x, block_gammas, block_gammadashs)
        )

    return _block_sum(
        (gammas, gammadashs),
        axis=1,
        block_size=block_size,
        zero=(jnp.zeros((), dtype=jnp.float64),) * num_components,
        reduce_block=block_sum,
    )


def _point_chunk_reduce_many(arrays: tuple[jax.Array, ...], chunk_kernel, chunk_size: int):
    """Evaluate ``chunk_kernel(*chunks)`` along axis 0, optionally tiled by ``chunk_size``."""
    point_count = arrays[0].shape[0]
    if point_count == 0 or chunk_size <= 0 or point_count <= chunk_size:
        return chunk_kernel(*arrays)

    def update_slice(acc_tree, chunk_tree, start_idx):
        return jax.tree.map(
            lambda acc, upd: lax.dynamic_update_slice(
                acc,
                upd,
                (jnp.asarray(start_idx, dtype=jnp.int64),)
                + (jnp.asarray(0, dtype=jnp.int64),) * (acc.ndim - 1),
            ),
            acc_tree,
            chunk_tree,
        )

    full_chunks, tail_size = divmod(point_count, chunk_size)
    remat_chunk = jax.checkpoint(chunk_kernel)
    first = remat_chunk(*(_slice_block(a, 0, 0, chunk_size) for a in arrays))
    result = update_slice(
        jax.tree.map(lambda leaf: jnp.zeros((point_count,) + leaf.shape[1:], dtype=leaf.dtype), first),
        first,
        0,
    )

    def body(chunk_idx, acc):
        start = chunk_idx * chunk_size
        return update_slice(
            acc,
            remat_chunk(*(_slice_block(a, 0, start, chunk_size) for a in arrays)),
            start,
        )

    result = lax.fori_loop(1, full_chunks, body, result)
    if tail_size:
        tail_start = full_chunks * chunk_size
        result = update_slice(result, remat_chunk(*(a[tail_start:] for a in arrays)), tail_start)
    return result


def _point_chunk_reduce(points: jax.Array, chunk_kernel, chunk_size: int):
    """Evaluate ``chunk_kernel`` over points, optionally tiled by ``chunk_size``."""
    return _point_chunk_reduce_many((points,), chunk_kernel, chunk_size)


# Component-major integrands keep separate (C, Qb) arrays with no trailing length-3
# axis so XLA does not assign a minor length-3 layout inside the Q reduction (`openxla/xla#52437`).
def _biot_savart_B_integrand(x, gammas, gammadashs):
    rx = x[0] - gammas[..., 0]
    ry = x[1] - gammas[..., 1]
    rz = x[2] - gammas[..., 2]
    r_inv = lax.rsqrt(rx * rx + ry * ry + rz * rz)
    r_inv3 = r_inv * (r_inv * r_inv)
    tx, ty, tz = gammadashs[..., 0], gammadashs[..., 1], gammadashs[..., 2]
    return (
        (ty * rz - tz * ry) * r_inv3,
        (tz * rx - tx * rz) * r_inv3,
        (tx * ry - ty * rx) * r_inv3,
    )


def _biot_savart_B_and_dB_integrand(x, gammas, gammadashs):
    rx, ry, rz = x[0] - gammas[..., 0], x[1] - gammas[..., 1], x[2] - gammas[..., 2]
    r_inv = lax.rsqrt(rx * rx + ry * ry + rz * rz)
    r_inv2 = r_inv * r_inv
    r_inv3 = r_inv2 * r_inv
    tx, ty, tz = gammadashs[..., 0], gammadashs[..., 1], gammadashs[..., 2]

    bx, by, bz = (ty * rz - tz * ry) * r_inv3, (tz * rx - tx * rz) * r_inv3, (tx * ry - ty * rx) * r_inv3
    tx3, ty3, tz3 = tx * r_inv3, ty * r_inv3, tz * r_inv3
    three = jnp.asarray(3.0, dtype=jnp.float64)
    sx, sy, sz = three * rx * r_inv2, three * ry * r_inv2, three * rz * r_inv2
    # dB[j, l] = partial_j B_l = (gammadash x e_j)_l / r^3 - 3 r_j B_l / r^2.
    # Compute all 9 entries directly (never trace-eliminate dB_zz; avoids cancellation).
    return (
        bx,
        by,
        bz,
        -sx * bx,
        tz3 - sx * by,
        -ty3 - sx * bz,
        -tz3 - sy * bx,
        -sy * by,
        tx3 - sy * bz,
        ty3 - sz * bx,
        -tx3 - sz * by,
        -sz * bz,
    )


def _biot_savart_dB_integrand(x, gammas, gammadashs):
    return _biot_savart_B_and_dB_integrand(x, gammas, gammadashs)[3:]


def _biot_savart_d2B_sym6_integrand(x, gammas, gammadashs):
    """Symmetric 6-pair (18-component) analytical spatial Hessian integrand for ``B``."""
    rx, ry, rz = x[0] - gammas[..., 0], x[1] - gammas[..., 1], x[2] - gammas[..., 2]
    r_inv = lax.rsqrt(rx * rx + ry * ry + rz * rz)
    r_inv2 = r_inv * r_inv
    r_inv5 = (r_inv2 * r_inv) * r_inv2
    m3_r5 = jnp.asarray(-3.0, dtype=jnp.float64) * r_inv5
    f15_r7 = jnp.asarray(15.0, dtype=jnp.float64) * (r_inv5 * r_inv2)

    tx, ty, tz = gammadashs[..., 0], gammadashs[..., 1], gammadashs[..., 2]
    cx, cy, cz = ty * rz - tz * ry, tz * rx - tx * rz, tx * ry - ty * rx
    # Compute all 6 unique symmetric pairs directly (never Laplace-eliminate zz).
    r_arr = (rx, ry, rz)
    t_cross_e = ((None, tz, -ty), (-tz, None, tx), (ty, -tx, None))
    out = []
    for i, j in _SYM6_PAIRS:
        ri, rj = r_arr[i], r_arr[j]
        f3 = f15_r7 * ri * rj + (m3_r5 if i == j else 0.0)
        for comp_idx, cl in enumerate((cx, cy, cz)):
            t_ej, t_ei = t_cross_e[j][comp_idx], t_cross_e[i][comp_idx]
            term12 = t_ej * ri if t_ej is not None else None
            if t_ei is not None:
                term12 = (t_ei * rj) if term12 is None else (term12 + t_ei * rj)
            out.append(f3 * cl if term12 is None else (m3_r5 * term12 + f3 * cl))
    return tuple(out)


def _unpack_sym6_hessian(flat18: jax.Array) -> jax.Array:
    """Unpack 6 symmetric derivative pairs ``(..., 18)`` into ``(..., 3, 3, 3)``."""
    sym6 = jnp.reshape(flat18, flat18.shape[:-1] + (6, 3))
    return sym6[..., jnp.asarray(_SYM6_UNPACK_INDEX, dtype=jnp.int32), :]


def _biot_savart_B_vjp_points_integrand(x, v, gammas, gammadashs):
    """Pullback integrand of ``v . B(x)`` w.r.t. ``x`` via translation invariance ``d_x = -d_gamma``."""
    rx, ry, rz = x[0] - gammas[..., 0], x[1] - gammas[..., 1], x[2] - gammas[..., 2]
    r_inv = lax.rsqrt(rx * rx + ry * ry + rz * rz)
    r_inv2 = r_inv * r_inv
    r_inv3 = r_inv2 * r_inv
    tx, ty, tz = gammadashs[..., 0], gammadashs[..., 1], gammadashs[..., 2]
    vx, vy, vz = v[0], v[1], v[2]
    tr_dot_v = (ty * rz - tz * ry) * vx + (tz * rx - tx * rz) * vy + (tx * ry - ty * rx) * vz
    s = jnp.asarray(-3.0, dtype=jnp.float64) * tr_dot_v * r_inv3 * r_inv2
    return (
        (tz * vy - ty * vz) * r_inv3 + rx * s,
        (tx * vz - tz * vx) * r_inv3 + ry * s,
        (ty * vx - tx * vy) * r_inv3 + rz * s,
    )


def _vjp_block_geom(p_pts, g_blk, gd_blk):
    """Shared minor-axis-P displacement and inverse-distance powers for analytical VJP blocks."""
    rx = p_pts[None, None, :, 0] - g_blk[:, :, None, 0]
    ry = p_pts[None, None, :, 1] - g_blk[:, :, None, 1]
    rz = p_pts[None, None, :, 2] - g_blk[:, :, None, 2]
    r_inv = lax.rsqrt(rx * rx + ry * ry + rz * rz)
    r_inv2 = r_inv * r_inv
    r_inv3 = r_inv2 * r_inv
    return rx, ry, rz, r_inv, r_inv2, r_inv3, gd_blk[:, :, None, 0], gd_blk[:, :, None, 1], gd_blk[:, :, None, 2]


def _B_vjp_slot(rx, ry, rz, r_inv3, r_inv5_3, tx, ty, tz, p_v):
    """Analytical ``B`` pullback slot from precomputed displacement scalars."""
    vx, vy, vz = p_v[None, None, :, 0], p_v[None, None, :, 1], p_v[None, None, :, 2]
    # u_t = sum_p (r x v) / r^3; scalar triple product (t x r) . v == t . (r x v).
    rxv_x, rxv_y, rxv_z = ry * vz - rz * vy, rz * vx - rx * vz, rx * vy - ry * vx
    s = (tx * rxv_x + ty * rxv_y + tz * rxv_z) * r_inv5_3
    return (
        jnp.sum(rxv_x * r_inv3, axis=2),
        jnp.sum(rxv_y * r_inv3, axis=2),
        jnp.sum(rxv_z * r_inv3, axis=2),
        jnp.sum((ty * vz - tz * vy) * r_inv3 + rx * s, axis=2),
        jnp.sum((tz * vx - tx * vz) * r_inv3 + ry * s, axis=2),
        jnp.sum((tx * vy - ty * vx) * r_inv3 + rz * s, axis=2),
    )


def _dB_vjp_slot(rx, ry, rz, r_inv3, r_inv5_3, r_inv7_15, tx, ty, tz, p_vg):
    """Analytical ``dB/dX`` pullback slot from precomputed displacement scalars."""
    cx, cy, cz = ty * rz - tz * ry, tz * rx - tx * rz, tx * ry - ty * rx
    r_arr = (rx, ry, rz)
    utx = uty = utz = ugx = ugy = ugz = jnp.zeros_like(rx)
    for k in range(3):
        vkx, vky, vkz = p_vg[None, None, :, k, 0], p_vg[None, None, :, k, 1], p_vg[None, None, :, k, 2]
        rk = r_arr[k]
        rk_r5 = rk * r_inv5_3
        rxvk_x, rxvk_y, rxvk_z = ry * vkz - rz * vky, rz * vkx - rx * vkz, rx * vky - ry * vkx
        c_dot_vk = cx * vkx + cy * vky + cz * vkz
        if k == 0:
            utx = utx - rxvk_x * rk_r5
            uty = uty - vkz * r_inv3 - rxvk_y * rk_r5
            utz = utz + vky * r_inv3 - rxvk_z * rk_r5
            te_dot_v = tz * vky - ty * vkz
            ugx = ugx + c_dot_vk * r_inv5_3
        elif k == 1:
            utx = utx + vkz * r_inv3 - rxvk_x * rk_r5
            uty = uty - rxvk_y * rk_r5
            utz = utz - vkx * r_inv3 - rxvk_z * rk_r5
            te_dot_v = -tz * vkx + tx * vkz
            ugy = ugy + c_dot_vk * r_inv5_3
        else:
            utx = utx - vky * r_inv3 - rxvk_x * rk_r5
            uty = uty + vkx * r_inv3 - rxvk_y * rk_r5
            utz = utz - rxvk_z * rk_r5
            te_dot_v = ty * vkx - tx * vky
            ugz = ugz + c_dot_vk * r_inv5_3
        r_coeff = te_dot_v * r_inv5_3 - c_dot_vk * rk * r_inv7_15
        ugx = ugx + (vky * tz - vkz * ty) * rk_r5 + rx * r_coeff
        ugy = ugy + (vkz * tx - vkx * tz) * rk_r5 + ry * r_coeff
        ugz = ugz + (vkx * ty - vky * tx) * rk_r5 + rz * r_coeff

    return tuple(jnp.sum(comp, axis=2) for comp in (utx, uty, utz, ugx, ugy, ugz))


def _biot_savart_B_vjp_coils_block(p_pts, p_v, g_blk, gd_blk):
    rx, ry, rz, _r1, r_inv2, r_inv3, tx, ty, tz = _vjp_block_geom(p_pts, g_blk, gd_blk)
    r_inv5_3 = jnp.asarray(3.0, dtype=jnp.float64) * (r_inv3 * r_inv2)
    return _B_vjp_slot(rx, ry, rz, r_inv3, r_inv5_3, tx, ty, tz, p_v)


def _biot_savart_dB_vjp_coils_block(p_pts, p_vg, g_blk, gd_blk):
    rx, ry, rz, _r1, r_inv2, r_inv3, tx, ty, tz = _vjp_block_geom(p_pts, g_blk, gd_blk)
    r_inv5 = r_inv3 * r_inv2
    r_inv5_3 = jnp.asarray(3.0, dtype=jnp.float64) * r_inv5
    r_inv7_15 = jnp.asarray(15.0, dtype=jnp.float64) * (r_inv5 * r_inv2)
    return _dB_vjp_slot(rx, ry, rz, r_inv3, r_inv5_3, r_inv7_15, tx, ty, tz, p_vg)


def _biot_savart_B_and_dB_vjp_coils_block(p_pts, p_v, p_vg, g_blk, gd_blk):
    rx, ry, rz, _r1, r_inv2, r_inv3, tx, ty, tz = _vjp_block_geom(p_pts, g_blk, gd_blk)
    r_inv5 = r_inv3 * r_inv2
    r_inv5_3 = jnp.asarray(3.0, dtype=jnp.float64) * r_inv5
    r_inv7_15 = jnp.asarray(15.0, dtype=jnp.float64) * (r_inv5 * r_inv2)
    return _B_vjp_slot(rx, ry, rz, r_inv3, r_inv5_3, tx, ty, tz, p_v) + _dB_vjp_slot(
        rx, ry, rz, r_inv3, r_inv5_3, r_inv7_15, tx, ty, tz, p_vg
    )


def _A_vjp_slot(rx, ry, rz, r_inv, r_inv3, tx, ty, tz, p_v):
    """Analytical ``A`` pullback slot from precomputed displacement scalars."""
    vx, vy, vz = p_v[None, None, :, 0], p_v[None, None, :, 1], p_v[None, None, :, 2]
    vt = (vx * tx + vy * ty + vz * tz) * r_inv3
    return (
        jnp.sum(vx * r_inv, axis=2),
        jnp.sum(vy * r_inv, axis=2),
        jnp.sum(vz * r_inv, axis=2),
        jnp.sum(rx * vt, axis=2),
        jnp.sum(ry * vt, axis=2),
        jnp.sum(rz * vt, axis=2),
    )


def _dA_vjp_slot(rx, ry, rz, r_inv3, r_inv5_3, tx, ty, tz, p_vg):
    """Analytical ``dA/dX`` pullback slot from precomputed displacement scalars."""
    r_arr = (rx, ry, rz)
    utx = uty = utz = dot_sum = jnp.zeros_like(rx)
    vt_list = []
    for k in range(3):
        vkx, vky, vkz = p_vg[None, None, :, k, 0], p_vg[None, None, :, k, 1], p_vg[None, None, :, k, 2]
        rk_r3 = r_arr[k] * r_inv3
        utx, uty, utz = utx - vkx * rk_r3, uty - vky * rk_r3, utz - vkz * rk_r3
        vtk = vkx * tx + vky * ty + vkz * tz
        vt_list.append(vtk)
        dot_sum = dot_sum + vtk * r_arr[k]
    s_r5 = dot_sum * r_inv5_3
    return tuple(
        jnp.sum(comp, axis=2)
        for comp in (
            utx,
            uty,
            utz,
            vt_list[0] * r_inv3 - rx * s_r5,
            vt_list[1] * r_inv3 - ry * s_r5,
            vt_list[2] * r_inv3 - rz * s_r5,
        )
    )


def _biot_savart_A_vjp_coils_block(p_pts, p_v, g_blk, gd_blk):
    rx, ry, rz, r_inv, _r2, r_inv3, tx, ty, tz = _vjp_block_geom(p_pts, g_blk, gd_blk)
    return _A_vjp_slot(rx, ry, rz, r_inv, r_inv3, tx, ty, tz, p_v)


def _biot_savart_dA_vjp_coils_block(p_pts, p_vg, g_blk, gd_blk):
    rx, ry, rz, _r1, r_inv2, r_inv3, tx, ty, tz = _vjp_block_geom(p_pts, g_blk, gd_blk)
    r_inv5_3 = jnp.asarray(3.0, dtype=jnp.float64) * (r_inv3 * r_inv2)
    return _dA_vjp_slot(rx, ry, rz, r_inv3, r_inv5_3, tx, ty, tz, p_vg)


def _biot_savart_A_and_dA_vjp_coils_block(p_pts, p_v, p_vg, g_blk, gd_blk):
    rx, ry, rz, r_inv, r_inv2, r_inv3, tx, ty, tz = _vjp_block_geom(p_pts, g_blk, gd_blk)
    r_inv5_3 = jnp.asarray(3.0, dtype=jnp.float64) * (r_inv3 * r_inv2)
    return _A_vjp_slot(rx, ry, rz, r_inv, r_inv3, tx, ty, tz, p_v) + _dA_vjp_slot(
        rx, ry, rz, r_inv3, r_inv5_3, tx, ty, tz, p_vg
    )


def _tile_coil_quad_vjp(
    point_arrays: tuple[jax.Array, ...],
    gammas: jax.Array,
    gammadashs: jax.Array,
    currents: jax.Array,
    *,
    coil_cs: int,
    quad_bs: int,
    point_bs: int,
    num_slots: int,
    reduce_p_block,
):
    """Tile an analytical coil/quadrature VJP over ``(C, Q, P)`` with bounded temp memory.

    ``reduce_p_block(*p_chunks, g_blk, gd_blk)`` returns ``6 * num_slots`` component-major
    ``(Cb, Qb)`` arrays ordered per slot as ``(utx, uty, utz, ugx, ugy, ugz)``. Current
    derivatives use Euler homogeneity ``sum_q gammadash . u_t`` (valid at ``currents == 0``).
    """
    n_coils, n_quad, _ = gammas.shape
    n_points = point_arrays[0].shape[0]
    if n_coils == 0 or n_quad == 0 or n_points == 0:
        empty_slot = (
            jnp.zeros((n_coils, n_quad, 3), dtype=jnp.float64),
            jnp.zeros((n_coils, n_quad, 3), dtype=jnp.float64),
            jnp.zeros((n_coils,), dtype=jnp.float64),
        )
        return empty_slot if num_slots == 1 else (empty_slot,) * num_slots

    scale = jnp.asarray(_MU0_OVER_4PI / n_quad, dtype=jnp.float64)
    n_comp = 6 * num_slots

    def eval_tile(g_blk, gd_blk):
        c_b, q_b, _ = g_blk.shape
        zero = (jnp.zeros((c_b, q_b), dtype=jnp.float64),) * n_comp
        return _block_sum(
            point_arrays,
            axis=0,
            block_size=point_bs,
            zero=zero,
            reduce_block=lambda *p_chunks: reduce_p_block(*p_chunks, g_blk, gd_blk),
        )

    def unpack_tile(raw, gd_blk, curr_blk):
        curr_bc = curr_blk[:, None, None]
        gdx, gdy, gdz = gd_blk[:, :, 0], gd_blk[:, :, 1], gd_blk[:, :, 2]
        slots = []
        for s_idx in range(num_slots):
            base = 6 * s_idx
            utx, uty, utz = raw[base], raw[base + 1], raw[base + 2]
            ut = scale * jnp.stack((utx, uty, utz), axis=-1)
            ug = scale * jnp.stack(raw[base + 3 : base + 6], axis=-1)
            dc_inc = scale * jnp.sum(gdx * utx + gdy * uty + gdz * utz, axis=1)
            slots.append((curr_bc * ug, curr_bc * ut, dc_inc))
        return tuple(slots)

    if (coil_cs <= 0 or n_coils <= coil_cs) and (quad_bs <= 0 or n_quad <= quad_bs):
        slots = unpack_tile(eval_tile(gammas, gammadashs), gammadashs, currents)
        return slots[0] if num_slots == 1 else slots

    acc0 = tuple(
        (
            jnp.zeros((n_coils, n_quad, 3), dtype=jnp.float64),
            jnp.zeros((n_coils, n_quad, 3), dtype=jnp.float64),
            jnp.zeros((n_coils,), dtype=jnp.float64),
        )
        for _ in range(num_slots)
    )
    zero64 = jnp.asarray(0, dtype=jnp.int64)
    c_full, c_tail = divmod(n_coils, coil_cs) if coil_cs > 0 else (0, n_coils)

    def process_c_slice(c_start, c_size, acc):
        g_c = _slice_block(gammas, 0, c_start, c_size)
        gd_c = _slice_block(gammadashs, 0, c_start, c_size)
        curr_c = _slice_block(currents, 0, c_start, c_size)
        q_full, q_tail = divmod(n_quad, quad_bs) if quad_bs > 0 else (0, n_quad)
        c_start64 = jnp.asarray(c_start, dtype=jnp.int64)

        def process_q_slice(q_start, q_size, q_acc):
            g_b = _slice_block(g_c, 1, q_start, q_size)
            gd_b = _slice_block(gd_c, 1, q_start, q_size)
            tile_slots = unpack_tile(eval_tile(g_b, gd_b), gd_b, curr_c)
            q_start64 = jnp.asarray(q_start, dtype=jnp.int64)
            updated = []
            for (dg_a, dgd_a, dc_a), (dg_t, dgd_t, dc_inc) in zip(q_acc, tile_slots):
                dg_a = lax.dynamic_update_slice(dg_a, dg_t, (c_start64, q_start64, zero64))
                dgd_a = lax.dynamic_update_slice(dgd_a, dgd_t, (c_start64, q_start64, zero64))
                dc_cur = lax.dynamic_slice(dc_a, (c_start64,), (c_size,))
                dc_a = lax.dynamic_update_slice(dc_a, dc_cur + dc_inc, (c_start64,))
                updated.append((dg_a, dgd_a, dc_a))
            return tuple(updated)

        cur = acc
        if q_full > 0:
            cur = lax.fori_loop(0, q_full, lambda qi, a: process_q_slice(qi * quad_bs, quad_bs, a), cur)
        if q_tail > 0:
            cur = process_q_slice(q_full * quad_bs, q_tail, cur)
        return cur

    if c_full > 0:
        acc0 = lax.fori_loop(0, c_full, lambda ci, a: process_c_slice(ci * coil_cs, coil_cs, a), acc0)
    if c_tail > 0:
        acc0 = process_c_slice(c_full * coil_cs, c_tail, acc0)
    return acc0[0] if num_slots == 1 else acc0


def _make_A_gemm_kernel(diff_mode, coil_cs: int, quad_bs: int, point_cs: int):
    """Build a bilinear GEMM-factored vector-potential kernel (never splits ``x - gamma``)."""
    out_tail = (3,) if diff_mode is _DiffMode.VALUE else ((3, 3) if diff_mode is _DiffMode.JACOBIAN else (3, 3, 3))
    kernel_point_cs = hessian_point_chunk_size(point_cs) if diff_mode is _DiffMode.HESSIAN else point_cs
    cq_bs = coil_cs * quad_bs if (coil_cs > 0 and quad_bs > 0) else 0

    def kernel(points, gammas, gammadashs, currents):
        n_points = points.shape[0]
        n_coils, n_quad, _ = gammas.shape
        if n_points == 0 or n_coils == 0 or n_quad == 0:
            return jnp.zeros((n_points,) + out_tail, dtype=jnp.float64)

        n_nodes = n_coils * n_quad
        scale = jnp.asarray(_MU0_OVER_4PI / n_quad, dtype=jnp.float64)
        g_flat = jnp.reshape(gammas, (n_nodes, 3))
        wt = jnp.reshape(gammadashs * currents[:, None, None], (n_nodes, 3))

        def chunk_fn(p_blk):
            def dot_wt(mat, wt_b):
                return lax.dot_general(mat, wt_b, (((1,), (0,)), ((), ())), precision=lax.Precision.HIGHEST)

            def reduce_nodes(g_b, wt_b):
                rx = p_blk[:, None, 0] - g_b[None, :, 0]
                ry = p_blk[:, None, 1] - g_b[None, :, 1]
                rz = p_blk[:, None, 2] - g_b[None, :, 2]
                r_inv = lax.rsqrt(rx * rx + ry * ry + rz * rz)
                if diff_mode is _DiffMode.VALUE:
                    return dot_wt(r_inv, wt_b)
                r_inv2 = r_inv * r_inv
                r_inv3 = r_inv2 * r_inv
                if diff_mode is _DiffMode.JACOBIAN:
                    neg_r3 = -r_inv3
                    return jnp.stack((dot_wt(rx * neg_r3, wt_b), dot_wt(ry * neg_r3, wt_b), dot_wt(rz * neg_r3, wt_b)), axis=1)
                if diff_mode is _DiffMode.HESSIAN:
                    # Compute all 6 symmetric pairs directly (never Laplace-eliminate zz).
                    t3_r5 = jnp.asarray(3.0, dtype=jnp.float64) * (r_inv3 * r_inv2)
                    h_list = (
                        t3_r5 * rx * rx - r_inv3,
                        t3_r5 * rx * ry,
                        t3_r5 * rx * rz,
                        t3_r5 * ry * ry - r_inv3,
                        t3_r5 * ry * rz,
                        t3_r5 * rz * rz - r_inv3,
                    )
                    sym6 = jnp.stack([dot_wt(h_ij, wt_b) for h_ij in h_list], axis=1)
                    return sym6[:, jnp.asarray(_SYM6_UNPACK_INDEX, dtype=jnp.int32), :]
                raise ValueError(f"Unsupported diff mode for A: {diff_mode!r}")

            acc = _block_sum(
                (g_flat, wt),
                axis=0,
                block_size=cq_bs,
                zero=jnp.zeros((p_blk.shape[0],) + out_tail, dtype=jnp.float64),
                reduce_block=reduce_nodes,
            )
            return scale * acc

        return _point_chunk_reduce(points, chunk_fn, kernel_point_cs)

    kernel.__name__ = f"biotsavart_A_{diff_mode.value}"
    return jit(kernel)


def _coil_chunk_quad_sum(
    x, gammas, gammadashs, currents, *, coil_cs: int, quad_bs: int, integrand, num_components: int = 3, zero=None, finalize=None
):
    """Evaluate one point's Biot-Savart integrand over coil and quadrature tiles."""
    zero = jnp.zeros((3,), dtype=jnp.float64) if zero is None else zero
    if currents.shape[0] == 0 or gammas.shape[1] == 0:
        return zero
    finalize = (lambda w, scale: scale * jnp.stack(w)) if finalize is None else finalize

    def reduce_chunk(cg, cgd, cc):
        weighted = _quadrature_block_sum(
            x, cg, cgd, cc, block_size=quad_bs, integrand=integrand, num_components=num_components
        )
        return finalize(weighted, jnp.asarray(_MU0_OVER_4PI / cg.shape[1], dtype=jnp.float64))

    return _block_sum((gammas, gammadashs, currents), axis=0, block_size=coil_cs, zero=zero, reduce_block=reduce_chunk)


_B_MODE_SPECS = {
    _DiffMode.VALUE: (
        _biot_savart_B_integrand,
        3,
        lambda: jnp.zeros((3,), dtype=jnp.float64),
        lambda w, scale: scale * jnp.stack(w),
    ),
    _DiffMode.JACOBIAN: (
        _biot_savart_dB_integrand,
        9,
        lambda: jnp.zeros((3, 3), dtype=jnp.float64),
        lambda w, scale: scale * jnp.reshape(jnp.stack(w), (3, 3)),
    ),
    _DiffMode.HESSIAN: (
        _biot_savart_d2B_sym6_integrand,
        18,
        lambda: jnp.zeros((3, 3, 3), dtype=jnp.float64),
        lambda w, scale: _unpack_sym6_hessian(scale * jnp.stack(w)),
    ),
    _DiffMode.VALUE_AND_JACOBIAN: (
        _biot_savart_B_and_dB_integrand,
        12,
        lambda: (jnp.zeros((3,), dtype=jnp.float64), jnp.zeros((3, 3), dtype=jnp.float64)),
        lambda w, scale: (scale * jnp.stack(w[:3]), scale * jnp.reshape(jnp.stack(w[3:]), (3, 3))),
    ),
}


@lru_cache(maxsize=64)
def _make_kernel(integrand_key, diff_mode, coil_cs: int, quad_bs: int, point_cs: int):
    """Build and JIT-compile a Biot-Savart kernel for the requested tiling."""
    if integrand_key is _Integrand.A:
        return _make_A_gemm_kernel(diff_mode, coil_cs, quad_bs, point_cs)
    if diff_mode not in _B_MODE_SPECS:
        raise ValueError(f"Unsupported diff mode: {diff_mode!r}")
    integrand, num_components, zero_fn, finalize_fn = _B_MODE_SPECS[diff_mode]
    kernel_point_cs = hessian_point_chunk_size(point_cs) if diff_mode is _DiffMode.HESSIAN else point_cs

    def eval_forward(points, gammas, gammadashs, currents):
        return _point_chunk_reduce(
            points,
            lambda chunk: jax.vmap(
                lambda x: _coil_chunk_quad_sum(
                    x,
                    gammas,
                    gammadashs,
                    currents,
                    coil_cs=coil_cs,
                    quad_bs=quad_bs,
                    integrand=integrand,
                    num_components=num_components,
                    zero=zero_fn(),
                    finalize=finalize_fn,
                )
            )(chunk),
            kernel_point_cs,
        )

    if integrand_key is _Integrand.B and diff_mode is _DiffMode.VALUE:

        def eval_points_vjp(points, cotangent, gammas, gammadashs, currents):
            return _point_chunk_reduce_many(
                (points, cotangent),
                lambda p_chunk, v_chunk: jax.vmap(
                    lambda x, v: _coil_chunk_quad_sum(
                        x,
                        gammas,
                        gammadashs,
                        currents,
                        coil_cs=coil_cs,
                        quad_bs=quad_bs,
                        integrand=lambda xx, bg, bgd: _biot_savart_B_vjp_points_integrand(xx, v, bg, bgd),
                    )
                )(p_chunk, v_chunk),
                point_cs,
            )

        @jax.custom_vjp
        def kernel(points, gammas, gammadashs, currents):
            return eval_forward(points, gammas, gammadashs, currents)

        def kernel_fwd(points, gammas, gammadashs, currents):
            return eval_forward(points, gammas, gammadashs, currents), (points, gammas, gammadashs, currents)

        def kernel_bwd(res, cotangent):
            points, gammas, gammadashs, currents = res
            d_g, d_gd, d_curr = _tile_coil_quad_vjp(
                (points, cotangent),
                gammas,
                gammadashs,
                currents,
                coil_cs=coil_cs,
                quad_bs=quad_bs,
                point_bs=point_cs,
                num_slots=1,
                reduce_p_block=_biot_savart_B_vjp_coils_block,
            )
            # XLA dead-code-eliminates d_points whenever points is non-differentiated.
            d_pts = eval_points_vjp(points, cotangent, gammas, gammadashs, currents)
            return (d_pts, d_g, d_gd, d_curr)

        kernel.defvjp(kernel_fwd, kernel_bwd)
    else:
        kernel = eval_forward

    kernel.__name__ = f"biotsavart_{integrand_key.value}_{diff_mode.value}"
    return jit(kernel)


def _get_kernel(integrand_key, diff_mode):
    return _make_kernel(integrand_key, diff_mode, COIL_CHUNK_SIZE, QUADRATURE_BLOCK_SIZE, POINT_CHUNK_SIZE)


_VJP_BLOCKS = {
    (_Integrand.B, _DiffMode.VALUE): (1, _biot_savart_B_vjp_coils_block),
    (_Integrand.B, _DiffMode.JACOBIAN): (1, _biot_savart_dB_vjp_coils_block),
    (_Integrand.B, _DiffMode.VALUE_AND_JACOBIAN): (2, _biot_savart_B_and_dB_vjp_coils_block),
    (_Integrand.A, _DiffMode.VALUE): (1, _biot_savart_A_vjp_coils_block),
    (_Integrand.A, _DiffMode.JACOBIAN): (1, _biot_savart_dA_vjp_coils_block),
    (_Integrand.A, _DiffMode.VALUE_AND_JACOBIAN): (2, _biot_savart_A_and_dA_vjp_coils_block),
}


@lru_cache(maxsize=64)
def _make_vjp_kernel(integrand_key, diff_mode, coil_cs: int, quad_bs: int, point_cs: int):
    """Build and JIT-compile an analytical single- or two-slot coil VJP kernel."""
    num_slots, reduce_block = _VJP_BLOCKS[(integrand_key, diff_mode)]

    if num_slots == 1:

        def kernel(points, cotangent, gammas, gammadashs, currents):
            return _tile_coil_quad_vjp(
                (points, cotangent),
                gammas,
                gammadashs,
                currents,
                coil_cs=coil_cs,
                quad_bs=quad_bs,
                point_bs=point_cs,
                num_slots=1,
                reduce_p_block=reduce_block,
            )

    else:

        def kernel(points, v, vgrad, gammas, gammadashs, currents):
            return _tile_coil_quad_vjp(
                (points, v, vgrad),
                gammas,
                gammadashs,
                currents,
                coil_cs=coil_cs,
                quad_bs=quad_bs,
                point_bs=point_cs,
                num_slots=2,
                reduce_p_block=reduce_block,
            )

    kernel.__name__ = f"biotsavart_{integrand_key.value}_{diff_mode.value}_vjp"
    return jit(kernel)


def _get_vjp_kernel(integrand_key, diff_mode):
    return _make_vjp_kernel(integrand_key, diff_mode, COIL_CHUNK_SIZE, QUADRATURE_BLOCK_SIZE, POINT_CHUNK_SIZE)


def _get_pair_vjp_kernel(integrand_key):
    return _get_vjp_kernel(integrand_key, _DiffMode.VALUE_AND_JACOBIAN)


def _eval_public_kernel(kernel, *args):
    dev_args = tuple(to_device_f64(a) for a in args)
    with _device_context(dev_args[0]):
        return kernel(*dev_args)


def biot_savart_B(points, gammas, gammadashs, currents) -> jax.Array:
    r"""Evaluate the Biot-Savart magnetic field for one rectangular coil group.

    Computes the discretized Biot-Savart law (Jackson, *Classical Electrodynamics*, §5.2)
    over ``Q`` uniform samples of :math:`\phi \in [0, 1)` using CODATA 2022
    :math:`\mu_0` from ``scipy.constants.mu_0``:

    .. math::

        \mathbf{B}(\mathbf{x}) = \frac{\mu_0}{4\pi} \sum_{c=1}^{C} I_c \frac{1}{Q}
        \sum_{q=1}^{Q} \frac{\boldsymbol{\gamma}'_{c,q} \times (\mathbf{x} - \boldsymbol{\gamma}_{c,q})}
        {|\mathbf{x} - \boldsymbol{\gamma}_{c,q}|^3}.

    Evaluation on a filament point is singular. Reverse-mode AD (``jax.grad``,
    ``jax.value_and_grad``, ``jax.vjp``) uses an analytical ``jax.custom_vjp``
    pullback with bounded temporary memory; ``jax.jit``, ``jax.vmap``, and
    reverse-over-reverse HVPs are supported, while direct ``jax.jvp`` / ``jax.jacfwd``
    is unsupported (use ``jax.jacrev``).

    Args:
        points (array-like): Evaluation points, shape ``(P, 3)`` [m].
        gammas (array-like): Coil centerlines, shape ``(C, Q, 3)`` [m].
        gammadashs (array-like): Coil derivatives wrt normalized parameter, shape ``(C, Q, 3)`` [m].
        currents (array-like): Coil currents, shape ``(C,)`` [A].

    Returns:
        jax.Array: Magnetic field :math:`\mathbf{B}`, shape ``(P, 3)`` [T].
    """
    return _eval_public_kernel(_get_kernel(_Integrand.B, _DiffMode.VALUE), points, gammas, gammadashs, currents)


def biot_savart_dB_by_dX(points, gammas, gammadashs, currents) -> jax.Array:
    r"""Evaluate the spatial Jacobian :math:`(\nabla \mathbf{B})_{p,j,l} = \partial B_l / \partial x_j`.

    Args:
        points (array-like): Evaluation points, shape ``(P, 3)`` [m].
        gammas (array-like): Coil centerlines, shape ``(C, Q, 3)`` [m].
        gammadashs (array-like): Coil parameter derivatives, shape ``(C, Q, 3)`` [m].
        currents (array-like): Coil currents, shape ``(C,)`` [A].

    Returns:
        jax.Array: Spatial Jacobian, shape ``(P, 3, 3)`` [T/m], derivative axis before field component.
    """
    return _eval_public_kernel(_get_kernel(_Integrand.B, _DiffMode.JACOBIAN), points, gammas, gammadashs, currents)


def biot_savart_d2B_by_dXdX(points, gammas, gammadashs, currents) -> jax.Array:
    r"""Evaluate the spatial Hessian :math:`\partial_i \partial_j B_l` over :func:`hessian_point_chunk_size` tiles.

    Args:
        points (array-like): Evaluation points, shape ``(P, 3)`` [m].
        gammas (array-like): Coil centerlines, shape ``(C, Q, 3)`` [m].
        gammadashs (array-like): Coil parameter derivatives, shape ``(C, Q, 3)`` [m].
        currents (array-like): Coil currents, shape ``(C,)`` [A].

    Returns:
        jax.Array: Spatial Hessian, shape ``(P, 3, 3, 3)`` [:math:`\mathrm{T/m^2}`].
    """
    return _eval_public_kernel(_get_kernel(_Integrand.B, _DiffMode.HESSIAN), points, gammas, gammadashs, currents)


def biot_savart_A(points, gammas, gammadashs, currents) -> jax.Array:
    r"""Evaluate the Coulomb-gauge vector potential :math:`\mathbf{A}` for one rectangular coil group.

    Computes the discretized Coulomb-gauge vector potential (Jackson,
    *Classical Electrodynamics*, §5.4, eq. 5.32) over ``Q`` uniform samples of
    :math:`\phi \in [0, 1)` using CODATA 2022 :math:`\mu_0` from ``scipy.constants.mu_0``:

    .. math::

        \mathbf{A}(\mathbf{x}) = \frac{\mu_0}{4\pi} \sum_{c=1}^{C} I_c \frac{1}{Q}
        \sum_{q=1}^{Q} \frac{\boldsymbol{\gamma}'_{c,q}}{|\mathbf{x} - \boldsymbol{\gamma}_{c,q}|}.

    Args:
        points (array-like): Evaluation points, shape ``(P, 3)`` [m].
        gammas (array-like): Coil centerlines, shape ``(C, Q, 3)`` [m].
        gammadashs (array-like): Coil parameter derivatives, shape ``(C, Q, 3)`` [m].
        currents (array-like): Coil currents, shape ``(C,)`` [A].

    Returns:
        jax.Array: Magnetic vector potential :math:`\mathbf{A}`, shape ``(P, 3)`` [T*m].
    """
    return _eval_public_kernel(_get_kernel(_Integrand.A, _DiffMode.VALUE), points, gammas, gammadashs, currents)


def biot_savart_dA_by_dX(points, gammas, gammadashs, currents) -> jax.Array:
    r"""Evaluate the spatial Jacobian :math:`(\nabla \mathbf{A})_{p,j,l} = \partial_j A_l`.

    Args:
        points (array-like): Evaluation points, shape ``(P, 3)`` [m].
        gammas (array-like): Coil centerlines, shape ``(C, Q, 3)`` [m].
        gammadashs (array-like): Coil parameter derivatives, shape ``(C, Q, 3)`` [m].
        currents (array-like): Coil currents, shape ``(C,)`` [A].

    Returns:
        jax.Array: Spatial Jacobian, shape ``(P, 3, 3)`` [T], derivative axis before potential component.
    """
    return _eval_public_kernel(_get_kernel(_Integrand.A, _DiffMode.JACOBIAN), points, gammas, gammadashs, currents)


def biot_savart_d2A_by_dXdX(points, gammas, gammadashs, currents) -> jax.Array:
    r"""Evaluate the spatial Hessian :math:`\partial_i \partial_j A_l` over :func:`hessian_point_chunk_size` tiles.

    Args:
        points (array-like): Evaluation points, shape ``(P, 3)`` [m].
        gammas (array-like): Coil centerlines, shape ``(C, Q, 3)`` [m].
        gammadashs (array-like): Coil parameter derivatives, shape ``(C, Q, 3)`` [m].
        currents (array-like): Coil currents, shape ``(C,)`` [A].

    Returns:
        jax.Array: Spatial Hessian, shape ``(P, 3, 3, 3)`` [T/m].
    """
    return _eval_public_kernel(_get_kernel(_Integrand.A, _DiffMode.HESSIAN), points, gammas, gammadashs, currents)


def biot_savart_B_and_dB(points, gammas, gammadashs, currents) -> tuple[jax.Array, jax.Array]:
    r"""Evaluate :math:`(\mathbf{B}, \nabla \mathbf{B})` in one fused tiled pass.

    Args:
        points (array-like): Evaluation points, shape ``(P, 3)`` [m].
        gammas (array-like): Coil centerlines, shape ``(C, Q, 3)`` [m].
        gammadashs (array-like): Coil parameter derivatives, shape ``(C, Q, 3)`` [m].
        currents (array-like): Coil currents, shape ``(C,)`` [A].

    Returns:
        tuple[jax.Array, jax.Array]: ``(B, dB_by_dX)``, shapes ``(P, 3)`` [T] and ``(P, 3, 3)`` [T/m].
    """
    return _eval_public_kernel(
        _get_kernel(_Integrand.B, _DiffMode.VALUE_AND_JACOBIAN), points, gammas, gammadashs, currents
    )


def biot_savart_B_vjp(points, v, gammas, gammadashs, currents) -> tuple[jax.Array, jax.Array, jax.Array]:
    r"""Compute the analytical coil VJP of :math:`\sum_p \mathbf{v}_p \cdot \mathbf{B}_p`.

    Args:
        points (array-like): Evaluation points, shape ``(P, 3)`` [m].
        v (array-like): Magnetic-field cotangent, shape ``(P, 3)``.
        gammas (array-like): Coil centerlines, shape ``(C, Q, 3)`` [m].
        gammadashs (array-like): Coil parameter derivatives, shape ``(C, Q, 3)`` [m].
        currents (array-like): Coil currents, shape ``(C,)`` [A].

    Returns:
        tuple[jax.Array, jax.Array, jax.Array]: ``(d_gammas, d_gammadashs, d_currents)`` with
            shapes ``(C, Q, 3)``, ``(C, Q, 3)``, and ``(C,)``.
    """
    return _eval_public_kernel(_get_vjp_kernel(_Integrand.B, _DiffMode.VALUE), points, v, gammas, gammadashs, currents)


def biot_savart_B_and_dB_vjp(
    points, v, vgrad, gammas, gammadashs, currents
) -> tuple[tuple[jax.Array, jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array]]:
    r"""Compute separate single-pass coil VJPs of :math:`\mathbf{B}` and :math:`\nabla \mathbf{B}`.

    Args:
        points (array-like): Evaluation points, shape ``(P, 3)`` [m].
        v (array-like): Cotangent for :math:`\mathbf{B}`, shape ``(P, 3)``.
        vgrad (array-like): Cotangent for :math:`\nabla \mathbf{B}`, shape ``(P, 3, 3)``,
            derivative axis before field component.
        gammas (array-like): Coil centerlines, shape ``(C, Q, 3)`` [m].
        gammadashs (array-like): Coil parameter derivatives, shape ``(C, Q, 3)`` [m].
        currents (array-like): Coil currents, shape ``(C,)`` [A].

    Returns:
        tuple: Separate ``((dB_g, dB_gd, dB_I), (ddB_g, ddB_gd, ddB_I))`` cotangents (never summed),
            each with shapes ``(C, Q, 3)``, ``(C, Q, 3)``, and ``(C,)``.
    """
    return _eval_public_kernel(
        _get_pair_vjp_kernel(_Integrand.B), points, v, vgrad, gammas, gammadashs, currents
    )


def _group_indices_by_nquad(gammas) -> list[list[int]]:
    by_nquad: dict[int, list[int]] = {}
    for idx, gamma in enumerate(gammas):
        by_nquad.setdefault(gamma.shape[0], []).append(idx)
    return sorted(by_nquad.values(), key=lambda grp: grp[0])


def group_coil_data(gammas_list, gammadashs_list, currents_list):
    """Group coils by quadrature node count while preserving public coil indices.

    Args:
        gammas_list (Sequence[array-like]): Per-coil positions, shapes ``(Q_i, 3)`` [m].
        gammadashs_list (Sequence[array-like]): Per-coil derivatives, shapes ``(Q_i, 3)`` [m].
        currents_list (Sequence[scalar]): Per-coil scalar currents [A].

    Returns:
        list[tuple[jax.Array, jax.Array, jax.Array, list[int]]]: Grouped
            ``(gammas, gammadashs, currents, indices)`` tuples ordered by first coil index.
    """
    ensure_x64()
    if not (len(gammas_list) == len(gammadashs_list) == len(currents_list)):
        raise ValueError("gammas_list, gammadashs_list, and currents_list must have equal length.")
    gammas = [to_device_f64(g) for g in gammas_list]
    gammadashs = [to_device_f64(gd) for gd in gammadashs_list]
    currents = [to_device_f64(c) for c in currents_list]

    return [
        (
            jnp.stack([gammas[i] for i in indices]),
            jnp.stack([gammadashs[i] for i in indices]),
            jnp.stack([currents[i] for i in indices]),
            indices,
        )
        for indices in _group_indices_by_nquad(gammas)
    ]


@jit
def _canonical_points_cyl(points_cyl: jax.Array) -> jax.Array:
    return points_cyl.at[:, 1].set(jnp.fmod(points_cyl[:, 1], jnp.asarray(2.0 * np.pi, dtype=jnp.float64)))


@jit
def _cyl_to_cart(points_cyl: jax.Array) -> jax.Array:
    r, phi, z = points_cyl[:, 0], points_cyl[:, 1], points_cyl[:, 2]
    return jnp.stack((r * jnp.cos(phi), r * jnp.sin(phi), z), axis=1)


@jit
def _cart_to_cyl(points_cart: jax.Array) -> jax.Array:
    x, y, z = points_cart[:, 0], points_cart[:, 1], points_cart[:, 2]
    phi = jnp.arctan2(y, x)
    phi = jnp.where(phi < 0.0, phi + jnp.asarray(2.0 * np.pi, dtype=jnp.float64), phi)
    return jnp.stack((jnp.sqrt(x * x + y * y), phi, z), axis=1)


@jit
def _cart_vectors_to_cyl(vectors: jax.Array, points_cyl: jax.Array) -> jax.Array:
    cos_phi, sin_phi = jnp.cos(points_cyl[:, 1]), jnp.sin(points_cyl[:, 1])
    return jnp.stack(
        (
            cos_phi * vectors[:, 0] + sin_phi * vectors[:, 1],
            -sin_phi * vectors[:, 0] + cos_phi * vectors[:, 1],
            vectors[:, 2],
        ),
        axis=1,
    )


@jit
def _grad_abs_b_from_b_and_db(B: jax.Array, dB: jax.Array) -> jax.Array:
    # Zero field yields 0/0 = NaN, matching C++ MagneticField._GradAbsB_impl.
    return jnp.einsum("pjl,pl->pj", dB, B, precision=lax.Precision.HIGHEST) / jnp.linalg.norm(B, axis=1, keepdims=True)


def _per_coil_batch_size(diff_mode) -> int:
    """Bound concurrent coils in ``_per_group_unit_field`` to cap device temp memory."""
    if COIL_CHUNK_SIZE <= 0:
        return 0
    return max(1, COIL_CHUNK_SIZE // (4 if diff_mode is _DiffMode.HESSIAN else 2))


@partial(jit, static_argnames=("integrand_key", "diff_mode", "batch_size"))
def _per_group_unit_field(points, gammas, gammadashs, integrand_key, diff_mode, batch_size: int):
    unit_current = jnp.ones((1,), dtype=jnp.float64)
    kernel = _get_kernel(integrand_key, diff_mode)

    def eval_one(coil_pair):
        gamma, gammadash = coil_pair
        return kernel(points, gamma[jnp.newaxis, ...], gammadash[jnp.newaxis, ...], unit_current)

    if batch_size <= 0:
        return jax.vmap(eval_one)((gammas, gammadashs))
    return jax.lax.map(eval_one, (gammas, gammadashs), batch_size=batch_size)


class JaxBiotSavart(Optimizable):
    r"""Evaluate closed-coil Biot-Savart magnetic fields with JAX.

    Batches ``simsopt.field.Coil`` geometry by quadrature count, computes in
    ``float64`` on CPU or GPU, and caches outputs through
    :class:`~simsopt._core.optimizable.Optimizable`. Does not subclass
    ``simsoptpp.MagneticField``; field-line tracing, interpolation, and field
    arithmetic remain on :class:`~simsopt.field.BiotSavart`.

    Args:
        coils (Sequence[Coil]): Closed filamentary coils (geometry [m], currents [A]).
        device (str | jax.Device | None): Optional JAX placement (``'cpu'``, ``'gpu'``, ``'cuda'``, or ``jax.Device``).
    """

    def __init__(self, coils, device=None):
        ensure_x64()
        self._device = resolve_device(device)
        self._coils = list(coils)
        self._points_jax = None
        self._points_cyl_jax = None
        self._derived_points_cyl_jax = None
        self._coil_groups = None
        self._geometry_host = None
        self._geometry_dirty = True
        self._current_values = tuple(float(c.current.get_value()) for c in self._coils)
        self._field_outputs: dict = {}
        self.set_points(np.zeros((1, 3), dtype=np.float64))
        Optimizable.__init__(self, x0=np.asarray([]), depends_on=self._coils)

    @property
    def coils(self):
        """list[Coil]: Public copy of the coil list in original order."""
        return list(self._coils)

    def _clear_current_dependent_outputs(self) -> None:
        for key in [k for k in self._field_outputs if not (isinstance(k, tuple) and k[0] == "per_coil")]:
            del self._field_outputs[key]

    def recompute_bell(self, parent=None) -> None:
        """Invalidate cached coil geometry and field evaluations on coil changes."""
        self._geometry_dirty = True
        self._clear_current_dependent_outputs()

    def _currents_for_indices(self, curr_vals: tuple[float, ...], indices: list[int]) -> jax.Array:
        return to_device_f64(
            np.asarray([curr_vals[i] for i in indices], dtype=np.float64), device=self._device, copy_array=False
        )

    def _refresh_group_currents(self, curr_vals: tuple[float, ...]) -> None:
        self._coil_groups = [
            (gammas, gammadashs, self._currents_for_indices(curr_vals, indices), indices)
            for gammas, gammadashs, _old_currents, indices in self._coil_groups
        ]
        self._current_values = curr_vals

    def _ensure_coil_groups(self):
        curr_vals = tuple(float(c.current.get_value()) for c in self._coils)
        if not self._geometry_dirty and self._coil_groups is not None and curr_vals == self._current_values:
            return self._coil_groups

        gammas = [np.asarray(c.curve.gamma(), dtype=np.float64) for c in self._coils]
        gammadashs = [np.asarray(c.curve.gammadash(), dtype=np.float64) for c in self._coils]
        new_geometry_host = tuple(
            (np.stack([gammas[i] for i in indices]), np.stack([gammadashs[i] for i in indices]), indices)
            for indices in _group_indices_by_nquad(gammas)
        )

        same_geometry = (
            self._coil_groups is not None
            and self._geometry_host is not None
            and len(new_geometry_host) == len(self._geometry_host)
            and all(
                idx_new == idx_old and np.array_equal(g_new, g_old) and np.array_equal(gd_new, gd_old)
                for (g_new, gd_new, idx_new), (g_old, gd_old, idx_old) in zip(
                    new_geometry_host, self._geometry_host
                )
            )
        )
        if same_geometry:
            if curr_vals != self._current_values:
                self._refresh_group_currents(curr_vals)
                self._clear_current_dependent_outputs()
            self._geometry_dirty = False
            return self._coil_groups

        self._field_outputs.clear()
        self._coil_groups = [
            (
                to_device_f64(g_stack, device=self._device, copy_array=False),
                to_device_f64(gd_stack, device=self._device, copy_array=False),
                self._currents_for_indices(curr_vals, indices),
                indices,
            )
            for g_stack, gd_stack, indices in new_geometry_host
        ]
        self._geometry_host = new_geometry_host
        self._geometry_dirty = False
        self._current_values = curr_vals
        return self._coil_groups

    def _require_points(self) -> jax.Array:
        if self._points_jax is None:
            raise RuntimeError(
                f"{type(self).__name__} has no evaluation points after clear_points(); "
                "call set_points() before evaluating it."
            )
        return self._points_jax

    def set_points(self, points) -> JaxBiotSavart:
        """Set Cartesian evaluation points, shape ``(P, 3)`` [m], and clear cached outputs."""
        pts = to_device_f64(points, device=self._device, copy_array=True)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"Expected points of shape (P, 3), got {pts.shape}.")
        self._points_jax = pts
        self._points_cyl_jax = None
        self._derived_points_cyl_jax = None
        self._field_outputs.clear()
        return self

    def set_points_cart(self, points) -> JaxBiotSavart:
        """Alias for :meth:`set_points` matching ``BiotSavart.set_points_cart``."""
        return self.set_points(points)

    def set_points_cyl(self, points_cyl) -> JaxBiotSavart:
        """Set cylindrical ``(R, phi, Z)`` evaluation points, shape ``(P, 3)`` [m, rad, m].

        Stored azimuthal angles use ``fmod(phi, 2*pi)`` so on-axis evaluation preserves ``phi``.
        """
        pts_cyl = to_device_f64(points_cyl, device=self._device, copy_array=True)
        if pts_cyl.ndim != 2 or pts_cyl.shape[1] != 3:
            raise ValueError(f"Expected cylindrical points of shape (P, 3), got {pts_cyl.shape}.")
        with _device_context(self._device or pts_cyl):
            canonical_cyl = _canonical_points_cyl(pts_cyl)
            cart = _cyl_to_cart(canonical_cyl)
        self._points_cyl_jax = canonical_cyl
        self._derived_points_cyl_jax = None
        self._points_jax = cart
        self._field_outputs.clear()
        return self

    def get_points_cart_ref(self) -> jax.Array | None:
        """Return the stored Cartesian point buffer, shape ``(P, 3)``, or ``None``."""
        return self._points_jax

    def get_points_cart(self) -> np.ndarray:
        """Return a writable host copy of the Cartesian points, shape ``(P, 3)`` [m]."""
        return np.array(jax.device_get(self._require_points()), dtype=np.float64, copy=True)

    def _basis_points_cyl(self) -> jax.Array:
        if self._points_cyl_jax is not None:
            return self._points_cyl_jax
        if self._derived_points_cyl_jax is None:
            pts = self._require_points()
            with _device_context(self._device or pts):
                self._derived_points_cyl_jax = _cart_to_cyl(pts)
        return self._derived_points_cyl_jax

    def get_points_cyl(self) -> np.ndarray:
        """Return a writable host copy of cylindrical ``(R, phi, Z)`` points, shape ``(P, 3)``."""
        return np.array(jax.device_get(self._basis_points_cyl()), dtype=np.float64, copy=True)

    def clear_points(self) -> None:
        """Clear stored evaluation points and cached field outputs."""
        self._points_jax = None
        self._points_cyl_jax = None
        self._derived_points_cyl_jax = None
        self._field_outputs.clear()

    def _eval_grouped(self, integrand_key, diff_mode, empty_tail):
        points = self._require_points()
        groups = self._ensure_coil_groups()
        cache_key = (integrand_key, diff_mode)
        if cache_key in self._field_outputs:
            return self._field_outputs[cache_key]
        if not groups:
            dev = self._device or (points.device if isinstance(points.device, jax.Device) else None)
            if isinstance(empty_tail[0], tuple):
                result = tuple(
                    to_device_f64(np.zeros((points.shape[0],) + tail, dtype=np.float64), device=dev)
                    for tail in empty_tail
                )
            else:
                result = to_device_f64(np.zeros((points.shape[0],) + empty_tail, dtype=np.float64), device=dev)
        else:
            kernel = _get_kernel(integrand_key, diff_mode)
            with _device_context(self._device or points):
                result = kernel(points, groups[0][0], groups[0][1], groups[0][2])
                for gammas, gammadashs, currents, _indices in groups[1:]:
                    result = _tree_add(result, kernel(points, gammas, gammadashs, currents))
        self._field_outputs[cache_key] = result
        return result

    def _to_cyl(self, vectors: jax.Array) -> jax.Array:
        pts_cyl = self._basis_points_cyl()
        with _device_context(self._device or vectors):
            return _cart_vectors_to_cyl(vectors, pts_cyl)

    def B(self) -> jax.Array:
        """Evaluate the Cartesian magnetic field :math:`\\mathbf{B}`, shape ``(P, 3)`` [T]."""
        return self._eval_grouped(_Integrand.B, _DiffMode.VALUE, (3,))

    def dB_by_dX(self) -> jax.Array:
        """Evaluate the spatial Jacobian :math:`\\nabla \\mathbf{B}`, shape ``(P, 3, 3)`` [T/m]."""
        return self._eval_grouped(_Integrand.B, _DiffMode.JACOBIAN, (3, 3))

    def d2B_by_dXdX(self) -> jax.Array:
        """Evaluate the spatial Hessian :math:`\\nabla \\nabla \\mathbf{B}`, shape ``(P, 3, 3, 3)`` [T/m^2]."""
        return self._eval_grouped(_Integrand.B, _DiffMode.HESSIAN, (3, 3, 3))

    def B_and_dB(self) -> tuple[jax.Array, jax.Array]:
        """Evaluate :math:`(\\mathbf{B}, \\nabla \\mathbf{B})`, shapes ``(P, 3)`` [T] and ``(P, 3, 3)`` [T/m]."""
        self._require_points()
        self._ensure_coil_groups()
        b_key, db_key = (_Integrand.B, _DiffMode.VALUE), (_Integrand.B, _DiffMode.JACOBIAN)
        if b_key in self._field_outputs and db_key in self._field_outputs:
            return self._field_outputs[b_key], self._field_outputs[db_key]
        b_val, db_val = self._eval_grouped(_Integrand.B, _DiffMode.VALUE_AND_JACOBIAN, ((3,), (3, 3)))
        self._field_outputs[b_key], self._field_outputs[db_key] = b_val, db_val
        self._field_outputs.pop((_Integrand.B, _DiffMode.VALUE_AND_JACOBIAN), None)
        return b_val, db_val

    def A(self) -> jax.Array:
        """Evaluate the Cartesian vector potential :math:`\\mathbf{A}`, shape ``(P, 3)`` [T*m]."""
        return self._eval_grouped(_Integrand.A, _DiffMode.VALUE, (3,))

    def dA_by_dX(self) -> jax.Array:
        """Evaluate the spatial Jacobian :math:`\\nabla \\mathbf{A}`, shape ``(P, 3, 3)`` [T]."""
        return self._eval_grouped(_Integrand.A, _DiffMode.JACOBIAN, (3, 3))

    def d2A_by_dXdX(self) -> jax.Array:
        """Evaluate the spatial Hessian :math:`\\nabla \\nabla \\mathbf{A}`, shape ``(P, 3, 3, 3)`` [T/m]."""
        return self._eval_grouped(_Integrand.A, _DiffMode.HESSIAN, (3, 3, 3))

    def AbsB(self) -> jax.Array:
        """Evaluate the magnetic-field magnitude :math:`|\\mathbf{B}|`, shape ``(P, 1)`` [T]."""
        B_val = self.B()
        with _device_context(self._device or B_val):
            return jnp.linalg.norm(B_val, axis=1, keepdims=True)

    def GradAbsB(self) -> jax.Array:
        """Evaluate :math:`\\nabla |\\mathbf{B}|` in Cartesian coordinates, shape ``(P, 3)`` [T/m]."""
        B_val, dB_val = self.B_and_dB()
        with _device_context(self._device or B_val):
            return _grad_abs_b_from_b_and_db(B_val, dB_val)

    def B_cyl(self) -> jax.Array:
        """Evaluate cylindrical components ``(B_R, B_phi, B_Z)``, shape ``(P, 3)`` [T]."""
        return self._to_cyl(self.B())

    def A_cyl(self) -> jax.Array:
        """Evaluate cylindrical components ``(A_R, A_phi, A_Z)``, shape ``(P, 3)`` [T*m]."""
        return self._to_cyl(self.A())

    def GradAbsB_cyl(self) -> jax.Array:
        """Evaluate cylindrical components of :math:`\\nabla |\\mathbf{B}|`, shape ``(P, 3)`` [T/m]."""
        return self._to_cyl(self.GradAbsB())

    def _eval_per_coil_unit(self, integrand_key, diff_mode) -> list[jax.Array]:
        points = self._require_points()
        groups = self._ensure_coil_groups()
        cache_key = ("per_coil", integrand_key, diff_mode)
        cached = self._field_outputs.get(cache_key)
        if cached is None:
            per_coil: list[jax.Array | None] = [None] * len(self._coils)
            batch_size = _per_coil_batch_size(diff_mode)
            with _device_context(self._device or points):
                for gammas, gammadashs, _currents, indices in groups:
                    group_out = _per_group_unit_field(
                        points, gammas, gammadashs, integrand_key, diff_mode, batch_size
                    )
                    for pos, coil_idx in enumerate(indices):
                        per_coil[coil_idx] = group_out[pos]
            cached = tuple(per_coil)
            self._field_outputs[cache_key] = cached
        return list(cached)

    def dB_by_dcoilcurrents(self, compute_derivatives: int = 0) -> list[jax.Array]:
        """Return unit-current magnetic field :math:`\\partial_{I_c} \\mathbf{B}` per coil, shapes ``(P, 3)`` [T/A]."""
        return self._eval_per_coil_unit(_Integrand.B, _DiffMode.VALUE)

    def d2B_by_dXdcoilcurrents(self, compute_derivatives: int = 1) -> list[jax.Array]:
        """Return unit-current spatial Jacobian :math:`\\partial_{I_c} \\nabla \\mathbf{B}` per coil, shapes ``(P, 3, 3)`` [T/(m*A)]."""
        return self._eval_per_coil_unit(_Integrand.B, _DiffMode.JACOBIAN)

    def d3B_by_dXdXdcoilcurrents(self, compute_derivatives: int = 2) -> list[jax.Array]:
        """Return unit-current spatial Hessian :math:`\\partial_{I_c} \\nabla\\nabla \\mathbf{B}` per coil, shapes ``(P, 3, 3, 3)`` [T/(m^2*A)]."""
        return self._eval_per_coil_unit(_Integrand.B, _DiffMode.HESSIAN)

    def dA_by_dcoilcurrents(self, compute_derivatives: int = 0) -> list[jax.Array]:
        """Return unit-current vector potential :math:`\\partial_{I_c} \\mathbf{A}` per coil, shapes ``(P, 3)`` [T*m/A]."""
        return self._eval_per_coil_unit(_Integrand.A, _DiffMode.VALUE)

    def d2A_by_dXdcoilcurrents(self, compute_derivatives: int = 1) -> list[jax.Array]:
        """Return unit-current Jacobian :math:`\\partial_{I_c} \\nabla \\mathbf{A}` per coil, shapes ``(P, 3, 3)`` [T/A]."""
        return self._eval_per_coil_unit(_Integrand.A, _DiffMode.JACOBIAN)

    def d3A_by_dXdXdcoilcurrents(self, compute_derivatives: int = 2) -> list[jax.Array]:
        """Return unit-current Hessian :math:`\\partial_{I_c} \\nabla\\nabla \\mathbf{A}` per coil, shapes ``(P, 3, 3, 3)`` [T/(m*A)]."""
        return self._eval_per_coil_unit(_Integrand.A, _DiffMode.HESSIAN)

    def _group_cotangents_to_derivatives(self, groups, device_slots) -> tuple[Derivative, ...]:
        """Copy grouped device cotangents to host once and pull back through public coils."""
        if not self._coils:
            return tuple(Derivative({}) for _ in device_slots)
        host_slots = jax.device_get(device_slots)
        derivatives = []
        for slot in host_slots:
            per_coil = [None] * len(self._coils)
            for (_, _, _, indices), (dg, dgd, dc) in zip(groups, slot):
                dg_np = np.asarray(dg, dtype=np.float64)
                dgd_np = np.asarray(dgd, dtype=np.float64)
                dc_np = np.asarray(dc, dtype=np.float64)
                for pos, coil_idx in enumerate(indices):
                    per_coil[coil_idx] = (dg_np[pos], dgd_np[pos], dc_np[pos])
            acc = Derivative({})
            for coil, (dg_i, dgd_i, dc_i) in zip(self._coils, per_coil):
                acc += coil.vjp(dg_i, dgd_i, np.asarray([float(dc_i)], dtype=np.float64))
            derivatives.append(acc)
        return tuple(derivatives)

    def _vjp_single(self, integrand_key, diff_mode, cotangent, expected_tail: tuple[int, ...]) -> Derivative:
        points = self._require_points()
        groups = self._ensure_coil_groups()
        cot = to_device_f64(cotangent, device=self._device)
        expected_shape = (points.shape[0],) + expected_tail
        if cot.shape != expected_shape:
            raise ValueError(f"Expected cotangent shape {expected_shape}, got {cot.shape}.")
        vjp_kernel = _get_vjp_kernel(integrand_key, diff_mode)
        with _device_context(self._device or points):
            slot = [vjp_kernel(points, cot, g, gd, curr) for g, gd, curr, _ in groups]
        return self._group_cotangents_to_derivatives(groups, (slot,))[0]

    def _vjp_pair(self, integrand_key, v, vgrad) -> tuple[Derivative, Derivative]:
        points = self._require_points()
        groups = self._ensure_coil_groups()
        v_arr = to_device_f64(v, device=self._device)
        vg_arr = to_device_f64(vgrad, device=self._device)
        if v_arr.shape != (points.shape[0], 3):
            raise ValueError(f"Expected value cotangent shape {(points.shape[0], 3)}, got {v_arr.shape}.")
        if vg_arr.shape != (points.shape[0], 3, 3):
            raise ValueError(f"Expected Jacobian cotangent shape {(points.shape[0], 3, 3)}, got {vg_arr.shape}.")
        pair_vjp = _get_pair_vjp_kernel(integrand_key)
        with _device_context(self._device or points):
            paired = [pair_vjp(points, v_arr, vg_arr, g, gd, curr) for g, gd, curr, _ in groups]
        val_slot = [slot0 for slot0, _slot1 in paired]
        jac_slot = [slot1 for _slot0, slot1 in paired]
        deriv_val, deriv_jac = self._group_cotangents_to_derivatives(groups, (val_slot, jac_slot))
        return deriv_val, deriv_jac

    def B_vjp(self, v) -> Derivative:
        """Vector-Jacobian product of :math:`\\mathbf{B}` w.r.t. coil DOFs for cotangent ``v`` of shape ``(P, 3)``."""
        return self._vjp_single(_Integrand.B, _DiffMode.VALUE, v, (3,))

    def B_and_dB_vjp(self, v, vgrad) -> tuple[Derivative, Derivative]:
        """Separate VJPs ``(B_vjp, dB_vjp)`` for cotangents ``v`` ``(P, 3)`` and ``vgrad`` ``(P, 3, 3)``."""
        return self._vjp_pair(_Integrand.B, v, vgrad)

    def A_vjp(self, v) -> Derivative:
        """Vector-Jacobian product of :math:`\\mathbf{A}` w.r.t. coil DOFs for cotangent ``v`` of shape ``(P, 3)``."""
        return self._vjp_single(_Integrand.A, _DiffMode.VALUE, v, (3,))

    def A_and_dA_vjp(self, v, vgrad) -> tuple[Derivative, Derivative]:
        """Separate VJPs ``(A_vjp, dA_vjp)`` for cotangents ``v`` ``(P, 3)`` and ``vgrad`` ``(P, 3, 3)``."""
        return self._vjp_pair(_Integrand.A, v, vgrad)

    def _add_child(self, child: Optimizable) -> None:
        # Reject native field sums/scalings without importing simsopt.field (which pulls simsopt.geo).
        mf_mod = sys.modules.get("simsopt.field.magneticfield")
        if mf_mod is not None and isinstance(child, mf_mod.MagneticField):
            self._unsupported_field_arithmetic(child)
        super()._add_child(child)

    def _unsupported_field_arithmetic(self, other=None) -> NoReturn:
        raise TypeError(
            "JaxBiotSavart does not support native field arithmetic (+, *, MagneticFieldSum); "
            "combine fields in Python objectives or use simsopt.field.BiotSavart."
        )

    __add__ = _unsupported_field_arithmetic
    __radd__ = _unsupported_field_arithmetic
    __mul__ = _unsupported_field_arithmetic
    __rmul__ = _unsupported_field_arithmetic

    def as_dict(self, serial_objs_dict=None) -> dict:
        """Serialize coil graph, device platform, and current evaluation points for SIMSOPT GSON."""
        serialized = super().as_dict(serial_objs_dict=serial_objs_dict)
        serialized["device"] = None if self._device is None else self._device.platform
        serialized["points"] = None if self._points_jax is None else self.get_points_cart()
        serialized["points_cyl"] = None if self._points_cyl_jax is None else self.get_points_cyl()
        return serialized

    @classmethod
    def from_dict(cls, d, serial_objs_dict, recon_objs):
        """Reconstruct ``JaxBiotSavart`` and its evaluation points from SIMSOPT GSON."""
        decoder = GSONDecoder()
        coils = decoder.process_decoded(d["coils"], serial_objs_dict, recon_objs)
        field = cls(coils, device=d.get("device"))
        points_cyl = (
            None
            if "points_cyl" not in d
            else decoder.process_decoded(d["points_cyl"], serial_objs_dict, recon_objs)
        )
        if points_cyl is not None:
            field.set_points_cyl(points_cyl)
        else:
            points = decoder.process_decoded(d["points"], serial_objs_dict, recon_objs)
            if points is None:
                field.clear_points()
            else:
                field.set_points(points)
        return field

    def _with_coils(self, coils) -> JaxBiotSavart:
        field = type(self)(coils, device=self._device)
        field._points_jax = self._points_jax
        field._points_cyl_jax = self._points_cyl_jax
        field._derived_points_cyl_jax = self._derived_points_cyl_jax
        return field

    def __copy__(self) -> JaxBiotSavart:
        """Return a shallow copy sharing coils and current evaluation points."""
        return self._with_coils(self._coils)

    def __deepcopy__(self, memo) -> JaxBiotSavart:
        """Deep-copy coils into a new ``JaxBiotSavart`` instance."""
        return self._with_coils(copy.deepcopy(self._coils, memo))
