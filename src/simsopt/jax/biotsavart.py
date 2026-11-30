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

from simsopt._core.derivative import Derivative
from simsopt._core.json import GSONDecoder
from simsopt._core.optimizable import Optimizable

from ._device import _device_context, ensure_x64, jit, resolve_device, to_device_f64

_MU0_OVER_4PI = 1e-7

# Default tiling sizes for coil chunks, quadrature blocks, and point chunks.
COIL_CHUNK_SIZE = 64
QUADRATURE_BLOCK_SIZE = 64
POINT_CHUNK_SIZE = 1024
_HESSIAN_POINT_CHUNK_DIVISOR = 8


def hessian_point_chunk_size(point_chunk_size: int) -> int:
    """Return the spatial-Hessian point tile size for a value tile size.

    Second-order forward-mode ``jacfwd(jacfwd(...))`` keeps both tangent levels
    live (27 doubles per point-quadrature pair), so Hessian kernels tile points
    at one eighth of ``point_chunk_size`` (or zero when tiling is disabled).

    Args:
        point_chunk_size (int): Value/Jacobian point tile size (non-positive
            disables chunking).

    Returns:
        int: Derived point tile size for spatial-Hessian kernels (``0`` if disabled).
    """
    if point_chunk_size <= 0:
        return 0
    return max(1, point_chunk_size // _HESSIAN_POINT_CHUNK_DIVISOR)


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


def _point_chunk_reduce(points: jax.Array, chunk_kernel, chunk_size: int):
    """Evaluate ``chunk_kernel`` over points, optionally tiled by ``chunk_size``."""
    point_count = points.shape[0]
    if point_count == 0 or chunk_size <= 0 or point_count <= chunk_size:
        return chunk_kernel(points)

    def update_slice(acc_tree, chunk_tree, start_idx):
        return jax.tree.map(
            lambda acc, upd: lax.dynamic_update_slice(
                acc,
                upd,
                (jnp.asarray(start_idx, dtype=jnp.int64),) + (jnp.asarray(0, dtype=jnp.int64),) * (acc.ndim - 1),
            ),
            acc_tree,
            chunk_tree,
        )

    full_chunks, tail_size = divmod(point_count, chunk_size)
    remat_chunk = jax.checkpoint(chunk_kernel)
    first = remat_chunk(_slice_block(points, 0, 0, chunk_size))
    result = update_slice(
        jax.tree.map(lambda leaf: jnp.zeros((point_count,) + leaf.shape[1:], dtype=leaf.dtype), first),
        first,
        0,
    )

    def body(chunk_idx, acc):
        start = chunk_idx * chunk_size
        return update_slice(acc, remat_chunk(_slice_block(points, 0, start, chunk_size)), start)

    result = lax.fori_loop(1, full_chunks, body, result)
    if tail_size:
        tail_start = full_chunks * chunk_size
        result = update_slice(result, remat_chunk(points[tail_start:]), tail_start)
    return result


# Component-major integrands keep three (C, Qb) arrays with no trailing length-3
# axis so XLA does not assign a minor length-3 layout inside the Q reduction (`openxla/xla#52437`).
def _biot_savart_B_integrand(x, gammas, gammadashs):
    dx = gammas[..., 0] - x[0]
    dy = gammas[..., 1] - x[1]
    dz = gammas[..., 2] - x[2]
    r2 = dx * dx + dy * dy + dz * dz
    r_inv3 = lax.rsqrt(r2) * jnp.reciprocal(r2)
    tx, ty, tz = gammadashs[..., 0], gammadashs[..., 1], gammadashs[..., 2]
    return (
        (dy * tz - dz * ty) * r_inv3,
        (dz * tx - dx * tz) * r_inv3,
        (dx * ty - dy * tx) * r_inv3,
    )


def _biot_savart_B_and_dB_integrand(x, gammas, gammadashs):
    rx = x[0] - gammas[..., 0]
    ry = x[1] - gammas[..., 1]
    rz = x[2] - gammas[..., 2]
    r2 = rx * rx + ry * ry + rz * rz
    r_inv2 = jnp.reciprocal(r2)
    r_inv3 = lax.rsqrt(r2) * r_inv2
    tx, ty, tz = gammadashs[..., 0], gammadashs[..., 1], gammadashs[..., 2]

    bx = (ty * rz - tz * ry) * r_inv3
    by = (tz * rx - tx * rz) * r_inv3
    bz = (tx * ry - ty * rx) * r_inv3

    tx3, ty3, tz3 = tx * r_inv3, ty * r_inv3, tz * r_inv3
    three = jnp.asarray(3.0, dtype=jnp.float64)
    sx, sy, sz = three * rx * r_inv2, three * ry * r_inv2, three * rz * r_inv2
    # dB[j, l] = partial_j B_l = (gammadash x e_j)_l / r^3 - 3 r_j B_l / r^2.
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


def _biot_savart_A_integrand(x, gammas, gammadashs):
    dx = gammas[..., 0] - x[0]
    dy = gammas[..., 1] - x[1]
    dz = gammas[..., 2] - x[2]
    r_inv = lax.rsqrt(dx * dx + dy * dy + dz * dz)
    return (
        gammadashs[..., 0] * r_inv,
        gammadashs[..., 1] * r_inv,
        gammadashs[..., 2] * r_inv,
    )


_INTEGRANDS = {
    _Integrand.B: _biot_savart_B_integrand,
    _Integrand.A: _biot_savart_A_integrand,
}


@lru_cache(maxsize=64)
def _make_kernel(integrand_key, diff_mode, coil_cs: int, quad_bs: int, point_cs: int):
    """Build and JIT-compile a Biot-Savart kernel for the requested tiling."""
    integrand = _INTEGRANDS[integrand_key]

    def one_point(x, gammas, gammadashs, currents):
        if currents.shape[0] == 0:
            return jnp.zeros((3,), dtype=jnp.float64)

        def reduce_chunk(cg, cgd, cc):
            weighted = _quadrature_block_sum(
                x, cg, cgd, cc, block_size=quad_bs, integrand=integrand
            )
            return jnp.asarray(_MU0_OVER_4PI / cg.shape[1], dtype=jnp.float64) * jnp.stack(weighted)

        return _block_sum(
            (gammas, gammadashs, currents),
            axis=0,
            block_size=coil_cs,
            zero=jnp.zeros((3,), dtype=jnp.float64),
            reduce_block=reduce_chunk,
        )

    if diff_mode is _DiffMode.VALUE:
        per_point = one_point
    elif diff_mode is _DiffMode.JACOBIAN:

        def per_point(x, gammas, gammadashs, currents):
            # Transpose last two axes so derivative direction precedes field component.
            return jnp.swapaxes(jax.jacfwd(one_point, argnums=0)(x, gammas, gammadashs, currents), -1, -2)

    elif diff_mode is _DiffMode.HESSIAN:

        def per_point(x, gammas, gammadashs, currents):
            # Transpose (1, 2, 0): raw jacfwd^2 yields [component, d1, d2],
            # whereas simsopt convention is [d1, d2, component].
            return jnp.transpose(
                jax.jacfwd(jax.jacfwd(one_point, argnums=0), argnums=0)(
                    x, gammas, gammadashs, currents
                ),
                (1, 2, 0),
            )

    elif diff_mode is _DiffMode.VALUE_AND_JACOBIAN:

        def per_point(x, gammas, gammadashs, currents):
            zero = (jnp.zeros((3,), dtype=jnp.float64), jnp.zeros((3, 3), dtype=jnp.float64))
            if currents.shape[0] == 0:
                return zero

            def reduce_chunk(cg, cgd, cc):
                weighted = _quadrature_block_sum(
                    x,
                    cg,
                    cgd,
                    cc,
                    block_size=quad_bs,
                    integrand=_biot_savart_B_and_dB_integrand,
                    num_components=12,
                )
                scale = jnp.asarray(_MU0_OVER_4PI / cg.shape[1], dtype=jnp.float64)
                return scale * jnp.stack(weighted[:3]), scale * jnp.reshape(jnp.stack(weighted[3:]), (3, 3))

            return _block_sum(
                (gammas, gammadashs, currents),
                axis=0,
                block_size=coil_cs,
                zero=zero,
                reduce_block=reduce_chunk,
            )

    else:
        raise ValueError(f"Unsupported diff mode: {diff_mode!r}")

    kernel_point_cs = hessian_point_chunk_size(point_cs) if diff_mode is _DiffMode.HESSIAN else point_cs

    def kernel(points, gammas, gammadashs, currents):
        return _point_chunk_reduce(
            points,
            lambda chunk: jax.vmap(lambda x: per_point(x, gammas, gammadashs, currents))(chunk),
            kernel_point_cs,
        )

    kernel.__name__ = f"biotsavart_{integrand_key.value}_{diff_mode.value}"
    return jit(kernel)


def _get_kernel(integrand_key, diff_mode):
    return _make_kernel(integrand_key, diff_mode, COIL_CHUNK_SIZE, QUADRATURE_BLOCK_SIZE, POINT_CHUNK_SIZE)


@lru_cache(maxsize=64)
def _make_vjp_kernel(integrand_key, diff_mode, coil_cs: int, quad_bs: int, point_cs: int):
    """Build and JIT-compile the reverse-mode coil pullback for one forward kernel."""
    forward_kernel = _make_kernel(integrand_key, diff_mode, coil_cs, quad_bs, point_cs)

    def kernel(points, cotangent, gammas, gammadashs, currents):
        _, pullback = jax.vjp(
            lambda cg, cgd, cc: forward_kernel(points, cg, cgd, cc),
            gammas,
            gammadashs,
            currents,
        )
        return pullback(cotangent)

    kernel.__name__ = f"biotsavart_{integrand_key.value}_{diff_mode.value}_vjp"
    return jit(kernel)


def _get_vjp_kernel(integrand_key, diff_mode):
    return _make_vjp_kernel(integrand_key, diff_mode, COIL_CHUNK_SIZE, QUADRATURE_BLOCK_SIZE, POINT_CHUNK_SIZE)


def biot_savart_B(points, gammas, gammadashs, currents) -> jax.Array:
    r"""Evaluate the Biot-Savart magnetic field for one rectangular coil group.

    Computes the discretized Biot-Savart law (Jackson, *Classical
    Electrodynamics*, §5.2) over ``Q`` uniform samples of the normalized curve parameter :math:`\phi \in [0, 1)` with
    :math:`\mu_0 / (4\pi) = 10^{-7}\ \mathrm{T\cdot m / A}`:

    .. math::

        \mathbf{B}(\mathbf{x}) = \frac{\mu_0}{4\pi} \sum_{c=1}^{C} I_c \frac{1}{Q}
        \sum_{q=1}^{Q} \frac{\boldsymbol{\gamma}'_{c,q} \times (\mathbf{x} - \boldsymbol{\gamma}_{c,q})}
        {|\mathbf{x} - \boldsymbol{\gamma}_{c,q}|^3}.

    Evaluation directly on a filament point is singular.

    Args:
        points (array-like): Cartesian evaluation points, shape ``(P, 3)``, in
            meters.
        gammas (array-like): Coil centerline positions, shape ``(C, Q, 3)``, in
            meters.
        gammadashs (array-like): Coil derivatives with respect to the normalized
            curve parameter, shape ``(C, Q, 3)``, in meters.
        currents (array-like): Coil currents, shape ``(C,)``, in amperes.

    Returns:
        jax.Array: Magnetic field :math:`\mathbf{B}`, shape ``(P, 3)``, in tesla.
    """
    pts = to_device_f64(points)
    g = to_device_f64(gammas)
    gd = to_device_f64(gammadashs)
    curr = to_device_f64(currents)
    with _device_context(pts):
        return _get_kernel(_Integrand.B, _DiffMode.VALUE)(pts, g, gd, curr)


def biot_savart_dB_by_dX(points, gammas, gammadashs, currents) -> jax.Array:
    r"""Evaluate the spatial Jacobian :math:`\nabla \mathbf{B}` for one coil group.

    Returns :math:`(\nabla \mathbf{B})_{p,j,l} = \partial B_l(\mathbf{x}_p) / \partial x_j`
    via forward-mode AD over the tiled Biot-Savart kernel.

    Args:
        points (array-like): Cartesian evaluation points, shape ``(P, 3)``, in
            meters.
        gammas (array-like): Coil centerline positions, shape ``(C, Q, 3)``, in
            meters.
        gammadashs (array-like): Coil parameter derivatives, shape ``(C, Q, 3)``,
            in meters.
        currents (array-like): Coil currents, shape ``(C,)``, in amperes.

    Returns:
        jax.Array: Spatial Jacobian :math:`\nabla \mathbf{B}`, shape ``(P, 3, 3)``,
            in tesla per meter, with derivative axis before field component.
    """
    pts, g, gd, curr = (to_device_f64(a) for a in (points, gammas, gammadashs, currents))
    with _device_context(pts):
        return _get_kernel(_Integrand.B, _DiffMode.JACOBIAN)(pts, g, gd, curr)


def biot_savart_d2B_by_dXdX(points, gammas, gammadashs, currents) -> jax.Array:
    r"""Evaluate the spatial Hessian :math:`\nabla \nabla \mathbf{B}` for one coil group.

    Uses ``jacfwd(jacfwd(...))`` over point tiles of size
    :func:`hessian_point_chunk_size`. Returns ``result[p, i, j, l] =
    \partial_i \partial_j B_l(\mathbf{x}_p)``.

    Args:
        points (array-like): Cartesian evaluation points, shape ``(P, 3)``, in
            meters.
        gammas (array-like): Coil centerline positions, shape ``(C, Q, 3)``, in
            meters.
        gammadashs (array-like): Coil parameter derivatives, shape ``(C, Q, 3)``,
            in meters.
        currents (array-like): Coil currents, shape ``(C,)``, in amperes.

    Returns:
        jax.Array: Spatial Hessian, shape ``(P, 3, 3, 3)``, in
            :math:`\mathrm{T / m^2}`.
    """
    pts, g, gd, curr = (to_device_f64(a) for a in (points, gammas, gammadashs, currents))
    with _device_context(pts):
        return _get_kernel(_Integrand.B, _DiffMode.HESSIAN)(pts, g, gd, curr)


def biot_savart_A(points, gammas, gammadashs, currents) -> jax.Array:
    r"""Evaluate the Biot-Savart magnetic vector potential :math:`\mathbf{A}`.

    Computes the Coulomb-gauge filament integral over ``Q`` uniform samples of
    :math:`\phi \in [0, 1)` with :math:`\mu_0 / (4\pi) = 10^{-7}\ \mathrm{T\cdot m / A}`:

    .. math::

        \mathbf{A}(\mathbf{x}) = \frac{\mu_0}{4\pi} \sum_{c=1}^{C} I_c \frac{1}{Q}
        \sum_{q=1}^{Q} \frac{\boldsymbol{\gamma}'_{c,q}}{|\mathbf{x} - \boldsymbol{\gamma}_{c,q}|}.

    Args:
        points (array-like): Cartesian evaluation points, shape ``(P, 3)``, in
            meters.
        gammas (array-like): Coil centerline positions, shape ``(C, Q, 3)``, in
            meters.
        gammadashs (array-like): Coil parameter derivatives, shape ``(C, Q, 3)``,
            in meters.
        currents (array-like): Coil currents, shape ``(C,)``, in amperes.

    Returns:
        jax.Array: Magnetic vector potential :math:`\mathbf{A}`, shape
            ``(P, 3)``, in tesla meters.
    """
    pts, g, gd, curr = (to_device_f64(a) for a in (points, gammas, gammadashs, currents))
    with _device_context(pts):
        return _get_kernel(_Integrand.A, _DiffMode.VALUE)(pts, g, gd, curr)


def biot_savart_dA_by_dX(points, gammas, gammadashs, currents) -> jax.Array:
    r"""Evaluate the spatial Jacobian :math:`\nabla \mathbf{A}` for one coil group.

    Args:
        points (array-like): Cartesian evaluation points, shape ``(P, 3)``, in
            meters.
        gammas (array-like): Coil centerline positions, shape ``(C, Q, 3)``, in
            meters.
        gammadashs (array-like): Coil parameter derivatives, shape ``(C, Q, 3)``,
            in meters.
        currents (array-like): Coil currents, shape ``(C,)``, in amperes.

    Returns:
        jax.Array: Spatial Jacobian :math:`\partial_j A_l`, shape ``(P, 3, 3)``,
            in tesla, with derivative axis before potential component.
    """
    pts, g, gd, curr = (to_device_f64(a) for a in (points, gammas, gammadashs, currents))
    with _device_context(pts):
        return _get_kernel(_Integrand.A, _DiffMode.JACOBIAN)(pts, g, gd, curr)


def biot_savart_d2A_by_dXdX(points, gammas, gammadashs, currents) -> jax.Array:
    r"""Evaluate the spatial Hessian :math:`\nabla \nabla \mathbf{A}` for one coil group.

    Uses ``jacfwd(jacfwd(...))`` over point tiles of size
    :func:`hessian_point_chunk_size`.

    Args:
        points (array-like): Cartesian evaluation points, shape ``(P, 3)``, in
            meters.
        gammas (array-like): Coil centerline positions, shape ``(C, Q, 3)``, in
            meters.
        gammadashs (array-like): Coil parameter derivatives, shape ``(C, Q, 3)``,
            in meters.
        currents (array-like): Coil currents, shape ``(C,)``, in amperes.

    Returns:
        jax.Array: Spatial Hessian :math:`\partial_i \partial_j A_l`, shape
            ``(P, 3, 3, 3)``, in tesla per meter.
    """
    pts, g, gd, curr = (to_device_f64(a) for a in (points, gammas, gammadashs, currents))
    with _device_context(pts):
        return _get_kernel(_Integrand.A, _DiffMode.HESSIAN)(pts, g, gd, curr)


def biot_savart_B_and_dB(points, gammas, gammadashs, currents) -> tuple[jax.Array, jax.Array]:
    r"""Evaluate :math:`\mathbf{B}` and :math:`\nabla \mathbf{B}` in one fused pass.

    Uses the analytical spatial derivative of the Biot-Savart integrand over
    shared point, coil, and quadrature tiles.

    Args:
        points (array-like): Cartesian evaluation points, shape ``(P, 3)``, in
            meters.
        gammas (array-like): Coil centerline positions, shape ``(C, Q, 3)``, in
            meters.
        gammadashs (array-like): Coil parameter derivatives, shape ``(C, Q, 3)``,
            in meters.
        currents (array-like): Coil currents, shape ``(C,)``, in amperes.

    Returns:
        tuple[jax.Array, jax.Array]: ``(B, dB_by_dX)`` with shapes ``(P, 3)`` [T]
            and ``(P, 3, 3)`` [T/m], derivative axis before field component.
    """
    pts, g, gd, curr = (to_device_f64(a) for a in (points, gammas, gammadashs, currents))
    with _device_context(pts):
        return _get_kernel(_Integrand.B, _DiffMode.VALUE_AND_JACOBIAN)(pts, g, gd, curr)


def biot_savart_B_vjp(points, v, gammas, gammadashs, currents) -> tuple[jax.Array, jax.Array, jax.Array]:
    r"""Compute the vector-Jacobian product of ``biot_savart_B`` w.r.t. coil data.

    Pulls back the scalar objective :math:`\sum_p \mathbf{v}_p \cdot \mathbf{B}_p`
    to coil geometry, tangents, and currents with ``points`` held fixed.

    Args:
        points (array-like): Cartesian evaluation points, shape ``(P, 3)``, in
            meters.
        v (array-like): Magnetic-field cotangent, shape ``(P, 3)``.
        gammas (array-like): Coil centerline positions, shape ``(C, Q, 3)``, in
            meters.
        gammadashs (array-like): Coil parameter derivatives, shape ``(C, Q, 3)``,
            in meters.
        currents (array-like): Coil currents, shape ``(C,)``, in amperes.

    Returns:
        tuple[jax.Array, jax.Array, jax.Array]: Cotangents ``(d_gammas,
            d_gammadashs, d_currents)`` with shapes ``(C, Q, 3)``, ``(C, Q, 3)``,
            and ``(C,)``.
    """
    pts, v_arr, g, gd, curr = (to_device_f64(a) for a in (points, v, gammas, gammadashs, currents))
    with _device_context(pts):
        return _get_vjp_kernel(_Integrand.B, _DiffMode.VALUE)(pts, v_arr, g, gd, curr)


def biot_savart_B_and_dB_vjp(
    points, v, vgrad, gammas, gammadashs, currents
) -> tuple[tuple[jax.Array, jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array]]:
    r"""Compute separate VJPs of :math:`\mathbf{B}` and :math:`\nabla \mathbf{B}` w.r.t. coil data.

    Executes two separate reverse passes so the ``B`` and ``dB/dX`` pullbacks
    are never summed and both retain current-first contraction.

    Args:
        points (array-like): Cartesian evaluation points, shape ``(P, 3)``, in
            meters.
        v (array-like): Cotangent for :math:`\mathbf{B}`, shape ``(P, 3)``.
        vgrad (array-like): Cotangent for :math:`\nabla \mathbf{B}`, shape
            ``(P, 3, 3)``, derivative axis before field component.
        gammas (array-like): Coil centerline positions, shape ``(C, Q, 3)``, in
            meters.
        gammadashs (array-like): Coil parameter derivatives, shape ``(C, Q, 3)``,
            in meters.
        currents (array-like): Coil currents, shape ``(C,)``, in amperes.

    Returns:
        tuple[tuple[jax.Array, jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array]]:
            Separate ``((dB_gammas, dB_gammadashs, dB_currents),
            (ddB_gammas, ddB_gammadashs, ddB_currents))`` cotangents.
    """
    pts, v_arr, vg_arr, g, gd, curr = (
        to_device_f64(a) for a in (points, v, vgrad, gammas, gammadashs, currents)
    )
    with _device_context(pts):
        return (
            _get_vjp_kernel(_Integrand.B, _DiffMode.VALUE)(pts, v_arr, g, gd, curr),
            _get_vjp_kernel(_Integrand.B, _DiffMode.JACOBIAN)(pts, vg_arr, g, gd, curr),
        )


def group_coil_data(gammas_list, gammadashs_list, currents_list):
    """Group coils by quadrature node count while preserving public coil indices.

    Args:
        gammas_list (Sequence[array-like]): Per-coil positions, each shape
            ``(Q_i, 3)``, in meters.
        gammadashs_list (Sequence[array-like]): Per-coil parameter derivatives,
            each shape ``(Q_i, 3)``, in meters.
        currents_list (Sequence[scalar]): Per-coil currents, each scalar shape
            ``()``, in amperes.

    Returns:
        list[tuple[jax.Array, jax.Array, jax.Array, list[int]]]: Grouped tuples
            ``(gammas, gammadashs, currents, indices)`` ordered by each group's
            first public coil index, with shapes ``(C_g, Q_g, 3)``,
            ``(C_g, Q_g, 3)``, ``(C_g,)``, and original coil index lists.
    """
    ensure_x64()
    if not (len(gammas_list) == len(gammadashs_list) == len(currents_list)):
        raise ValueError("gammas_list, gammadashs_list, and currents_list must have equal length.")
    gammas = [to_device_f64(g) for g in gammas_list]
    gammadashs = [to_device_f64(gd) for gd in gammadashs_list]
    currents = [to_device_f64(c) for c in currents_list]

    indices_by_nquad: dict[int, list[int]] = {}
    for idx, gamma in enumerate(gammas):
        indices_by_nquad.setdefault(gamma.shape[0], []).append(idx)

    return [
        (
            jnp.stack([gammas[i] for i in indices]),
            jnp.stack([gammadashs[i] for i in indices]),
            jnp.stack([currents[i] for i in indices]),
            indices,
        )
        for indices in sorted(indices_by_nquad.values(), key=lambda grp: grp[0])
    ]


@jit
def _canonical_points_cyl(points_cyl: jax.Array) -> jax.Array:
    two_pi = jnp.asarray(2.0 * np.pi, dtype=jnp.float64)
    return points_cyl.at[:, 1].set(jnp.fmod(points_cyl[:, 1], two_pi))


@jit
def _cyl_to_cart(points_cyl: jax.Array) -> jax.Array:
    r, phi, z = points_cyl[:, 0], points_cyl[:, 1], points_cyl[:, 2]
    return jnp.stack((r * jnp.cos(phi), r * jnp.sin(phi), z), axis=1)


@jit
def _cart_to_cyl(points_cart: jax.Array) -> jax.Array:
    x, y, z = points_cart[:, 0], points_cart[:, 1], points_cart[:, 2]
    two_pi = jnp.asarray(2.0 * np.pi, dtype=jnp.float64)
    phi = jnp.arctan2(y, x)
    phi = jnp.where(phi < 0.0, phi + two_pi, phi)
    return jnp.stack((jnp.sqrt(x * x + y * y), phi, z), axis=1)


@jit
def _cart_vectors_to_cyl(vectors: jax.Array, points_cyl: jax.Array) -> jax.Array:
    phi = points_cyl[:, 1]
    cos_phi, sin_phi = jnp.cos(phi), jnp.sin(phi)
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
    abs_b = jnp.linalg.norm(B, axis=1, keepdims=True)
    # Zero field yields 0/0 = NaN, matching C++ MagneticField._GradAbsB_impl.
    return jnp.einsum("pjl,pl->pj", dB, B, precision=lax.Precision.HIGHEST) / abs_b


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
    ``float64`` on CPU or GPU, and caches outputs against point and coil state
    through :class:`~simsopt._core.optimizable.Optimizable`. Does not subclass
    ``simsoptpp.MagneticField``; field-line tracing, interpolation, and field
    arithmetic remain on :class:`~simsopt.field.BiotSavart`.

    Args:
        coils (Sequence[Coil]): Closed filamentary coils with geometry in meters
            and currents in amperes.
        device (str, jax.Device, or None): Target JAX placement (``None``,
            ``'cpu'``, ``'gpu'``, ``'cuda'``, or a ``jax.Device``).
    """

    def __init__(self, coils, device=None):
        ensure_x64()
        self._device = resolve_device(device)
        self._coils = list(coils)
        self._points_jax = None
        self._points_cyl_jax = None
        self._coil_groups = None
        self._current_values = tuple(float(c.current.get_value()) for c in self._coils)
        self._field_outputs: dict = {}
        self.set_points(np.zeros((1, 3), dtype=np.float64))
        Optimizable.__init__(self, x0=np.asarray([]), depends_on=self._coils)

    @property
    def coils(self):
        """list[Coil]: Public copy of the coil list in original order."""
        return list(self._coils)

    def recompute_bell(self, parent=None) -> None:
        """Invalidate cached coil geometry and field evaluations on coil changes.

        Args:
            parent (Optimizable | None): Optional upstream dependency triggering invalidation.
        """
        self._coil_groups = None
        self._field_outputs.clear()

    def _ensure_coil_groups(self):
        curr_vals = tuple(float(c.current.get_value()) for c in self._coils)
        if curr_vals != self._current_values:
            self._coil_groups = None
            self._field_outputs.clear()
            self._current_values = curr_vals
        if self._coil_groups is None:
            gammas = [np.asarray(c.curve.gamma(), dtype=np.float64) for c in self._coils]
            gammadashs = [np.asarray(c.curve.gammadash(), dtype=np.float64) for c in self._coils]
            currents = [float(c.current.get_value()) for c in self._coils]
            indices_by_nquad: dict[int, list[int]] = {}
            for idx, gamma in enumerate(gammas):
                indices_by_nquad.setdefault(gamma.shape[0], []).append(idx)
            self._coil_groups = [
                (
                    to_device_f64(np.stack([gammas[i] for i in indices]), device=self._device, copy_array=False),
                    to_device_f64(np.stack([gammadashs[i] for i in indices]), device=self._device, copy_array=False),
                    to_device_f64(np.asarray([currents[i] for i in indices], dtype=np.float64), device=self._device, copy_array=False),
                    indices,
                )
                for indices in sorted(indices_by_nquad.values(), key=lambda grp: grp[0])
            ]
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
        """Set Cartesian evaluation points and clear cached field outputs.

        Args:
            points (array-like): Cartesian points, shape ``(P, 3)``, in meters.

        Returns:
            JaxBiotSavart: ``self`` for method chaining.
        """
        pts = to_device_f64(points, device=self._device, copy_array=True)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"Expected points of shape (P, 3), got {pts.shape}.")
        self._points_jax = pts
        self._points_cyl_jax = None
        self._field_outputs.clear()
        return self

    def set_points_cart(self, points) -> JaxBiotSavart:
        """Alias for :meth:`set_points` matching ``BiotSavart.set_points_cart``.

        Args:
            points (array-like): Cartesian points, shape ``(P, 3)``, in meters.

        Returns:
            JaxBiotSavart: ``self`` for method chaining.
        """
        return self.set_points(points)

    def set_points_cyl(self, points_cyl) -> JaxBiotSavart:
        """Set evaluation points in cylindrical ``(R, phi, Z)`` coordinates.

        Args:
            points_cyl (array-like): Cylindrical coordinates ``(R, phi, Z)``,
                shape ``(P, 3)``, in meters and radians. Stored azimuthal angles
                use ``fmod(phi, 2*pi)`` so on-axis evaluation preserves ``phi``.

        Returns:
            JaxBiotSavart: ``self`` for method chaining.
        """
        pts_cyl = to_device_f64(points_cyl, device=self._device, copy_array=True)
        if pts_cyl.ndim != 2 or pts_cyl.shape[1] != 3:
            raise ValueError(f"Expected cylindrical points of shape (P, 3), got {pts_cyl.shape}.")
        with _device_context(self._device or pts_cyl):
            canonical_cyl = _canonical_points_cyl(pts_cyl)
            cart = _cyl_to_cart(canonical_cyl)
        self._points_cyl_jax = canonical_cyl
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
        pts = self._require_points()
        with _device_context(self._device or pts):
            return _cart_to_cyl(pts)

    def get_points_cyl(self) -> np.ndarray:
        """Return a writable host copy of cylindrical ``(R, phi, Z)`` points, shape ``(P, 3)``."""
        return np.array(jax.device_get(self._basis_points_cyl()), dtype=np.float64, copy=True)

    def clear_points(self) -> None:
        """Clear stored evaluation points and cached field outputs."""
        self._points_jax = None
        self._points_cyl_jax = None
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
        return self._eval_grouped(_Integrand.B, _DiffMode.VALUE_AND_JACOBIAN, ((3,), (3, 3)))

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
        B_val = self.B()
        pts_cyl = self._basis_points_cyl()
        with _device_context(self._device or B_val):
            return _cart_vectors_to_cyl(B_val, pts_cyl)

    def A_cyl(self) -> jax.Array:
        """Evaluate cylindrical components ``(A_R, A_phi, A_Z)``, shape ``(P, 3)`` [T*m]."""
        A_val = self.A()
        pts_cyl = self._basis_points_cyl()
        with _device_context(self._device or A_val):
            return _cart_vectors_to_cyl(A_val, pts_cyl)

    def GradAbsB_cyl(self) -> jax.Array:
        """Evaluate cylindrical components of :math:`\\nabla |\\mathbf{B}|`, shape ``(P, 3)`` [T/m]."""
        grad_abs_b = self.GradAbsB()
        pts_cyl = self._basis_points_cyl()
        with _device_context(self._device or grad_abs_b):
            return _cart_vectors_to_cyl(grad_abs_b, pts_cyl)

    def _eval_per_coil_unit(self, integrand_key, diff_mode) -> list[jax.Array]:
        points = self._require_points()
        groups = self._ensure_coil_groups()
        cache_key = ("per_coil", integrand_key, diff_mode)
        cached = self._field_outputs.get(cache_key)
        if cached is None:
            per_coil: list[jax.Array | None] = [None] * len(self._coils)
            with _device_context(self._device or points):
                for gammas, gammadashs, _currents, indices in groups:
                    group_out = _per_group_unit_field(
                        points, gammas, gammadashs, integrand_key, diff_mode, COIL_CHUNK_SIZE
                    )
                    for pos, coil_idx in enumerate(indices):
                        per_coil[coil_idx] = group_out[pos]
            cached = tuple(per_coil)
            self._field_outputs[cache_key] = cached
        return list(cached)

    def dB_by_dcoilcurrents(self, compute_derivatives: int = 0) -> list[jax.Array]:
        """Return unit-current magnetic field :math:`\\partial_{I_c} \\mathbf{B}` per coil.

        Args:
            compute_derivatives (int): Compatibility parameter matching
                ``BiotSavart.dB_by_dcoilcurrents``; unused.

        Returns:
            list[jax.Array]: One ``(P, 3)`` array in tesla per ampere for each
                public coil, regardless of current value or scaling wrappers.
        """
        return self._eval_per_coil_unit(_Integrand.B, _DiffMode.VALUE)

    def d2B_by_dXdcoilcurrents(self, compute_derivatives: int = 1) -> list[jax.Array]:
        """Return unit-current spatial Jacobian :math:`\\partial_{I_c} \\nabla \\mathbf{B}` per coil.

        Args:
            compute_derivatives (int): Compatibility parameter matching
                ``BiotSavart.d2B_by_dXdcoilcurrents``; unused.

        Returns:
            list[jax.Array]: One ``(P, 3, 3)`` array in tesla per meter per ampere
                for each public coil.
        """
        return self._eval_per_coil_unit(_Integrand.B, _DiffMode.JACOBIAN)

    def d3B_by_dXdXdcoilcurrents(self, compute_derivatives: int = 2) -> list[jax.Array]:
        """Return unit-current spatial Hessian :math:`\\partial_{I_c} \\nabla\\nabla \\mathbf{B}` per coil.

        Args:
            compute_derivatives (int): Compatibility parameter matching
                ``BiotSavart.d3B_by_dXdXdcoilcurrents``; unused.

        Returns:
            list[jax.Array]: One ``(P, 3, 3, 3)`` array in ``T / (m^2 * A)`` per coil.
        """
        return self._eval_per_coil_unit(_Integrand.B, _DiffMode.HESSIAN)

    def dA_by_dcoilcurrents(self, compute_derivatives: int = 0) -> list[jax.Array]:
        """Return unit-current vector potential :math:`\\partial_{I_c} \\mathbf{A}` per coil.

        Args:
            compute_derivatives (int): Compatibility parameter matching
                ``BiotSavart.dA_by_dcoilcurrents``; unused.

        Returns:
            list[jax.Array]: One ``(P, 3)`` array in ``T * m / A`` per coil.
        """
        return self._eval_per_coil_unit(_Integrand.A, _DiffMode.VALUE)

    def d2A_by_dXdcoilcurrents(self, compute_derivatives: int = 1) -> list[jax.Array]:
        """Return unit-current Jacobian :math:`\\partial_{I_c} \\nabla \\mathbf{A}` per coil.

        Args:
            compute_derivatives (int): Compatibility parameter matching
                ``BiotSavart.d2A_by_dXdcoilcurrents``; unused.

        Returns:
            list[jax.Array]: One ``(P, 3, 3)`` array in ``T / A`` per coil.
        """
        return self._eval_per_coil_unit(_Integrand.A, _DiffMode.JACOBIAN)

    def d3A_by_dXdXdcoilcurrents(self, compute_derivatives: int = 2) -> list[jax.Array]:
        """Return unit-current Hessian :math:`\\partial_{I_c} \\nabla\\nabla \\mathbf{A}` per coil.

        Args:
            compute_derivatives (int): Compatibility parameter matching
                ``BiotSavart.d3A_by_dXdXdcoilcurrents``; unused.

        Returns:
            list[jax.Array]: One ``(P, 3, 3, 3)`` array in ``T / (m * A)`` per coil.
        """
        return self._eval_per_coil_unit(_Integrand.A, _DiffMode.HESSIAN)

    def _group_cotangents_to_derivatives(self, groups, device_slots) -> tuple[Derivative, ...]:
        """Copy grouped device cotangents to host once and pull back through public coils."""
        if not self._coils:
            return tuple(Derivative({}) for _ in device_slots)
        host_slots = jax.device_get(device_slots)
        derivatives = []
        for slot in host_slots:
            per_coil = [None] * len(self._coils)
            if len(groups) != len(slot):
                raise ValueError(f"Expected {len(groups)} coil groups, got {len(slot)}.")
            for (_, _, _, indices), (dg, dgd, dc) in zip(groups, slot):
                dg_np = np.asarray(dg, dtype=np.float64)
                dgd_np = np.asarray(dgd, dtype=np.float64)
                dc_np = np.asarray(dc, dtype=np.float64)
                for pos, coil_idx in enumerate(indices):
                    per_coil[coil_idx] = (dg_np[pos], dgd_np[pos], dc_np[pos])
            acc = Derivative({})
            if len(self._coils) != len(per_coil):
                raise ValueError(f"Expected {len(self._coils)} coils, got {len(per_coil)}.")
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
        val_vjp = _get_vjp_kernel(integrand_key, _DiffMode.VALUE)
        jac_vjp = _get_vjp_kernel(integrand_key, _DiffMode.JACOBIAN)
        with _device_context(self._device or points):
            val_slot = [val_vjp(points, v_arr, g, gd, curr) for g, gd, curr, _ in groups]
            jac_slot = [jac_vjp(points, vg_arr, g, gd, curr) for g, gd, curr, _ in groups]
        deriv_val, deriv_jac = self._group_cotangents_to_derivatives(groups, (val_slot, jac_slot))
        return deriv_val, deriv_jac

    def B_vjp(self, v) -> Derivative:
        r"""Vector-Jacobian product of :math:`\mathbf{B}` with respect to coil DOFs.

        Args:
            v (array-like): Magnetic-field cotangent, shape ``(P, 3)``.

        Returns:
            Derivative: Full owner partial derivatives (including fixed DOFs).
        """
        return self._vjp_single(_Integrand.B, _DiffMode.VALUE, v, (3,))

    def B_and_dB_vjp(self, v, vgrad) -> tuple[Derivative, Derivative]:
        r"""Separate vector-Jacobian products for :math:`\mathbf{B}` and :math:`\nabla \mathbf{B}`.

        Args:
            v (array-like): Cotangent for :math:`\mathbf{B}`, shape ``(P, 3)``.
            vgrad (array-like): Cotangent for :math:`\nabla \mathbf{B}`, shape
                ``(P, 3, 3)``, derivative axis before field component.

        Returns:
            tuple[Derivative, Derivative]: Separate ``(B_vjp, dB_vjp)`` objects.
        """
        return self._vjp_pair(_Integrand.B, v, vgrad)

    def A_vjp(self, v) -> Derivative:
        r"""Vector-Jacobian product of :math:`\mathbf{A}` with respect to coil DOFs.

        Args:
            v (array-like): Vector-potential cotangent, shape ``(P, 3)``.

        Returns:
            Derivative: Full owner partial derivatives (including fixed DOFs).
        """
        return self._vjp_single(_Integrand.A, _DiffMode.VALUE, v, (3,))

    def A_and_dA_vjp(self, v, vgrad) -> tuple[Derivative, Derivative]:
        r"""Separate vector-Jacobian products for :math:`\mathbf{A}` and :math:`\nabla \mathbf{A}`.

        Args:
            v (array-like): Cotangent for :math:`\mathbf{A}`, shape ``(P, 3)``.
            vgrad (array-like): Cotangent for :math:`\nabla \mathbf{A}`, shape
                ``(P, 3, 3)``, derivative axis before component.

        Returns:
            tuple[Derivative, Derivative]: Separate ``(A_vjp, dA_vjp)`` objects.
        """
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
        """Serialize coil graph, device platform, and current evaluation points.

        Args:
            serial_objs_dict (dict | None): GSON shared-reference registry.

        Returns:
            dict: Serialized representation for SIMSOPT GSON output.
        """
        serialized = super().as_dict(serial_objs_dict=serial_objs_dict)
        serialized["device"] = None if self._device is None else self._device.platform
        serialized["points"] = None if self._points_jax is None else self.get_points_cart()
        serialized["points_cyl"] = None if self._points_cyl_jax is None else self.get_points_cyl()
        return serialized

    @classmethod
    def from_dict(cls, d, serial_objs_dict, recon_objs):
        """Reconstruct ``JaxBiotSavart`` and its evaluation points from GSON.

        Args:
            d (dict): Serialized dictionary payload.
            serial_objs_dict (dict): GSON shared-reference table.
            recon_objs (dict): Cache of already reconstructed objects.

        Returns:
            JaxBiotSavart: Reconstructed field object with restored device and points.
        """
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
        return field

    def __copy__(self) -> JaxBiotSavart:
        """Return a shallow copy sharing coils and current evaluation points."""
        return self._with_coils(self._coils)

    def __deepcopy__(self, memo) -> JaxBiotSavart:
        """Deep-copy coils into a new ``JaxBiotSavart`` instance."""
        return self._with_coils(copy.deepcopy(self._coils, memo))
