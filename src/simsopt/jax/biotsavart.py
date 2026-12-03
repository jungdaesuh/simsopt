"""JIT-compilable, float64 Biot-Savart magnetic field kernels."""

from __future__ import annotations

from enum import Enum
from functools import lru_cache

import jax
from jax import lax
import jax.numpy as jnp

from ._device import _device_context, ensure_x64, jit, to_device_f64

_MU0_OVER_4PI = 1e-7

# Default tiling sizes for coil chunks, quadrature blocks, and point chunks.
COIL_CHUNK_SIZE = 64
QUADRATURE_BLOCK_SIZE = 64
POINT_CHUNK_SIZE = 1024


class _Integrand(Enum):
    B = "B"


class _DiffMode(Enum):
    VALUE = "value"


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


def _quadrature_block_sum(x, gammas, gammadashs, currents, *, block_size: int, integrand):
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
        zero=(jnp.zeros((), dtype=jnp.float64),) * 3,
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
                (jnp.asarray(start_idx, dtype=jnp.int32),) + (jnp.asarray(0, dtype=jnp.int32),) * (acc.ndim - 1),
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


_INTEGRANDS = {
    _Integrand.B: _biot_savart_B_integrand,
}


@lru_cache(maxsize=64)
def _make_kernel(integrand_key, diff_mode, coil_cs: int, quad_bs: int, point_cs: int):
    """Build and JIT-compile a Biot-Savart kernel for the requested tiling."""
    integrand = _INTEGRANDS[integrand_key]

    def reduce_coil_chunk(x, cg, cgd, cc):
        weighted_sum = _quadrature_block_sum(
            x, cg, cgd, cc, block_size=quad_bs, integrand=integrand
        )
        scale = jnp.asarray(_MU0_OVER_4PI / cg.shape[1], dtype=jnp.float64)
        return scale * jnp.stack(weighted_sum)

    def one_point(x, gammas, gammadashs, currents):
        if currents.shape[0] == 0:
            return jnp.zeros((3,), dtype=jnp.float64)
        return _block_sum(
            (gammas, gammadashs, currents),
            axis=0,
            block_size=coil_cs,
            zero=jnp.zeros((3,), dtype=jnp.float64),
            reduce_block=lambda cg, cgd, cc: reduce_coil_chunk(x, cg, cgd, cc),
        )

    def kernel(points, gammas, gammadashs, currents):
        return _point_chunk_reduce(
            points,
            lambda chunk: jax.vmap(lambda x: one_point(x, gammas, gammadashs, currents))(chunk),
            point_cs,
        )

    kernel.__name__ = f"biotsavart_{integrand_key.value}_{diff_mode.value}"
    return jit(kernel)


def _get_kernel(integrand_key, diff_mode):
    return _make_kernel(integrand_key, diff_mode, COIL_CHUNK_SIZE, QUADRATURE_BLOCK_SIZE, POINT_CHUNK_SIZE)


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

