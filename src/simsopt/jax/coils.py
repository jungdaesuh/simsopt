r"""MJX-style JAX PyTree boundary for SIMSOPT filamentary coils.

Splits a SIMSOPT coil graph into an immutable static/device geometry model
(:class:`CoilModel`) and a flat differentiable parameter vector
(:class:`CoilParams`) ordered identically to ``Optimizable(depends_on=coils).x``.
Supported curves (:class:`CurveXYZFourier`, :class:`JaxCurveXYZFourier`, and
nested :class:`RotatedCurve` wrappers) and affine current expressions
(:class:`Current`, :class:`ScaledCurrent`, :class:`CurrentSum`) are batched by
``(curve_kind, order, nquad)`` into :class:`FourierCoilGroupModel` leaves for
vectorized evaluation and :func:`biot_savart_B` calls.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Sequence, Union

import jax
import jax.numpy as jnp
import numpy as np

from simsopt._core.optimizable import Optimizable
from simsopt.field.coil import Coil, Current, CurrentSum, ScaledCurrent
from simsopt.geo.curve import RotatedCurve
from simsopt.geo.curvexyzfourier import CurveXYZFourier, JaxCurveXYZFourier

from ._device import (
    _device_context,
    ensure_x64,
    jit,
    resolve_device,
    to_device_bool,
    to_device_f64,
    to_device_i32,
)
from .biotsavart import biot_savart_B

__all__ = [
    "CoilModel",
    "CoilParams",
    "FourierCoilGroupModel",
    "biot_savart_B_coils",
    "eval_coil_group",
    "eval_coils",
    "eval_coils_in_order",
    "get_coils",
    "put_coils",
]

# Structural layout records keyed by coil-sequence position instead of
# ``Optimizable.name`` creation counters. ``OwnerLayout`` captures one shared
# curve or current DOF owner as ``(kind, local_full_dof_size, free_mask)`` and
# ``CoilLayout`` captures one coil position as ``(curve_owner, curve_kind,
# order, nquad, quadpoints, rotmat, current_terms)``. The matching
# ``owner_free_slices`` stored on :class:`CoilModel` separately records where
# each owner's free entries sit inside :attr:`CoilParams.free_dofs`.
OwnerLayout = tuple[str, int, tuple[bool, ...]]
CoilLayout = tuple[
    int,
    str,
    int,
    int,
    tuple[float, ...],
    tuple[float, ...],
    tuple[tuple[int, float], ...],
]
LayoutSignature = tuple[tuple[OwnerLayout, ...], tuple[CoilLayout, ...]]

_CoilEntry = tuple[
    int,
    Union[CurveXYZFourier, JaxCurveXYZFourier],
    np.ndarray,
    dict[Any, tuple[Current, float]],
]


@partial(
    jax.tree_util.register_dataclass,
    data_fields=("free_dofs",),
    meta_fields=(),
)
@dataclass(frozen=True)
class CoilParams:
    """Differentiable free degrees of freedom for a coil set.

    Attributes:
        free_dofs: Flat ``float64`` vector of shape ``(n_free_dofs,)`` matching
            ``Optimizable(depends_on=list(coils)).x``. Curve coefficients are
            in meters (m) and currents are in amperes (A).
    """

    free_dofs: jax.Array


@partial(
    jax.tree_util.register_dataclass,
    data_fields=(
        "fixed_curve_dofs",
        "curve_free_mask",
        "curve_free_idx",
        "fixed_current_dofs",
        "current_free_mask",
        "current_free_idx",
        "basis_derivs",
        "base_curve_of_coil",
        "rotmat",
        "current_matrix",
        "current_offset",
    ),
    meta_fields=(
        "order",
        "nquad",
        "shared_basis",
        "max_deriv_order",
        "coil_indices",
        "n_free_dofs",
    ),
)
@dataclass(frozen=True)
class FourierCoilGroupModel:
    r"""Device batch for Fourier coils with matching order and quadrature count.

    All dynamic arrays live in ``data_fields`` so JIT compilation and ``vmap``
    do not recompile when free or fixed coefficient values change at a fixed
    ``n_free_dofs``. Static metadata (``order``, ``nquad``, ``shared_basis``,
    ``max_deriv_order``, ``coil_indices``, and ``n_free_dofs``) is part of the
    PyTree treedef; a fresh :func:`put_coils` call that changes free-DOF masks
    or coil topology changes the enclosing :class:`CoilModel` static layout
    metadata, so :func:`eval_coil_group` recompiles for the new treedef.

    Attributes:
        fixed_curve_dofs: Host-snapshot full curve DOFs (m), shape
            ``(n_base, 3 * (2 * order + 1))``, ``float64``.
        curve_free_mask: Boolean mask of free curve DOFs, shape
            ``(n_base, 3 * (2 * order + 1))``, ``bool``.
        curve_free_idx: Indices into :attr:`CoilParams.free_dofs` for free curve
            entries (``0`` where masked), shape
            ``(n_base, 3 * (2 * order + 1))``, ``int32``.
        fixed_current_dofs: Host-snapshot base currents (A), shape
            ``(n_base_currents,)``, ``float64``.
        current_free_mask: Boolean mask of free base currents, shape
            ``(n_base_currents,)``, ``bool``.
        current_free_idx: Indices into :attr:`CoilParams.free_dofs` for free
            base currents (``0`` where masked), shape ``(n_base_currents,)``,
            ``int32``.
        basis_derivs: Stacked Fourier basis derivatives up to
            ``max_deriv_order``, shape
            ``(max_deriv_order + 1, 2 * order + 1, nquad)`` if
            ``shared_basis`` else
            ``(max_deriv_order + 1, n_base, 2 * order + 1, nquad)``,
            ``float64``.
        base_curve_of_coil: Base-curve index for each coil in this group, shape
            ``(n_coils_in_group,)``, ``int32``.
        rotmat: Composed rotation/reflection matrices applied on the right
            (:math:`\gamma_{\mathrm{coil}} = \gamma_{\mathrm{base}} R`), shape
            ``(n_coils_in_group, 3, 3)``, ``float64``.
        current_matrix: Linear map from base currents (A) to coil currents (A),
            shape ``(n_coils_in_group, n_base_currents)``, ``float64``.
        current_offset: Constant current offsets (A), shape
            ``(n_coils_in_group,)``, ``float64``.
        order: Fourier truncation order :math:`M \ge 0`.
        nquad: Number of quadrature points :math:`Q \ge 1` per coil.
        shared_basis: Whether all base curves in the group share identical
            ``quadpoints``.
        max_deriv_order: Highest parametric derivative order precomputed
            (``1 <= max_deriv_order <= 3``).
        coil_indices: Original indices in the caller's coil sequence.
        n_free_dofs: Expected length of :attr:`CoilParams.free_dofs` validated
            by :func:`eval_coil_group`.
    """

    fixed_curve_dofs: jax.Array
    curve_free_mask: jax.Array
    curve_free_idx: jax.Array
    fixed_current_dofs: jax.Array
    current_free_mask: jax.Array
    current_free_idx: jax.Array
    basis_derivs: jax.Array
    base_curve_of_coil: jax.Array
    rotmat: jax.Array
    current_matrix: jax.Array
    current_offset: jax.Array
    order: int
    nquad: int
    shared_basis: bool
    max_deriv_order: int
    coil_indices: tuple[int, ...]
    n_free_dofs: int

    @property
    def basis(self) -> jax.Array:
        """Fourier position basis of shape ``(2 * order + 1, nquad)``."""
        return self.basis_derivs[0]

    @property
    def basis_dash(self) -> jax.Array:
        """First-derivative Fourier basis wrt normalized curve parameter."""
        return self.basis_derivs[1]

    @property
    def basis_dashdash(self) -> jax.Array | None:
        """Second-derivative Fourier basis if ``max_deriv_order >= 2``."""
        return self.basis_derivs[2] if self.max_deriv_order >= 2 else None

    @property
    def basis_dashdashdash(self) -> jax.Array | None:
        """Third-derivative Fourier basis if ``max_deriv_order >= 3``."""
        return self.basis_derivs[3] if self.max_deriv_order >= 3 else None


@partial(
    jax.tree_util.register_dataclass,
    data_fields=("groups",),
    meta_fields=(
        "n_free_dofs",
        "num_coils",
        "coil_order",
        "max_deriv_order",
        "layout_signature",
        "owner_free_slices",
    ),
)
@dataclass(frozen=True)
class CoilModel:
    """Static and device-packed geometry/topology boundary for SIMSOPT coils.

    Attributes:
        groups: Tuple of :class:`FourierCoilGroupModel` batches grouped by
            ``(curve_kind, order, nquad)``.
        n_free_dofs: Length of :attr:`CoilParams.free_dofs`.
        num_coils: Total number of coils across all groups.
        coil_order: Original coil indices concatenated in group iteration order.
        max_deriv_order: Highest curve derivative order available (``1..3``).
        layout_signature: Hashable immutable signature of the native
            ``Optimizable`` DOF layout keyed by coil-sequence position, used to
            validate :func:`get_coils` independently of ``Optimizable.name``
            creation counters.
        owner_free_slices: Slot ranges into :attr:`CoilParams.free_dofs` for
            each shared curve/current owner, in first-occurrence order across
            the coil sequence; used by :func:`get_coils` to remap free DOFs
            into the target graph's owner order.
    """

    groups: tuple[FourierCoilGroupModel, ...]
    n_free_dofs: int
    num_coils: int
    coil_order: tuple[int, ...]
    max_deriv_order: int
    layout_signature: LayoutSignature
    owner_free_slices: tuple[tuple[int, int], ...]


def _detach_temp_root(root: Optimizable) -> None:
    for parent in dict.fromkeys(root.parents):
        parent._remove_child(root)


def _free_slices_by_dofs(root: Optimizable) -> dict[Any, tuple[int, int]]:
    """Map each free-DOF owner's ``DOFs`` object to its slice in ``root.x``."""
    return {
        opt.dofs: root.dof_indices[opt]
        for opt in root.unique_dof_lineage
        if int(opt.local_dof_size) > 0
    }


def _validate_expected_parents(
    node: Optimizable,
    expected_parents: Sequence[Any],
    coil_idx: int,
    error_cls: type[Exception],
) -> None:
    """Reject extra ``depends_on`` ancestors attached to parsed coil nodes."""
    actual = set(node.parents)
    expected = set(expected_parents)
    if actual != expected:
        extra = [type(p).__name__ for p in node.parents if p not in expected]
        raise error_cls(
            f"{type(node).__name__} at coil {coil_idx} has unsupported extra "
            f"Optimizable dependencies ({extra}); every dependency must be "
            "part of the parsed coil curve/current graph."
        )


def _unwrap_rotated_curve(
    curve: Any, coil_idx: int, error_cls: type[Exception]
) -> tuple[CurveXYZFourier | JaxCurveXYZFourier, np.ndarray]:
    rotmat = np.eye(3, dtype=np.float64)
    current = curve
    while isinstance(current, RotatedCurve):
        _validate_expected_parents(current, (current.curve,), coil_idx, error_cls)
        layer_q = np.asarray(current.quadpoints, dtype=np.float64)
        inner_q = np.asarray(current.curve.quadpoints, dtype=np.float64)
        if layer_q.shape != inner_q.shape or not np.allclose(
            layer_q, inner_q, rtol=0.0, atol=1e-15
        ):
            raise ValueError(
                "RotatedCurve quadpoints do not match wrapped curve at "
                f"coil {coil_idx}."
            )
        # Outermost layer sits rightmost in gamma @ R_inner @ R_outer.
        rotmat = np.asarray(current.rotmat, dtype=np.float64) @ rotmat
        current = current.curve
    if not isinstance(current, (CurveXYZFourier, JaxCurveXYZFourier)):
        raise error_cls(
            f"Unsupported curve type {type(current).__name__!r} at coil {coil_idx}; "
            "expected CurveXYZFourier, JaxCurveXYZFourier, or RotatedCurve."
        )
    _validate_expected_parents(current, (), coil_idx, error_cls)
    return current, rotmat


def _collect_current_weights(
    current: Any, coil_idx: int, error_cls: type[Exception]
) -> dict[Any, tuple[Current, float]]:
    terms: dict[Any, tuple[Current, float]] = {}
    stack: list[tuple[Any, float]] = [(current, 1.0)]
    while stack:
        node, factor = stack.pop()
        if isinstance(node, Current):
            _validate_expected_parents(node, (), coil_idx, error_cls)
            if int(node.local_full_dof_size) != 1:
                raise ValueError(
                    f"Expected Current with 1 DOF at coil {coil_idx}, "
                    f"got {node.local_full_dof_size}."
                )
            dofs_key = node.dofs
            if dofs_key in terms:
                existing_curr, existing_weight = terms[dofs_key]
                if node is not existing_curr and float(node.get_value()) != float(
                    existing_curr.get_value()
                ):
                    raise ValueError(
                        f"Shared-DOF Current objects at coil {coil_idx} have "
                        f"divergent live values ({existing_curr.get_value()} vs "
                        f"{node.get_value()})."
                    )
                terms[dofs_key] = (existing_curr, existing_weight + factor)
            else:
                terms[dofs_key] = (node, factor)
        elif isinstance(node, ScaledCurrent):
            _validate_expected_parents(
                node, (node.current_to_scale,), coil_idx, error_cls
            )
            stack.append((node.current_to_scale, factor * float(node.scale)))
        elif isinstance(node, CurrentSum):
            _validate_expected_parents(
                node, (node.current_a, node.current_b), coil_idx, error_cls
            )
            stack.append((node.current_a, factor))
            stack.append((node.current_b, factor))
        else:
            raise error_cls(
                f"Unsupported current type {type(node).__name__!r} at coil "
                f"{coil_idx}; expected Current, ScaledCurrent, or CurrentSum."
            )
    return terms


def _validate_free_dof_coverage(
    owner_free_slices: Sequence[tuple[int, int]],
    n_free_dofs: int,
    exc_type: type[Exception],
) -> None:
    """Require owner free-DOF slices to partition ``[0, n_free_dofs)`` exactly."""
    n_free_dofs = int(n_free_dofs)
    non_empty: list[tuple[int, int]] = []
    for owner_idx, raw_slice in enumerate(owner_free_slices):
        try:
            start, stop = raw_slice
            start, stop = int(start), int(stop)
        except (TypeError, ValueError) as exc:
            raise exc_type(
                f"Invalid free-DOF slice {raw_slice!r} at owner {owner_idx}; "
                "expected a (start, stop) integer pair."
            ) from exc
        if not (0 <= start <= stop <= n_free_dofs):
            raise exc_type(
                f"Invalid free-DOF slice {(start, stop)!r} at owner {owner_idx} "
                f"for n_free_dofs={n_free_dofs}; expected "
                f"0 <= start <= stop <= n_free_dofs."
            )
        if stop > start:
            non_empty.append((start, stop))
    non_empty.sort()
    cursor = 0
    for start, stop in non_empty:
        if start != cursor:
            kind = "overlapping" if start < cursor else "non-partitioning"
            raise exc_type(
                f"Free-DOF slices are {kind}: expected owner slice starting at "
                f"{cursor}, got {(start, stop)!r}. Coils contain unsupported "
                "extra Optimizable dependencies or non-partitioning free DOFs; "
                "every free DOF must be owned by a parsed coil curve/current."
            )
        cursor = stop
    if cursor != n_free_dofs:
        raise exc_type(
            f"Free-DOF slices do not cover [0, {n_free_dofs}): coverage ends at "
            f"{cursor}. Coils contain unsupported extra Optimizable dependencies "
            "or non-partitioning free DOFs; every free DOF must be owned by a "
            "parsed coil curve/current."
        )


def _compute_layout(
    coils_list: list[Coil],
    free_slices_by_dofs: dict[Any, tuple[int, int]],
    error_cls: type[Exception],
) -> tuple[
    LayoutSignature,
    tuple[tuple[str, Optimizable], ...],
    tuple[tuple[int, int], ...],
    tuple[_CoilEntry, ...],
]:
    """Describe a coil graph's DOF layout by coil-sequence position.

    Walks ``coils_list`` in order and assigns a shared-owner index to each
    curve/current ``DOFs`` object on first occurrence, so the resulting layout
    is independent of ``Optimizable.name`` creation counters. Supported-type
    violations are raised as ``error_cls``. Returns
    ``(signature, owners, owner_free_slices, entries)`` where ``signature`` is
    hashable and comparable across graphs, ``owners`` holds each shared
    ``(kind, optimizable)`` in first-occurrence order, ``owner_free_slices``
    gives the matching ``root.x`` slot ranges, and ``entries`` holds per-coil
    ``(index, base_curve, rotmat, current_terms)`` records.
    """
    owner_index: dict[Any, int] = {}
    owners: list[tuple[str, Optimizable]] = []
    owner_records: list[OwnerLayout] = []
    owner_dofs: list[Any] = []
    coil_records: list[CoilLayout] = []
    entries: list[_CoilEntry] = []

    for coil_idx, coil in enumerate(coils_list):
        if not isinstance(coil, Coil):
            raise error_cls(
                f"Expected Coil at index {coil_idx}, got {type(coil).__name__}."
            )
        _validate_expected_parents(
            coil, (coil.curve, coil.current), coil_idx, error_cls
        )
        base_curve, rotmat = _unwrap_rotated_curve(coil.curve, coil_idx, error_cls)
        quadpoints = np.asarray(base_curve.quadpoints, dtype=np.float64)
        if quadpoints.ndim != 1 or quadpoints.shape[0] == 0:
            raise ValueError(
                f"Coil {coil_idx} has invalid quadpoints shape "
                f"{quadpoints.shape}."
            )
        order = int(base_curve.order)
        if order < 0:
            raise ValueError(
                f"Coil {coil_idx} has negative Fourier order {order}."
            )
        nquad = int(quadpoints.shape[0])
        terms = _collect_current_weights(coil.current, coil_idx, error_cls)

        curve_dofs = base_curve.dofs
        if curve_dofs not in owner_index:
            owner_index[curve_dofs] = len(owners)
            free_mask = tuple(
                bool(flag) for flag in base_curve.local_dofs_free_status
            )
            owners.append(("curve", base_curve))
            owner_records.append(
                ("curve", int(base_curve.local_full_dof_size), free_mask)
            )
            owner_dofs.append(curve_dofs)
        curve_owner = owner_index[curve_dofs]

        for dofs_key, (curr_obj, _) in terms.items():
            if dofs_key not in owner_index:
                owner_index[dofs_key] = len(owners)
                free_mask = tuple(
                    bool(flag) for flag in curr_obj.local_dofs_free_status
                )
                owners.append(("current", curr_obj))
                owner_records.append(
                    ("current", int(curr_obj.local_full_dof_size), free_mask)
                )
                owner_dofs.append(dofs_key)
            else:
                owner_kind, existing_owner = owners[owner_index[dofs_key]]
                if owner_kind != "current":
                    raise ValueError(
                        f"Current at coil {coil_idx} shares DOFs with a {owner_kind}."
                    )
                if curr_obj is not existing_owner and float(
                    curr_obj.get_value()
                ) != float(existing_owner.get_value()):
                    raise ValueError(
                        f"Shared-DOF Current objects at coil {coil_idx} have "
                        f"divergent live values ({existing_owner.get_value()} vs "
                        f"{curr_obj.get_value()})."
                    )

        coil_records.append(
            (
                curve_owner,
                "xyz_fourier",
                order,
                nquad,
                tuple(quadpoints.tolist()),
                tuple(rotmat.ravel().tolist()),
                tuple(
                    (owner_index[dofs_key], float(weight))
                    for dofs_key, (_, weight) in terms.items()
                ),
            )
        )
        entries.append((coil_idx, base_curve, rotmat, terms))

    owner_free_slices = tuple(
        tuple(int(bound) for bound in free_slices_by_dofs.get(dofs_key, (0, 0)))
        for dofs_key in owner_dofs
    )
    signature = (tuple(owner_records), tuple(coil_records))
    return signature, tuple(owners), owner_free_slices, tuple(entries)


def _fourier_basis_derivs(
    quadpoints: np.ndarray,
    order: int,
    max_deriv_order: int,
) -> np.ndarray:
    basis = np.zeros(
        (max_deriv_order + 1, 2 * order + 1, quadpoints.shape[0]), dtype=np.float64
    )
    basis[0, 0, :] = 1.0
    if order == 0:
        return basis

    modes = np.arange(1, order + 1, dtype=np.float64)[:, None]
    w = 2.0 * np.pi * modes
    angles = w * quadpoints[None, :]
    sin_a = np.sin(angles)
    cos_a = np.cos(angles)

    basis[0, 1::2, :] = sin_a
    basis[0, 2::2, :] = cos_a
    basis[1, 1::2, :] = w * cos_a
    basis[1, 2::2, :] = -w * sin_a
    if max_deriv_order >= 2:
        w2 = w * w
        basis[2, 1::2, :] = -w2 * sin_a
        basis[2, 2::2, :] = -w2 * cos_a
    if max_deriv_order >= 3:
        w3 = w2 * w
        basis[3, 1::2, :] = -w3 * cos_a
        basis[3, 2::2, :] = w3 * sin_a
    return basis


def _build_group_model(
    entries: list[_CoilEntry],
    order: int,
    nquad: int,
    max_deriv_order: int,
    n_free_dofs: int,
    free_slices_by_dofs: dict[Any, tuple[int, int]],
    device: jax.Device | None,
) -> FourierCoilGroupModel:
    n_coils = len(entries)
    dof_width = 3 * (2 * order + 1)

    base_curve_index_by_id: dict[int, int] = {}
    base_curves: list[CurveXYZFourier | JaxCurveXYZFourier] = []
    base_curve_of_coil = np.empty(n_coils, dtype=np.int64)
    rotmat = np.empty((n_coils, 3, 3), dtype=np.float64)
    coil_indices: list[int] = []

    base_curr_index_by_dofs: dict[Any, int] = {}
    base_currents: list[Current] = []

    for local_i, (orig_idx, base_curve, rmat, curr_terms) in enumerate(entries):
        coil_indices.append(orig_idx)
        rotmat[local_i] = rmat
        curve_id = id(base_curve)
        if curve_id not in base_curve_index_by_id:
            base_curve_index_by_id[curve_id] = len(base_curves)
            base_curves.append(base_curve)
        base_curve_of_coil[local_i] = base_curve_index_by_id[curve_id]

        for dofs_key, (curr_obj, _) in curr_terms.items():
            if dofs_key not in base_curr_index_by_dofs:
                base_curr_index_by_dofs[dofs_key] = len(base_currents)
                base_currents.append(curr_obj)

    n_base = len(base_curves)
    fixed_curve_dofs = np.empty((n_base, dof_width), dtype=np.float64)
    curve_free_mask = np.empty((n_base, dof_width), dtype=bool)
    curve_free_idx = np.zeros((n_base, dof_width), dtype=np.int64)
    quadpoints_list: list[np.ndarray] = []

    for b_idx, base_curve in enumerate(base_curves):
        full_x = np.array(base_curve.local_full_x, dtype=np.float64, copy=True)
        free_mask = np.asarray(base_curve.local_dofs_free_status, dtype=bool)
        if full_x.shape != (dof_width,) or free_mask.shape != (dof_width,):
            raise ValueError(
                f"Expected {dof_width} DOFs for order={order}, "
                f"got {full_x.shape} and mask {free_mask.shape}."
            )
        fixed_curve_dofs[b_idx] = full_x
        curve_free_mask[b_idx] = free_mask
        if free_mask.any():
            start, stop = free_slices_by_dofs[base_curve.dofs]
            if stop - start != int(np.count_nonzero(free_mask)):
                raise ValueError("Free DOF slice length mismatch for curve.")
            curve_free_idx[b_idx, free_mask] = np.arange(
                start, stop, dtype=np.int64
            )
        quadpoints_list.append(
            np.array(base_curve.quadpoints, dtype=np.float64, copy=True)
        )

    shared_basis = all(
        np.array_equal(q, quadpoints_list[0]) for q in quadpoints_list[1:]
    )
    if shared_basis:
        basis_derivs = _fourier_basis_derivs(
            quadpoints_list[0], order, max_deriv_order
        )
    else:
        basis_derivs = np.stack(
            [
                _fourier_basis_derivs(q, order, max_deriv_order)
                for q in quadpoints_list
            ],
            axis=1,
        )

    n_base_currents = len(base_currents)
    fixed_current_dofs = np.empty(n_base_currents, dtype=np.float64)
    current_free_mask = np.empty(n_base_currents, dtype=bool)
    current_free_idx = np.zeros(n_base_currents, dtype=np.int64)
    for j, curr_obj in enumerate(base_currents):
        # ``sopp.Current.set_dofs`` bypasses the Python DOFs snapshot, so read
        # the live C++ current value rather than ``local_full_x``.
        fixed_current_dofs[j] = float(curr_obj.get_value())
        is_free = bool(curr_obj.local_dofs_free_status[0])
        current_free_mask[j] = is_free
        if is_free:
            start, stop = free_slices_by_dofs[curr_obj.dofs]
            if stop - start != 1:
                raise ValueError("Free DOF slice length mismatch for current.")
            current_free_idx[j] = start

    current_matrix = np.zeros((n_coils, n_base_currents), dtype=np.float64)
    current_offset = np.zeros(n_coils, dtype=np.float64)
    for local_i, (_, _, _, curr_terms) in enumerate(entries):
        for dofs_key, (_, weight) in curr_terms.items():
            current_matrix[local_i, base_curr_index_by_dofs[dofs_key]] += weight

    return FourierCoilGroupModel(
        fixed_curve_dofs=to_device_f64(fixed_curve_dofs, device=device),
        curve_free_mask=to_device_bool(curve_free_mask, device=device),
        curve_free_idx=to_device_i32(curve_free_idx, device=device),
        fixed_current_dofs=to_device_f64(fixed_current_dofs, device=device),
        current_free_mask=to_device_bool(current_free_mask, device=device),
        current_free_idx=to_device_i32(current_free_idx, device=device),
        basis_derivs=to_device_f64(basis_derivs, device=device),
        base_curve_of_coil=to_device_i32(base_curve_of_coil, device=device),
        rotmat=to_device_f64(rotmat, device=device),
        current_matrix=to_device_f64(current_matrix, device=device),
        current_offset=to_device_f64(current_offset, device=device),
        order=order,
        nquad=nquad,
        shared_basis=shared_basis,
        max_deriv_order=max_deriv_order,
        coil_indices=tuple(coil_indices),
        n_free_dofs=n_free_dofs,
    )


def put_coils(
    coils: Sequence[Coil],
    max_deriv_order: int = 1,
    device: Any = None,
) -> tuple[CoilModel, CoilParams]:
    r"""Convert SIMSOPT coils into an MJX-style ``(CoilModel, CoilParams)`` pair.

    Each supported coil evaluates its curve as

    .. math::
        \gamma(\theta) = \left[ \sum_{m=0}^{M} c_m \cos(2\pi m \theta)
        + \sum_{m=1}^{M} s_m \sin(2\pi m \theta) \right] R_{\mathrm{coil}},

    where :math:`\theta \in [0, 1)` are the quadrature points and
    :math:`R_{\mathrm{coil}} \in \mathbb{R}^{3\times 3}` is the composed
    ``RotatedCurve`` transformation. Currents support arbitrary affine
    combinations :math:`I = W I_{\mathrm{base}} + I_0` over ``Current``,
    ``ScaledCurrent``, and ``CurrentSum``.

    Args:
        coils: Sequence of SIMSOPT :class:`~simsopt.field.coil.Coil` objects.
        max_deriv_order: Maximum parametric curve derivative order to
            precompute (``1``, ``2``, or ``3``). Defaults to ``1``.
        device: Optional target JAX device or backend string (``"cpu"``,
            ``"gpu"``, etc.).

    Returns:
        ``(model, params)`` where ``model`` is a static/device
        :class:`CoilModel` and ``params`` is a differentiable :class:`CoilParams`
        whose ``free_dofs`` matches ``Optimizable(depends_on=list(coils)).x``.

    Raises:
        NotImplementedError: If a coil uses an unsupported curve or current.
        TypeError: If an element of ``coils`` is not a :class:`Coil`.
        ValueError: If ``max_deriv_order`` is invalid or curve quadrature/DOFs
            are inconsistent.
    """
    ensure_x64()
    if (
        isinstance(max_deriv_order, bool)
        or not isinstance(max_deriv_order, int)
        or not (1 <= max_deriv_order <= 3)
    ):
        raise ValueError(
            "max_deriv_order must be an integer in [1, 3], "
            f"got {max_deriv_order!r}."
        )

    coils_list = list(coils)
    for coil_idx, coil in enumerate(coils_list):
        if not isinstance(coil, Coil):
            raise TypeError(
                f"Expected Coil at index {coil_idx}, got {type(coil).__name__}."
            )

    resolved_device = resolve_device(device)
    root = Optimizable(depends_on=coils_list)
    try:
        free_dofs_host = np.array(root.x, dtype=np.float64, copy=True)
        free_slices_by_dofs = _free_slices_by_dofs(root)
        layout_signature, owners, owner_free_slices, entries = _compute_layout(
            coils_list, free_slices_by_dofs, NotImplementedError
        )
        _validate_free_dof_coverage(
            owner_free_slices, int(free_dofs_host.shape[0]), NotImplementedError
        )
        # ``sopp.Current.set_dofs`` writes the C++ value while leaving the
        # Python DOFs snapshot stale, so refresh free current slots from the
        # live values; ``_build_group_model`` does the same for fixed currents.
        if len(owners) != len(owner_free_slices):
            raise ValueError(
                "Owner/free-DOF slice count mismatch: "
                f"{len(owners)} owners vs {len(owner_free_slices)} slices."
            )
        for (kind, owner), (start, stop) in zip(owners, owner_free_slices):
            if kind != "current" or stop <= start:
                continue
            if stop - start != 1:
                raise ValueError("Free DOF slice length mismatch for current.")
            free_dofs_host[start] = float(owner.get_value())
    finally:
        _detach_temp_root(root)

    grouped_entries: dict[tuple[str, int, int], list[_CoilEntry]] = {}
    for entry in entries:
        base_curve = entry[1]
        nquad = int(np.asarray(base_curve.quadpoints).shape[0])
        key = ("xyz_fourier", int(base_curve.order), nquad)
        grouped_entries.setdefault(key, []).append(entry)

    groups = tuple(
        _build_group_model(
            entries=group_entries,
            order=order,
            nquad=nquad,
            max_deriv_order=max_deriv_order,
            n_free_dofs=int(free_dofs_host.shape[0]),
            free_slices_by_dofs=free_slices_by_dofs,
            device=resolved_device,
        )
        for (_, order, nquad), group_entries in grouped_entries.items()
    )

    coil_order = tuple(idx for group in groups for idx in group.coil_indices)
    model = CoilModel(
        groups=groups,
        n_free_dofs=int(free_dofs_host.shape[0]),
        num_coils=len(coils_list),
        coil_order=coil_order,
        max_deriv_order=max_deriv_order,
        layout_signature=layout_signature,
        owner_free_slices=owner_free_slices,
    )
    params = CoilParams(
        free_dofs=to_device_f64(free_dofs_host, device=resolved_device)
    )
    return model, params


@jit
def eval_coil_group(
    group: FourierCoilGroupModel,
    params: CoilParams,
) -> tuple[jax.Array, ...]:
    """Evaluate positions (m), derivatives, and currents (A) for one group.

    Args:
        group: Grouped Fourier coil model.
        params: Differentiable coil parameters.

    Returns:
        ``(gammas, gammadashs, currents)`` when ``group.max_deriv_order == 1``,
        or ``(gammas, gammadashs, currents, gammadashdashs[, gammadashdashdashs])``
        for higher derivative orders. Curve arrays have shape
        ``(n_coils_in_group, nquad, 3)`` (m) and ``currents`` has shape
        ``(n_coils_in_group,)`` (A).
    """
    if params.free_dofs.ndim != 1 or params.free_dofs.shape[0] != group.n_free_dofs:
        raise ValueError(
            f"Expected params.free_dofs of shape ({group.n_free_dofs},), "
            f"got {params.free_dofs.shape}."
        )

    if params.free_dofs.size == 0:
        curve_dofs = group.fixed_curve_dofs
        full_currents = group.fixed_current_dofs
    else:
        curve_dofs = jnp.where(
            group.curve_free_mask,
            params.free_dofs[group.curve_free_idx],
            group.fixed_curve_dofs,
        )
        full_currents = jnp.where(
            group.current_free_mask,
            params.free_dofs[group.current_free_idx],
            group.fixed_current_dofs,
        )

    n_base = curve_dofs.shape[0]
    coeffs = curve_dofs.reshape(n_base, 3, 2 * group.order + 1)
    if group.shared_basis:
        base_evals = jnp.einsum("ncd,kdq->knqc", coeffs, group.basis_derivs)
    else:
        base_evals = jnp.einsum("ncd,kndq->knqc", coeffs, group.basis_derivs)

    coil_evals = jnp.einsum(
        "kcqi,cij->kcqj",
        base_evals[:, group.base_curve_of_coil, :, :],
        group.rotmat,
    )
    currents = group.current_matrix @ full_currents + group.current_offset

    gammas = coil_evals[0]
    gammadashs = coil_evals[1]
    if group.max_deriv_order == 1:
        return (gammas, gammadashs, currents)
    if group.max_deriv_order == 2:
        return (gammas, gammadashs, currents, coil_evals[2])
    return (gammas, gammadashs, currents, coil_evals[2], coil_evals[3])


@jit
def eval_coils(
    model: CoilModel,
    params: CoilParams,
) -> tuple[tuple[jax.Array, ...], ...]:
    """Evaluate all coil groups defined in ``model``.

    Args:
        model: Static/device coil model.
        params: Differentiable coil parameters matching ``model.n_free_dofs``.

    Returns:
        Tuple with one :func:`eval_coil_group` output tuple per group in
        ``model.groups``.
    """
    if params.free_dofs.ndim != 1 or params.free_dofs.shape[0] != model.n_free_dofs:
        raise ValueError(
            f"Expected params.free_dofs of shape ({model.n_free_dofs},), "
            f"got {params.free_dofs.shape}."
        )
    return tuple(eval_coil_group(group, params) for group in model.groups)


@jit
def eval_coils_in_order(
    model: CoilModel,
    params: CoilParams,
) -> tuple[tuple[jax.Array, ...], ...]:
    """Evaluate each coil and return per-coil tuples in original input order.

    Args:
        model: Static/device coil model.
        params: Differentiable coil parameters matching ``model.n_free_dofs``.

    Returns:
        Tuple of length ``model.num_coils``. Entry ``i`` is
        ``(gamma_i, gammadash_i, current_i[, ...])`` with shapes ``(nquad_i, 3)``
        (m) and ``()`` (A).
    """
    group_outputs = eval_coils(model, params)
    ordered: list[tuple[jax.Array, ...] | None] = [None] * model.num_coils
    for group, group_eval in zip(model.groups, group_outputs):
        for local_i, orig_i in enumerate(group.coil_indices):
            ordered[orig_i] = tuple(arr[local_i] for arr in group_eval)
    if any(item is None for item in ordered):
        raise RuntimeError("Coil group mapping did not cover all coils.")
    return tuple(item for item in ordered if item is not None)


@jit
def _biot_savart_B_coils_jit(
    points: jax.Array,
    model: CoilModel,
    params: CoilParams,
) -> jax.Array:
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(
            f"Expected points of shape (n_points, 3), got {points.shape}."
        )
    group_outputs = eval_coils(model, params)
    if not group_outputs:
        # Tie zero output to `points` so outer `jax.jit` preserves device placement.
        return jax.lax.optimization_barrier(jnp.isfinite(points)).astype(jnp.float64) * 0.0
    total_b = jnp.zeros((points.shape[0], 3), dtype=jnp.float64)
    for group_eval in group_outputs:
        gammas, gammadashs, currents = group_eval[:3]
        total_b = total_b + biot_savart_B(points, gammas, gammadashs, currents)
    return total_b


def _infer_model_device(model: CoilModel, params: CoilParams) -> jax.Device | None:
    candidates = [params.free_dofs, *(group.rotmat for group in model.groups[:1])]
    for arr in candidates:
        if not isinstance(arr, jax.core.Tracer) and isinstance(arr, jax.Array):
            devices = arr.devices()
            if len(devices) == 1:
                return next(iter(devices))
    return None


def biot_savart_B_coils(
    points: jax.Array | np.ndarray | Sequence[Sequence[float]],
    model: CoilModel,
    params: CoilParams,
) -> jax.Array:
    r"""Evaluate total Biot-Savart magnetic field (T) at Cartesian points.

    .. math::
        \mathbf{B}(\mathbf{x}) = \frac{\mu_0}{4\pi} \sum_{k=1}^{N_{\mathrm{coils}}}
        I_k \frac{1}{Q_k} \sum_{q=0}^{Q_k - 1}
        \frac{(\gamma_k(\theta_q) - \mathbf{x}) \times \gamma_k'(\theta_q)}
        {\|\gamma_k(\theta_q) - \mathbf{x}\|^3}

    Args:
        points: Cartesian evaluation points (m) of shape ``(n_points, 3)``.
            JAX-array inputs must already live on the same device as
            ``(model, params)``; host NumPy arrays and Python sequences are
            moved onto the model's device automatically.
        model: Static/device coil model.
        params: Differentiable coil parameters.

    Returns:
        Magnetic field array of shape ``(n_points, 3)`` in Tesla (T), ``float64``.
    """
    if isinstance(points, (jax.Array, jax.core.Tracer)):
        pts = to_device_f64(points)
    else:
        pts = to_device_f64(points, device=_infer_model_device(model, params))
    with _device_context(pts):
        return _biot_savart_B_coils_jit(pts, model, params)


def get_coils(
    model: CoilModel,
    params: CoilParams,
    coils: Sequence[Coil],
) -> list[Coil]:
    """Write ``params.free_dofs`` back into compatible SIMSOPT coils.

    Validates ``params.free_dofs`` shape, coil count, supported curve/current
    types, sharing topology, Fourier orders, quadrature points, composed
    ``RotatedCurve`` rotations, current weights, and free-DOF masks before
    mutating any coil DOF or invalidating caches. Validation is keyed by
    coil-sequence position rather than ``Optimizable.name`` creation counters,
    so freshly reconstructed coils built in any order receive their matching
    free DOFs and currents; ``params.free_dofs`` is remapped from ``model``'s
    owner order into the target graph's owner order.

    Args:
        model: Static/device coil model produced by :func:`put_coils`.
        params: Coil parameters holding updated ``free_dofs``.
        coils: Target SIMSOPT coil sequence matching ``model``.

    Returns:
        List of the updated SIMSOPT :class:`~simsopt.field.coil.Coil` objects.

    Raises:
        ValueError: If ``params.free_dofs`` shape, ``len(coils)``, or any
            structural layout property (curve/current types, sharing topology,
            orders, quadrature points, rotations, current weights, or
            free-DOF masks) does not match ``model``.
    """
    host_free = np.asarray(params.free_dofs, dtype=np.float64)
    if host_free.ndim != 1 or host_free.shape[0] != model.n_free_dofs:
        raise ValueError(
            f"Expected params.free_dofs of shape ({model.n_free_dofs},), "
            f"got {host_free.shape}."
        )
    coils_list = list(coils)
    if len(coils_list) != model.num_coils:
        raise ValueError(
            f"Expected {model.num_coils} coils to match model, "
            f"got {len(coils_list)}."
        )
    for coil_idx, coil in enumerate(coils_list):
        if not isinstance(coil, Coil):
            raise ValueError(
                f"Expected Coil at index {coil_idx}, got {type(coil).__name__}."
            )

    root = Optimizable(depends_on=coils_list)
    try:
        target_sig, _, target_slices, _ = _compute_layout(
            coils_list, _free_slices_by_dofs(root), ValueError
        )
        _validate_free_dof_coverage(target_slices, int(root.dof_size), ValueError)
        _validate_free_dof_coverage(
            model.owner_free_slices, model.n_free_dofs, ValueError
        )
        if target_sig != model.layout_signature:
            raise ValueError(
                "Target coils do not match CoilModel: curve/current types, "
                "sharing topology, Fourier orders, quadrature points, "
                "rotations, current weights, or free-DOF masks differ."
            )
        if int(root.dof_size) != model.n_free_dofs:
            raise ValueError(
                "Target coils DOF layout or free-status mask does not match "
                "CoilModel."
            )
        remapped = np.empty(model.n_free_dofs, dtype=np.float64)
        if len(model.owner_free_slices) != len(target_slices):
            raise ValueError(
                "Target coils free-DOF slice count does not match CoilModel."
            )
        for (model_start, model_stop), (target_start, target_stop) in zip(
            model.owner_free_slices, target_slices
        ):
            if model_stop - model_start != target_stop - target_start:
                raise ValueError(
                    "Target coils free-DOF layout does not match CoilModel."
                )
            remapped[target_start:target_stop] = host_free[model_start:model_stop]
        if remapped.size > 0:
            for opt, (start, stop) in root.dof_indices.items():
                if stop > start:
                    opt.local_x = remapped[start:stop]
    finally:
        _detach_temp_root(root)

    return coils_list
