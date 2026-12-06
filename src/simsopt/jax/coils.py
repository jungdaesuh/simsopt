r"""MJX-style JAX PyTree boundary for SIMSOPT filamentary coils.

Splits a SIMSOPT coil graph into an immutable static/device geometry model
(:class:`JaxCoilModel`) and a flat differentiable parameter vector (:class:`JaxCoilParams`)
ordered identically to ``Optimizable(depends_on=coils).x``. Supported curves
(:class:`CurveXYZFourier`, :class:`JaxCurveXYZFourier`, nested :class:`RotatedCurve`)
and linear currents (:class:`Current`, :class:`ScaledCurrent`, :class:`CurrentSum`)
are batched by ``(curve_kind, order, nquad)`` into :class:`JaxFourierCoilGroupModel` leaves.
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
    "JaxCoilModel",
    "JaxCoilParams",
    "JaxFourierCoilGroupModel",
    "biot_savart_B_coils",
    "eval_coil_group",
    "eval_coils",
    "eval_coils_in_order",
    "get_coils",
    "put_coils",
]

# Positional layout records keyed by coil-sequence order (independent of Optimizable.name).
# OwnerLayout = (kind, local_full_dof_size, free_mask);
# CoilLayout = (curve_owner, curve_kind, order, nquad, quadpoints, rotmat, current_terms).
OwnerLayout = tuple[str, int, tuple[bool, ...]]
CoilLayout = tuple[int, str, int, int, tuple[float, ...], tuple[float, ...], tuple[tuple[int, float], ...]]
LayoutSignature = tuple[tuple[OwnerLayout, ...], tuple[CoilLayout, ...]]
_CoilEntry = tuple[int, Union[CurveXYZFourier, JaxCurveXYZFourier], np.ndarray, dict[Any, tuple[Current, float]]]


@partial(jax.tree_util.register_dataclass, data_fields=("free_dofs",), meta_fields=())
@dataclass(frozen=True)
class JaxCoilParams:
    """Differentiable free degrees of freedom matching ``Optimizable(depends_on=list(coils)).x``.

    Attributes:
        free_dofs: Flat ``float64`` vector, shape ``(n_free_dofs,)`` (curves [m], currents [A]).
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
    ),
    meta_fields=("order", "nquad", "shared_basis", "max_deriv_order", "coil_indices", "n_free_dofs"),
)
@dataclass(frozen=True)
class JaxFourierCoilGroupModel:
    r"""Device batch for Fourier coils sharing ``(order, nquad)``.

    Dynamic arrays live in ``data_fields`` (no JIT/``vmap`` recompile on value changes);
    structural metadata (``order``, ``nquad``, ``shared_basis``, ``max_deriv_order``,
    ``coil_indices``, ``n_free_dofs``) lives in ``meta_fields``.

    Attributes:
        fixed_curve_dofs: Full curve DOFs [m], ``(n_base, 3 * (2 * order + 1))``, ``float64``.
        curve_free_mask: Free curve DOF mask, ``(n_base, 3 * (2 * order + 1))``, ``bool``.
        curve_free_idx: Indices into ``JaxCoilParams.free_dofs`` (``0`` where fixed), ``int32``.
        fixed_current_dofs: Base currents [A], ``(n_base_currents,)``, ``float64``.
        current_free_mask: Free base-current mask, ``(n_base_currents,)``, ``bool``.
        current_free_idx: Indices into ``JaxCoilParams.free_dofs`` (``0`` where fixed), ``int32``.
        basis_derivs: Stacked Fourier basis derivatives ``0..max_deriv_order``, shape
            ``(max_deriv_order + 1, 2 * order + 1, nquad)`` if ``shared_basis`` else
            ``(max_deriv_order + 1, n_base, 2 * order + 1, nquad)``, ``float64``.
        base_curve_of_coil: Base-curve index per coil, ``(n_coils_in_group,)``, ``int32``.
        rotmat: Composed right-multiplied rotations (:math:`\gamma = \gamma_{\mathrm{base}} R`), ``(C_g, 3, 3)``.
        current_matrix: Linear map from base currents [A] to coil currents [A], ``(C_g, n_base_currents)``.
        order: Fourier truncation order :math:`M \ge 0`.
        nquad: Quadrature count :math:`Q \ge 1` per coil.
        shared_basis: Whether all base curves share identical ``quadpoints``.
        max_deriv_order: Highest precomputed parametric derivative order (``1..3``).
        coil_indices: Original indices in the caller's coil sequence.
        n_free_dofs: Expected ``JaxCoilParams.free_dofs`` length.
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
    order: int
    nquad: int
    shared_basis: bool
    max_deriv_order: int
    coil_indices: tuple[int, ...]
    n_free_dofs: int


@partial(
    jax.tree_util.register_dataclass,
    data_fields=("groups",),
    meta_fields=("n_free_dofs", "num_coils", "coil_order", "max_deriv_order", "layout_signature", "owner_free_slices"),
)
@dataclass(frozen=True)
class JaxCoilModel:
    """Static and device-packed geometry/topology boundary for SIMSOPT coils.

    Attributes:
        groups: :class:`JaxFourierCoilGroupModel` batches grouped by ``(curve_kind, order, nquad)``.
        n_free_dofs: Expected length of :attr:`JaxCoilParams.free_dofs`.
        num_coils: Total coil count across all groups.
        coil_order: Original coil indices concatenated in group iteration order.
        max_deriv_order: Highest curve derivative order available (``1..3``).
        layout_signature: Positional structural layout signature independent of ``Optimizable.name``.
        owner_free_slices: Slot ranges in :attr:`JaxCoilParams.free_dofs` per shared owner in coil order.
    """

    groups: tuple[JaxFourierCoilGroupModel, ...]
    n_free_dofs: int
    num_coils: int
    coil_order: tuple[int, ...]
    max_deriv_order: int
    layout_signature: LayoutSignature
    owner_free_slices: tuple[tuple[int, int], ...]


def _check_free_dofs(free_dofs, expected_len: int) -> None:
    if free_dofs.ndim != 1 or free_dofs.shape[0] != expected_len:
        raise ValueError(f"Expected params.free_dofs of shape ({expected_len},), got {free_dofs.shape}.")


def _detach_temp_root(root: Optimizable) -> None:
    for parent in dict.fromkeys(root.parents):
        parent._remove_child(root)


def _free_slices_by_dofs(root: Optimizable) -> dict[Any, tuple[int, int]]:
    """Map each free-DOF owner's ``DOFs`` object to its slice in ``root.x``."""
    return {opt.dofs: root.dof_indices[opt] for opt in root.unique_dof_lineage if int(opt.local_dof_size) > 0}


def _validate_expected_parents(
    node: Optimizable, expected_parents: Sequence[Any], coil_idx: int, error_cls: type[Exception]
) -> None:
    """Reject extra ``depends_on`` ancestors attached to parsed coil nodes."""
    expected = set(expected_parents)
    if set(node.parents) != expected:
        extra = [type(p).__name__ for p in node.parents if p not in expected]
        raise error_cls(
            f"{type(node).__name__} at coil {coil_idx} has unsupported extra Optimizable dependencies "
            f"({extra}); every dependency must be part of the parsed coil curve/current graph."
        )


def _check_same_current_value(existing: Current, candidate: Current, coil_idx: int) -> None:
    if candidate is not existing and float(candidate.get_value()) != float(existing.get_value()):
        raise ValueError(
            f"Shared-DOF Current objects at coil {coil_idx} have divergent live values "
            f"({existing.get_value()} vs {candidate.get_value()})."
        )


def _unwrap_rotated_curve(
    curve: Any, coil_idx: int, error_cls: type[Exception]
) -> tuple[CurveXYZFourier | JaxCurveXYZFourier, np.ndarray]:
    rotmat = np.eye(3, dtype=np.float64)
    current = curve
    while type(current) is RotatedCurve:
        _validate_expected_parents(current, (current.curve,), coil_idx, error_cls)
        layer_q = np.asarray(current.quadpoints, dtype=np.float64)
        inner_q = np.asarray(current.curve.quadpoints, dtype=np.float64)
        if layer_q.shape != inner_q.shape or not np.allclose(layer_q, inner_q, rtol=0.0, atol=1e-15):
            raise ValueError(f"RotatedCurve quadpoints do not match wrapped curve at coil {coil_idx}.")
        # Outermost layer sits rightmost in gamma @ R_inner @ R_outer.
        rotmat = np.asarray(current.rotmat, dtype=np.float64) @ rotmat
        current = current.curve
    if type(current) not in (CurveXYZFourier, JaxCurveXYZFourier):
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
        if type(node) is Current:
            _validate_expected_parents(node, (), coil_idx, error_cls)
            if int(node.local_full_dof_size) != 1:
                raise ValueError(f"Expected Current with 1 DOF at coil {coil_idx}, got {node.local_full_dof_size}.")
            dofs_key = node.dofs
            if dofs_key in terms:
                existing_curr, existing_weight = terms[dofs_key]
                _check_same_current_value(existing_curr, node, coil_idx)
                terms[dofs_key] = (existing_curr, existing_weight + factor)
            else:
                terms[dofs_key] = (node, factor)
        elif type(node) is ScaledCurrent:
            _validate_expected_parents(node, (node.current_to_scale,), coil_idx, error_cls)
            stack.append((node.current_to_scale, factor * float(node.scale)))
        elif type(node) is CurrentSum:
            _validate_expected_parents(node, (node.current_a, node.current_b), coil_idx, error_cls)
            stack.append((node.current_a, factor))
            stack.append((node.current_b, factor))
        else:
            raise error_cls(
                f"Unsupported current type {type(node).__name__!r} at coil {coil_idx}; "
                "expected Current, ScaledCurrent, or CurrentSum."
            )
    return terms


def _validate_free_dof_coverage(
    owner_free_slices: Sequence[tuple[int, int]], n_free_dofs: int, exc_type: type[Exception]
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
                f"Invalid free-DOF slice {raw_slice!r} at owner {owner_idx}; expected a (start, stop) integer pair."
            ) from exc
        if not (0 <= start <= stop <= n_free_dofs):
            raise exc_type(
                f"Invalid free-DOF slice {(start, stop)!r} at owner {owner_idx} "
                f"for n_free_dofs={n_free_dofs}; expected 0 <= start <= stop <= n_free_dofs."
            )
        if stop > start:
            non_empty.append((start, stop))
    non_empty.sort()
    cursor = 0
    for start, stop in non_empty:
        if start != cursor:
            kind = "overlapping" if start < cursor else "non-partitioning"
            raise exc_type(
                f"Free-DOF slices are {kind}: expected owner slice starting at {cursor}, got {(start, stop)!r}. "
                "Every free DOF must be owned by a parsed coil curve/current."
            )
        cursor = stop
    if cursor != n_free_dofs:
        raise exc_type(
            f"Free-DOF slices do not cover [0, {n_free_dofs}): coverage ends at {cursor}. "
            "Every free DOF must be owned by a parsed coil curve/current."
        )


def _compute_layout(
    coils_list: list[Coil], free_slices_by_dofs: dict[Any, tuple[int, int]], error_cls: type[Exception]
) -> tuple[LayoutSignature, tuple[tuple[str, Optimizable], ...], tuple[tuple[int, int], ...], tuple[_CoilEntry, ...]]:
    """Build positional layout signature, shared owners, free slices, and per-coil entries."""
    owner_index: dict[Any, int] = {}
    owners: list[tuple[str, Optimizable]] = []
    owner_records: list[OwnerLayout] = []
    owner_dofs: list[Any] = []
    coil_records: list[CoilLayout] = []
    entries: list[_CoilEntry] = []

    def register_owner(dofs_key, kind: str, obj: Optimizable) -> int:
        if dofs_key not in owner_index:
            owner_index[dofs_key] = len(owners)
            free_mask = tuple(bool(flag) for flag in obj.local_dofs_free_status)
            owners.append((kind, obj))
            owner_records.append((kind, int(obj.local_full_dof_size), free_mask))
            owner_dofs.append(dofs_key)
        return owner_index[dofs_key]

    for coil_idx, coil in enumerate(coils_list):
        if type(coil) is not Coil:
            raise error_cls(f"Expected Coil at index {coil_idx}, got {type(coil).__name__}.")
        _validate_expected_parents(coil, (coil.curve, coil.current), coil_idx, error_cls)
        base_curve, rotmat = _unwrap_rotated_curve(coil.curve, coil_idx, error_cls)
        quadpoints = np.asarray(base_curve.quadpoints, dtype=np.float64)
        if quadpoints.ndim != 1 or quadpoints.shape[0] == 0:
            raise ValueError(f"Coil {coil_idx} has invalid quadpoints shape {quadpoints.shape}.")
        order = int(base_curve.order)
        if order < 0:
            raise ValueError(f"Coil {coil_idx} has negative Fourier order {order}.")
        nquad = int(quadpoints.shape[0])
        terms = _collect_current_weights(coil.current, coil_idx, error_cls)

        curve_owner = register_owner(base_curve.dofs, "curve", base_curve)
        for dofs_key, (curr_obj, _) in terms.items():
            if dofs_key not in owner_index:
                register_owner(dofs_key, "current", curr_obj)
            else:
                owner_kind, existing_owner = owners[owner_index[dofs_key]]
                if owner_kind != "current":
                    raise ValueError(f"Current at coil {coil_idx} shares DOFs with a {owner_kind}.")
                _check_same_current_value(existing_owner, curr_obj, coil_idx)

        coil_records.append(
            (
                curve_owner,
                "xyz_fourier",
                order,
                nquad,
                tuple(quadpoints.tolist()),
                tuple(rotmat.ravel().tolist()),
                tuple((owner_index[dofs_key], float(weight)) for dofs_key, (_, weight) in terms.items()),
            )
        )
        entries.append((coil_idx, base_curve, rotmat, terms))

    owner_free_slices = tuple(
        tuple(int(bound) for bound in free_slices_by_dofs.get(dofs_key, (0, 0))) for dofs_key in owner_dofs
    )
    return (tuple(owner_records), tuple(coil_records)), tuple(owners), owner_free_slices, tuple(entries)


def _fourier_basis_derivs(quadpoints: np.ndarray, order: int, max_deriv_order: int) -> np.ndarray:
    basis = np.zeros((max_deriv_order + 1, 2 * order + 1, quadpoints.shape[0]), dtype=np.float64)
    basis[0, 0, :] = 1.0
    if order == 0:
        return basis

    w = 2.0 * np.pi * np.arange(1, order + 1, dtype=np.float64)[:, None]
    angles = w * quadpoints[None, :]
    sin_a, cos_a = np.sin(angles), np.cos(angles)
    basis[0, 1::2, :], basis[0, 2::2, :] = sin_a, cos_a
    basis[1, 1::2, :], basis[1, 2::2, :] = w * cos_a, -w * sin_a
    if max_deriv_order >= 2:
        w2 = w * w
        basis[2, 1::2, :], basis[2, 2::2, :] = -w2 * sin_a, -w2 * cos_a
    if max_deriv_order >= 3:
        w3 = w2 * w
        basis[3, 1::2, :], basis[3, 2::2, :] = -w3 * cos_a, w3 * sin_a
    return basis


def _build_group_model(
    entries: list[_CoilEntry],
    order: int,
    nquad: int,
    max_deriv_order: int,
    n_free_dofs: int,
    free_slices_by_dofs: dict[Any, tuple[int, int]],
    device: jax.Device | None,
) -> JaxFourierCoilGroupModel:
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
            raise ValueError(f"Expected {dof_width} DOFs for order={order}, got {full_x.shape} and {free_mask.shape}.")
        fixed_curve_dofs[b_idx] = full_x
        curve_free_mask[b_idx] = free_mask
        if free_mask.any():
            start, stop = free_slices_by_dofs[base_curve.dofs]
            if stop - start != int(np.count_nonzero(free_mask)):
                raise ValueError("Free DOF slice length mismatch for curve.")
            curve_free_idx[b_idx, free_mask] = np.arange(start, stop, dtype=np.int64)
        quadpoints_list.append(np.array(base_curve.quadpoints, dtype=np.float64, copy=True))

    shared_basis = all(np.array_equal(q, quadpoints_list[0]) for q in quadpoints_list[1:])
    if shared_basis:
        basis_derivs = _fourier_basis_derivs(quadpoints_list[0], order, max_deriv_order)
    else:
        basis_derivs = np.stack([_fourier_basis_derivs(q, order, max_deriv_order) for q in quadpoints_list], axis=1)

    n_base_currents = len(base_currents)
    fixed_current_dofs = np.empty(n_base_currents, dtype=np.float64)
    current_free_mask = np.empty(n_base_currents, dtype=bool)
    current_free_idx = np.zeros(n_base_currents, dtype=np.int64)
    for j, curr_obj in enumerate(base_currents):
        # ``sopp.Current.set_dofs`` bypasses the Python DOFs snapshot; read the live C++ value.
        fixed_current_dofs[j] = float(curr_obj.get_value())
        is_free = bool(curr_obj.local_dofs_free_status[0])
        current_free_mask[j] = is_free
        if is_free:
            start, stop = free_slices_by_dofs[curr_obj.dofs]
            if stop - start != 1:
                raise ValueError("Free DOF slice length mismatch for current.")
            current_free_idx[j] = start

    current_matrix = np.zeros((n_coils, n_base_currents), dtype=np.float64)
    for local_i, (_, _, _, curr_terms) in enumerate(entries):
        for dofs_key, (_, weight) in curr_terms.items():
            current_matrix[local_i, base_curr_index_by_dofs[dofs_key]] += weight

    return JaxFourierCoilGroupModel(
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
        order=order,
        nquad=nquad,
        shared_basis=shared_basis,
        max_deriv_order=max_deriv_order,
        coil_indices=tuple(coil_indices),
        n_free_dofs=n_free_dofs,
    )


def put_coils(
    coils: Sequence[Coil], max_deriv_order: int = 1, device: Any = None
) -> tuple[JaxCoilModel, JaxCoilParams]:
    r"""Convert SIMSOPT coils into an MJX-style ``(JaxCoilModel, JaxCoilParams)`` pair.

    Evaluates Fourier curves :math:`\gamma(\theta) = [\sum_{m=0}^M c_m \cos(2\pi m\theta)
    + \sum_{m=1}^M s_m \sin(2\pi m\theta)] R_{\mathrm{coil}}` and linear current
    combinations :math:`I = W I_{\mathrm{base}}` over ``Current``, ``ScaledCurrent``,
    and ``CurrentSum``.

    Args:
        coils: Sequence of SIMSOPT :class:`~simsopt.field.coil.Coil` objects.
        max_deriv_order: Maximum parametric curve derivative order to precompute (``1..3``).
        device: Optional target JAX device or backend string (``"cpu"``, ``"gpu"``, etc.).

    Returns:
        ``(model, params)`` with ``params.free_dofs`` matching ``Optimizable(depends_on=list(coils)).x``.

    Raises:
        NotImplementedError: If a coil uses an unsupported curve, current, or extra dependency.
        TypeError: If an element of ``coils`` is not a :class:`Coil`.
        ValueError: If ``max_deriv_order`` is invalid or curve quadrature/DOFs are inconsistent.
    """
    ensure_x64()
    if isinstance(max_deriv_order, bool) or not isinstance(max_deriv_order, int) or not (1 <= max_deriv_order <= 3):
        raise ValueError(f"max_deriv_order must be an integer in [1, 3], got {max_deriv_order!r}.")

    coils_list = list(coils)
    for coil_idx, coil in enumerate(coils_list):
        if not isinstance(coil, Coil):
            raise TypeError(f"Expected Coil at index {coil_idx}, got {type(coil).__name__}.")

    resolved_device = resolve_device(device)
    root = Optimizable(depends_on=coils_list)
    try:
        free_dofs_host = np.array(root.x, dtype=np.float64, copy=True)
        free_slices_by_dofs = _free_slices_by_dofs(root)
        layout_signature, owners, owner_free_slices, entries = _compute_layout(
            coils_list, free_slices_by_dofs, NotImplementedError
        )
        _validate_free_dof_coverage(owner_free_slices, int(free_dofs_host.shape[0]), NotImplementedError)
        # ``sopp.Current.set_dofs`` updates C++ state without updating Python DOFs; refresh free currents.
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
        key = ("xyz_fourier", int(base_curve.order), int(np.asarray(base_curve.quadpoints).shape[0]))
        grouped_entries.setdefault(key, []).append(entry)

    n_free = int(free_dofs_host.shape[0])
    groups = tuple(
        _build_group_model(group_entries, order, nquad, max_deriv_order, n_free, free_slices_by_dofs, resolved_device)
        for (_, order, nquad), group_entries in grouped_entries.items()
    )
    model = JaxCoilModel(
        groups=groups,
        n_free_dofs=n_free,
        num_coils=len(coils_list),
        coil_order=tuple(idx for group in groups for idx in group.coil_indices),
        max_deriv_order=max_deriv_order,
        layout_signature=layout_signature,
        owner_free_slices=owner_free_slices,
    )
    return model, JaxCoilParams(free_dofs=to_device_f64(free_dofs_host, device=resolved_device))


def _eval_coil_group_derivs(
    group: JaxFourierCoilGroupModel, params: JaxCoilParams, deriv_count: int
) -> tuple[jax.Array, jax.Array]:
    """Evaluate the first ``deriv_count`` curve derivative orders and currents for one group."""
    _check_free_dofs(params.free_dofs, group.n_free_dofs)
    if params.free_dofs.size == 0:
        curve_dofs, full_currents = group.fixed_curve_dofs, group.fixed_current_dofs
    else:
        curve_dofs = jnp.where(group.curve_free_mask, params.free_dofs[group.curve_free_idx], group.fixed_curve_dofs)
        full_currents = jnp.where(
            group.current_free_mask, params.free_dofs[group.current_free_idx], group.fixed_current_dofs
        )

    coeffs = curve_dofs.reshape(curve_dofs.shape[0], 3, 2 * group.order + 1)
    einsum_spec = "ncd,kdq->knqc" if group.shared_basis else "ncd,kndq->knqc"
    base_evals = jnp.einsum(einsum_spec, coeffs, group.basis_derivs[:deriv_count])
    coil_evals = jnp.einsum("kcqi,cij->kcqj", base_evals[:, group.base_curve_of_coil, :, :], group.rotmat)
    return coil_evals, group.current_matrix @ full_currents


@jit
def eval_coil_group(group: JaxFourierCoilGroupModel, params: JaxCoilParams) -> tuple[jax.Array, ...]:
    """Evaluate positions [m], derivatives, and currents [A] for one group.

    Args:
        group: Grouped Fourier coil model.
        params: Differentiable coil parameters matching ``group.n_free_dofs``.

    Returns:
        ``(gammas, gammadashs, currents[, gammadashdashs[, gammadashdashdashs]])``
        with curve arrays of shape ``(C_g, Q, 3)`` [m] and ``currents`` of shape ``(C_g,)`` [A].
    """
    coil_evals, currents = _eval_coil_group_derivs(group, params, group.max_deriv_order + 1)
    return (coil_evals[0], coil_evals[1], currents, *(coil_evals[k] for k in range(2, group.max_deriv_order + 1)))


@jit
def eval_coils(model: JaxCoilModel, params: JaxCoilParams) -> tuple[tuple[jax.Array, ...], ...]:
    """Evaluate all coil groups defined in ``model``.

    Args:
        model: Static/device coil model.
        params: Differentiable coil parameters matching ``model.n_free_dofs``.

    Returns:
        Tuple with one :func:`eval_coil_group` output tuple per group in ``model.groups``.
    """
    _check_free_dofs(params.free_dofs, model.n_free_dofs)
    return tuple(eval_coil_group(group, params) for group in model.groups)


@jit
def eval_coils_in_order(model: JaxCoilModel, params: JaxCoilParams) -> tuple[tuple[jax.Array, ...], ...]:
    """Evaluate each coil and return per-coil tuples in original input order.

    Args:
        model: Static/device coil model.
        params: Differentiable coil parameters matching ``model.n_free_dofs``.

    Returns:
        Tuple of length ``model.num_coils`` with ``(gamma, gammadash, current[, ...])``
        arrays of shape ``(Q_i, 3)`` [m] and ``()`` [A].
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
def _biot_savart_B_coils_jit(points: jax.Array, model: JaxCoilModel, params: JaxCoilParams) -> jax.Array:
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"Expected points of shape (n_points, 3), got {points.shape}.")
    _check_free_dofs(params.free_dofs, model.n_free_dofs)
    if not model.groups:
        # Tie zero output to `points` so outer `jax.jit` preserves device placement.
        return jax.lax.optimization_barrier(jnp.isfinite(points)).astype(jnp.float64) * 0.0
    total_b = jnp.zeros((points.shape[0], 3), dtype=jnp.float64)
    for group in model.groups:
        # Biot-Savart only needs gamma and gammadash; slice basis_derivs[:2] to skip higher derivs.
        coil_evals, currents = _eval_coil_group_derivs(group, params, 2)
        total_b = total_b + biot_savart_B(points, coil_evals[0], coil_evals[1], currents)
    return total_b


def _infer_model_device(model: JaxCoilModel, params: JaxCoilParams) -> jax.Device | None:
    for arr in (params.free_dofs, *(group.rotmat for group in model.groups[:1])):
        if not isinstance(arr, jax.core.Tracer) and isinstance(arr, jax.Array):
            devices = arr.devices()
            if len(devices) == 1:
                return next(iter(devices))
    return None


def biot_savart_B_coils(
    points: jax.Array | np.ndarray | Sequence[Sequence[float]], model: JaxCoilModel, params: JaxCoilParams
) -> jax.Array:
    r"""Evaluate total Biot-Savart magnetic field [T] at Cartesian points ``(P, 3)`` [m].

    .. math::

        \mathbf{B}(\mathbf{x}) = \frac{\mu_0}{4\pi} \sum_{k=1}^{N_{\mathrm{coils}}}
        I_k \frac{1}{Q_k} \sum_{q=0}^{Q_k - 1}
        \frac{\boldsymbol{\gamma}_k'(\theta_q) \times (\mathbf{x} - \boldsymbol{\gamma}_k(\theta_q))}
        {|\mathbf{x} - \boldsymbol{\gamma}_k(\theta_q)|^3}

    JAX-array ``points`` must match ``(model, params)``'s device; host NumPy arrays
    and sequences are placed onto the model's device automatically.

    Args:
        points: Cartesian evaluation points, shape ``(P, 3)`` [m].
        model: Static/device coil model.
        params: Differentiable coil parameters.

    Returns:
        Magnetic field array, shape ``(P, 3)`` [T], ``float64``.
    """
    pts = (
        to_device_f64(points)
        if isinstance(points, (jax.Array, jax.core.Tracer))
        else to_device_f64(points, device=_infer_model_device(model, params))
    )
    with _device_context(pts):
        return _biot_savart_B_coils_jit(pts, model, params)


def _validate_fixed_values(model: JaxCoilModel, entries: tuple[_CoilEntry, ...]) -> None:
    """Verify fixed curve DOFs and fixed currents on target coils match ``model``."""
    for group in model.groups:
        curve_free = np.asarray(group.curve_free_mask, dtype=bool)
        if not np.all(curve_free):
            fixed_curves = np.asarray(group.fixed_curve_dofs, dtype=np.float64)
            base_of_coil = np.asarray(group.base_curve_of_coil, dtype=np.int64)
            for local_i, orig_idx in enumerate(group.coil_indices):
                b_idx = int(base_of_coil[local_i])
                fixed_mask = ~curve_free[b_idx]
                if fixed_mask.any():
                    target_full_x = np.asarray(entries[orig_idx][1].local_full_x, dtype=np.float64)
                    if not np.array_equal(target_full_x[fixed_mask], fixed_curves[b_idx, fixed_mask]):
                        raise ValueError(
                            f"Target coil {orig_idx} fixed curve DOF values do not match JaxCoilModel; "
                            "call put_coils again after changing fixed values."
                        )
        curr_free = np.asarray(group.current_free_mask, dtype=bool)
        if not np.all(curr_free):
            fixed_currs = np.asarray(group.fixed_current_dofs, dtype=np.float64)
            seen_dofs: set[Any] = set()
            target_base_currents: list[Current] = []
            for orig_idx in group.coil_indices:
                for dofs_key, (curr_obj, _) in entries[orig_idx][3].items():
                    if dofs_key not in seen_dofs:
                        seen_dofs.add(dofs_key)
                        target_base_currents.append(curr_obj)
            if len(target_base_currents) != fixed_currs.shape[0]:
                raise ValueError("Target coils fixed current layout does not match JaxCoilModel.")
            for j, curr_obj in enumerate(target_base_currents):
                if not curr_free[j] and float(curr_obj.get_value()) != float(fixed_currs[j]):
                    raise ValueError(
                        "Target coil fixed current values do not match JaxCoilModel; "
                        "call put_coils again after changing fixed values."
                    )


def get_coils(model: JaxCoilModel, params: JaxCoilParams, coils: Sequence[Coil]) -> list[Coil]:
    """Validate target coils positionally and write ``params.free_dofs`` back into ``coils``.

    Validates parameter shape, coil count, types, sharing topology, orders, quadrature
    points, rotations, current weights, free-DOF masks, and fixed curve/current values
    before mutating any coil, remapping ``params.free_dofs`` from ``model``'s owner
    order into the target graph's order regardless of ``Optimizable.name`` creation counters.

    Args:
        model: Static/device coil model produced by :func:`put_coils`.
        params: Coil parameters holding updated ``free_dofs``.
        coils: Compatible target SIMSOPT coil sequence.

    Returns:
        List of the updated SIMSOPT :class:`~simsopt.field.coil.Coil` objects.

    Raises:
        ValueError: If ``params.free_dofs`` shape, coil count, structural layout, or
            fixed curve/current values differ.
    """
    host_free = np.asarray(params.free_dofs, dtype=np.float64)
    _check_free_dofs(host_free, model.n_free_dofs)
    coils_list = list(coils)
    if len(coils_list) != model.num_coils:
        raise ValueError(f"Expected {model.num_coils} coils to match model, got {len(coils_list)}.")
    for coil_idx, coil in enumerate(coils_list):
        if type(coil) is not Coil:
            raise ValueError(f"Expected Coil at index {coil_idx}, got {type(coil).__name__}.")

    root = Optimizable(depends_on=coils_list)
    try:
        target_sig, _, target_slices, target_entries = _compute_layout(
            coils_list, _free_slices_by_dofs(root), ValueError
        )
        _validate_free_dof_coverage(target_slices, int(root.dof_size), ValueError)
        _validate_free_dof_coverage(model.owner_free_slices, model.n_free_dofs, ValueError)
        if target_sig != model.layout_signature:
            raise ValueError(
                "Target coils do not match JaxCoilModel: curve/current types, sharing topology, "
                "Fourier orders, quadrature points, rotations, current weights, or free-DOF masks differ."
            )
        if int(root.dof_size) != model.n_free_dofs:
            raise ValueError("Target coils DOF layout or free-status mask does not match JaxCoilModel.")
        if len(model.owner_free_slices) != len(target_slices):
            raise ValueError("Target coils free-DOF slice count does not match JaxCoilModel.")
        _validate_fixed_values(model, target_entries)
        remapped = np.empty(model.n_free_dofs, dtype=np.float64)
        for (m_start, m_stop), (t_start, t_stop) in zip(model.owner_free_slices, target_slices):
            if m_stop - m_start != t_stop - t_start:
                raise ValueError("Target coils free-DOF layout does not match JaxCoilModel.")
            remapped[t_start:t_stop] = host_free[m_start:m_stop]
        if remapped.size > 0:
            for opt, (start, stop) in root.dof_indices.items():
                if stop > start:
                    opt.local_x = remapped[start:stop]
    finally:
        _detach_temp_root(root)

    return coils_list
