"""Hardware keep-out and vessel-wall proxy constraints for the coil examples.

The keep-out is measured on the swept rectangular channel envelope of each
coil centreline against either a fixed point cloud or one or more signed
distance grids exported from CAD. Both are **proxy clearances**: only an
external CAD check certifies hardware clearance, so every reported value is
labelled PROXY.

Each backend has exactly one private function that returns the per-group
minimum proxy distance over the sampled channel stations. The ALM row's hard
and dual-update values, the clearance reports and the results fields all read
that function; the smooth gradient path is built on the same station samples.
The row is always a hard ALM constraint when a backend is loaded.

The channel frame follows the donor sweep: at each centreline station the
width axis is the binormal and the depth axis the normal of the torus through
the live winding major radius. Distances are signed, so a finite coil inside
a keep-out body scores a positive row value and remains a valid trial.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import io
import itertools
import json
import math
import os
from bisect import bisect_right
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Final, Protocol

import jax.numpy as jnp
import numpy as np
from jax import grad
from jax.scipy.special import logsumexp
from scipy import ndimage
from scipy.spatial import cKDTree

import constraint_table
import schema
from simsopt._core import Optimizable
from simsopt._core.derivative import Derivative, derivative_dec
from simsopt.geo.curve import Curve
from simsopt.geo.jit import jit

_POSITIVE_MIN: Final[float] = 1e-12
_POSITIVE_MAX: Final[float] = 1e6
_LENGTH_SCALE_M: Final[float] = 1.0
_EVIDENCE_STATUSES: Final[frozenset[str]] = frozenset(
    {"UNVALIDATED", "EMPIRICAL_REQUIRES_CANDIDATE_CHECK"}
)
_PAD_COORDINATE: Final[float] = 1.0e3
_MIN_POINT_BUCKET: Final[int] = 64
_REACH_ROUNDING_SLACK_M: Final[float] = 1.0e-9
_OUT_OF_REACH_SHORTFALL: Final[float] = -1.0
_DIAGNOSTIC_BLOCK_ROWS: Final[int] = 8192
_MIN_STATION_BUCKET: Final[int] = 8
_SDF_BLOCK_STRIDE: Final[int] = 8
_VESSEL_EDGE_INTERVALS: Final[int] = 16
_OPTIMIZER_SAFE_SDF_SIGN_METHODS: Final[frozenset[str]] = frozenset(
    {
        "analytic_signed_distance",
        "component_union_watertight_contains_trimesh_nearest",
        "component_union_watertight_pseudonormal_libigl",
        "watertight_contains_trimesh_nearest",
        "watertight_pseudonormal_libigl",
        "axisymmetric_polyline_csg_slab_union_analytic",
        "generalized_winding_number_libigl",
    }
)
_SPARSE_STORAGE_KIND: Final[str] = "sparse_narrow_band_shell"
_SPARSE_STORAGE_LAYOUT: Final[str] = "per_group_sparse_narrow_band_shell_v1"
_SDF_BUDGET_KEYS: Final[tuple[str, ...]] = (
    "e_sweep_sample_m",
    "e_grid_m",
    "e_sign_m",
    "e_mesh_m",
    "e_oracle_mapping_m",
)


class KeepoutTerm(Protocol):
    """The slice of a keep-out term the drivers consume.

    ``J`` is the donor's soft penalty: a nonnegative weighted sum of squared
    normalized shortfalls, exactly 0 with a zero gradient when every sampled
    point or station clears its margin; ``dJ`` is its gradient. ``alm_row``
    returns ``(J, dJ, hard, dual_update)`` for the ALM row, where ``J`` is the
    smooth signed row value (feasible when <= 0), ``hard >= dual_update``, and
    both are built from the measured proxy minima.
    """

    def J(self) -> float: ...

    def dJ(self) -> np.ndarray: ...

    def alm_row(self) -> tuple[float, np.ndarray, float, float]: ...

    def row_values(self) -> tuple[float, float]: ...

    def hard_row_value(self) -> float: ...

    def proxy_min_clearance_m(self) -> float: ...

    def per_group_proxy_min_clearance_m(self) -> Mapping[str, float]: ...


def _checked_real(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a real number; got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite; got {value!r}")
    return number


def _checked_positive(name: str, value: object) -> float:
    number = _checked_real(name, value)
    if not _POSITIVE_MIN <= number <= _POSITIVE_MAX:
        raise ValueError(f"{name} must lie in [1e-12, 1e6]; got {value!r}")
    return number


def _checked_weight(name: str, value: object) -> float:
    number = _checked_real(name, value)
    if number < 0.0:
        raise ValueError(f"{name} must be >= 0; got {value!r}")
    return number


def _checked_path(name: str, value: object) -> Path | None:
    if value is None:
        return None
    if not isinstance(value, (str, os.PathLike)):
        raise ValueError(f"{name} must be a path; got {value!r}")
    path = Path(value)
    if not path.is_file():
        raise ValueError(f"{name} must name an existing regular file; got {str(value)!r}")
    return path


def _checked_sha256(name: str, value: object) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(
        char not in "0123456789abcdef" for char in value
    ):
        raise ValueError(f"{name} must be 64 lowercase hexadecimal characters; got {value!r}")
    return value


def _checked_curve_sequence(curves: object) -> tuple[Curve, ...]:
    if isinstance(curves, (str, bytes, Mapping)) or not isinstance(curves, Sequence):
        raise ValueError(f"curves must be a non-empty sequence of Curve; got {curves!r}")
    curve_tuple = tuple(curves)
    if not curve_tuple:
        raise ValueError("curves must not be empty")
    for index, curve in enumerate(curve_tuple):
        if not isinstance(curve, Curve):
            raise ValueError(f"curves[{index}] must be a Curve; got {type(curve).__name__}")
        gamma = np.asarray(curve.gamma(), dtype=np.float64)
        if gamma.ndim != 2 or gamma.shape[1] != 3 or gamma.shape[0] < 1:
            raise ValueError(f"curves[{index}].gamma() must have shape (N, 3) with N >= 1")
        if not np.isfinite(gamma).all():
            raise ValueError(f"curves[{index}].gamma() must be finite")
    return curve_tuple


def _checked_agreements(
    agreements: Mapping[str, schema.ExportAgreement],
) -> Mapping[str, schema.ExportAgreement]:
    if not isinstance(agreements, Mapping):
        raise ValueError("agreements must be a mapping keyed by export sha256")
    checked: dict[str, schema.ExportAgreement] = {}
    for key, agreement in agreements.items():
        digest = _checked_sha256("agreement key", key)
        if not isinstance(agreement, schema.ExportAgreement):
            raise ValueError(f"agreements[{digest}] must be an ExportAgreement")
        checked[digest] = agreement
    return MappingProxyType(checked)


@dataclasses.dataclass(frozen=True)
class _ClearanceContract:
    """Metre-valued required gap, one-sided optimism and normalization scale."""

    required_gap_m: float
    optimism_allowance_m: float = 0.0
    length_scale_m: float = _LENGTH_SCALE_M
    evidence_status: str = "UNVALIDATED"

    def __post_init__(self) -> None:
        object.__setattr__(self, "required_gap_m", _checked_positive("required_gap_m", self.required_gap_m))
        optimism = _checked_real("optimism_allowance_m", self.optimism_allowance_m)
        if optimism < 0.0:
            raise ValueError(f"optimism_allowance_m must be >= 0; got {self.optimism_allowance_m!r}")
        object.__setattr__(self, "optimism_allowance_m", optimism)
        object.__setattr__(self, "length_scale_m", _checked_positive("length_scale_m", self.length_scale_m))
        if self.evidence_status not in _EVIDENCE_STATUSES:
            raise ValueError(f"unsupported evidence_status {self.evidence_status!r}")

    @property
    def effective_margin_m(self) -> float:
        return self.required_gap_m + self.optimism_allowance_m


def _master_cws_surf(curves: Sequence[Curve]) -> object | None:
    for curve in curves:
        source = curve
        seen: set[int] = set()
        while source is not None and id(source) not in seen:
            seen.add(id(source))
            surf = getattr(source, "surf", None)
            if surf is not None and hasattr(surf, "get_rc"):
                return surf
            source = getattr(source, "curve", None)
    return None


def _winding_r0_frame_derivative(master_surf: object, frame_partial: float) -> Derivative:
    names = list(master_surf.local_full_dof_names)
    if "rc(0,0)" not in names:
        raise ValueError("winding surface has no rc(0,0) DOF")
    seed = np.zeros(len(names))
    seed[names.index("rc(0,0)")] = float(frame_partial)
    return Derivative({master_surf: seed})


def _realized_cws_winding_radii(curves: Sequence[Curve]) -> tuple[float, float] | None:
    surf = _master_cws_surf(curves)
    if surf is None:
        return None
    return float(surf.get_rc(0, 0)), float(surf.get_rc(1, 0))


def winding_r0_frame_derivative(
    curves: Sequence[Curve], frame_partial: float
) -> Derivative | None:
    """Explicit ``rc(0,0)`` winding-surface derivative for a moving poloidal frame."""
    master_surf = _master_cws_surf(curves)
    if master_surf is None:
        return None
    return _winding_r0_frame_derivative(master_surf, frame_partial)


def live_winding_r0(curves: Sequence[Curve], fallback: float) -> float:
    """Live winding major radius ``surf.get_rc(0, 0)``, else ``fallback``.

    ``curves`` is a symmetry-expanded family or a single master curve. The first
    curve exposing a ``CurveCWSFourierCPP`` winding surface is the master; a
    non-CWS lineage has none and keeps the constructor's frozen fallback.
    """
    fallback_value = _checked_real("fallback", fallback)
    surf = _master_cws_surf(curves)
    return float(surf.get_rc(0, 0)) if surf is not None else fallback_value


def _assemble_gradient(
    curves: Sequence[Curve],
    gamma_partials: Sequence[np.ndarray],
    frame_partial: float,
) -> Derivative:
    total = sum(
        (
            curve.dgamma_by_dcoeff_vjp(np.asarray(partial))
            for curve, partial in zip(curves, gamma_partials)
        ),
        Derivative({}),
    )
    master_surf = _master_cws_surf(curves)
    if master_surf is not None and not master_surf.is_fixed("rc(0,0)"):
        total = total + _winding_r0_frame_derivative(master_surf, frame_partial)
    return total


def _normalize(vectors: jnp.ndarray) -> jnp.ndarray:
    return vectors / jnp.linalg.norm(vectors, axis=-1, keepdims=True).clip(1e-30)


def _normalize_numpy(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.clip(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-30, None)


def _bracket_frame(gammac: jnp.ndarray, winding_r0: float):
    """Per-quadpoint U-channel frame ``(tangent, tangential, radial, half_seg)``.

    ``tangential`` is the channel width (binormal) direction, ``radial`` the
    depth (normal) direction away from the winding major axis, and ``half_seg``
    half the local along-sweep span so adjacent station slabs tile.
    """
    nxt = jnp.roll(gammac, -1, axis=0)
    prv = jnp.roll(gammac, 1, axis=0)
    tangent = _normalize(nxt - prv)
    phi = jnp.arctan2(gammac[:, 1], gammac[:, 0])
    axis = jnp.stack(
        [winding_r0 * jnp.cos(phi), winding_r0 * jnp.sin(phi), jnp.zeros_like(phi)], axis=1
    )
    radial0 = _normalize(gammac - axis)
    tangential = _normalize(jnp.cross(tangent, radial0))
    radial = _normalize(jnp.cross(tangential, tangent))
    half_seg = 0.25 * jnp.linalg.norm(nxt - prv, axis=1)
    return tangent, tangential, radial, half_seg


def _bracket_frame_numpy(
    gammac: np.ndarray, winding_r0: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """NumPy float64 equivalent of :func:`_bracket_frame` without JAX dispatch."""
    g = np.asarray(gammac, dtype=np.float64)
    nxt = np.roll(g, -1, axis=0)
    prv = np.roll(g, 1, axis=0)
    diff = nxt - prv
    diff_norm = np.linalg.norm(diff, axis=1)
    tangent = diff / np.clip(diff_norm[:, None], 1e-30, None)
    phi = np.arctan2(g[:, 1], g[:, 0])
    axis = np.column_stack(
        (winding_r0 * np.cos(phi), winding_r0 * np.sin(phi), np.zeros_like(phi))
    )
    radial0 = _normalize_numpy(g - axis)
    tangential = _normalize_numpy(np.cross(tangent, radial0))
    radial = _normalize_numpy(np.cross(tangential, tangent))
    half_seg = 0.25 * diff_norm
    return tangent, tangential, radial, half_seg


def _swept_station_points_numpy(
    gammac: np.ndarray,
    frame: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    stations: np.ndarray,
    coefficients: np.ndarray,
    half_w: float,
    half_d: float,
) -> np.ndarray:
    """NumPy float64 swept-channel sample points for selected stations."""
    tangent, tangential, radial, half_seg = frame
    sweep = coefficients[None, :, 0, None]
    width = coefficients[None, :, 1, None]
    depth = coefficients[None, :, 2, None]
    return (
        gammac[stations, None, :]
        + sweep * half_seg[stations, None, None] * tangent[stations, None, :]
        + width * half_w * tangential[stations, None, :]
        + depth * half_d * radial[stations, None, :]
    )


def _bracket_corners(
    gammac: jnp.ndarray, half_w: float, half_d: float, winding_r0: float
) -> jnp.ndarray:
    tangent, tangential, radial, half_seg = _bracket_frame(gammac, winding_r0)
    corners = []
    for sweep_sign in (-1.0, 1.0):
        for width_sign in (-1.0, 1.0):
            for depth_sign in (-1.0, 1.0):
                corners.append(
                    gammac
                    + sweep_sign * half_seg[:, None] * tangent
                    + width_sign * half_w * tangential
                    + depth_sign * half_d * radial
                )
    return jnp.concatenate(corners, axis=0)


def _swept_station_points(
    gammac: jnp.ndarray,
    winding_r0: float,
    stations: jnp.ndarray,
    coefficients: jnp.ndarray,
    half_w: float,
    half_d: float,
) -> jnp.ndarray:
    tangent, tangential, radial, half_seg = _bracket_frame(gammac, winding_r0)
    sweep = coefficients[None, :, 0, None]
    width = coefficients[None, :, 1, None]
    depth = coefficients[None, :, 2, None]
    return (
        gammac[stations, None, :]
        + sweep * half_seg[stations, None, None] * tangent[stations, None, :]
        + width * half_w * tangential[stations, None, :]
        + depth * half_d * radial[stations, None, :]
    )


def _swept_channel_surface_points(
    gammac: jnp.ndarray, half_w: float, half_d: float, winding_r0: float, coefficients: jnp.ndarray
) -> jnp.ndarray:
    stations = jnp.arange(gammac.shape[0])
    return _swept_station_points(
        gammac, winding_r0, stations, coefficients, half_w, half_d
    ).reshape((-1, 3))


def _swept_surface_sample_counts(
    covering_radius_m: float, half_w: float, half_d: float, half_seg_max: float
) -> tuple[int, int, int]:
    """Sample counts whose surface covering radius is at most the given one.

    The sweep, width and depth intervals are even and set from a spacing of
    ``sqrt(2)`` times the covering radius, so every surface sample lies within
    the covering radius of the true surface.
    """
    covering = _checked_positive("covering_radius_m", covering_radius_m)
    width = _checked_positive("half_w", half_w)
    depth = _checked_positive("half_d", half_d)
    half_seg = _checked_real("half_seg_max", half_seg_max)
    if half_seg < 0.0 or not math.isfinite(half_seg):
        raise ValueError(f"half_seg_max must be finite and >= 0; got {half_seg_max!r}")
    spacing = np.sqrt(2.0) * covering
    return tuple(
        2 * max(1, int(np.ceil(float(half_extent) / spacing)))
        for half_extent in (half_seg, width, depth)
    )


def _swept_surface_sample_coefficients(
    sweep_intervals: int, width_intervals: int, depth_intervals: int
) -> jnp.ndarray:
    width = np.linspace(-1.0, 1.0, width_intervals + 1)
    depth = np.linspace(-1.0, 1.0, depth_intervals + 1)
    ones = np.ones(depth_intervals - 1)
    section = np.concatenate(
        [
            np.stack([width, -np.ones_like(width)], axis=1),
            np.stack([ones, depth[1:-1]], axis=1),
            np.stack([width[::-1], np.ones_like(width)], axis=1),
            np.stack([-ones, depth[-2:0:-1]], axis=1),
            np.zeros((1, 2)),
        ]
    )
    coefficients = np.concatenate(
        [
            np.column_stack([np.full(len(section), s), section])
            for s in np.linspace(-1.0, 1.0, sweep_intervals + 1)
        ]
    )
    coefficients.setflags(write=False)
    return jnp.asarray(coefficients, dtype=jnp.float64)


def _hinge_sq(x: jnp.ndarray, target: float) -> jnp.ndarray:
    return jnp.maximum(target - x, 0.0) ** 2


def _weighted_mean(terms: jnp.ndarray, weights: jnp.ndarray | None) -> jnp.ndarray:
    if weights is None:
        return jnp.mean(terms)
    return jnp.sum(weights * terms) / jnp.sum(weights)


def _raised_cosine_arc_weight(signal: np.ndarray, leg_weight: float, uturn_weight: float) -> np.ndarray:
    signal = np.asarray(signal, dtype=np.float64)
    lo, hi = float(signal.min()), float(signal.max())
    span = hi - lo
    if span <= 1.0e-12 * max(abs(hi), 1.0):
        return np.full_like(signal, leg_weight)
    fraction = (signal - lo) / span
    return leg_weight + (uturn_weight - leg_weight) * (0.5 - 0.5 * np.cos(np.pi * fraction))


def _curvature_arc_weight(kappa: np.ndarray, leg_weight: float, uturn_weight: float) -> np.ndarray:
    kappa = np.asarray(kappa, dtype=np.float64)
    lo, hi = float(kappa.min()), float(kappa.max())
    span = hi - lo
    if span <= 1.0e-9 * max(hi, 1.0):
        return np.full_like(kappa, leg_weight)
    return leg_weight + (uturn_weight - leg_weight) * ((kappa - lo) / span)


@dataclasses.dataclass(frozen=True)
class _PointCloudGroupIndex:
    """Ordered cloud labels and exclusive cumulative point ends."""

    labels: tuple[str, ...]
    ends: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.labels or len(self.labels) != len(self.ends):
            raise ValueError("cloud group labels and ends must have the same nonzero length")
        if len(set(self.labels)) != len(self.labels):
            raise ValueError("cloud group labels must be unique")
        if any(type(end) is not int or end < 0 for end in self.ends):
            raise ValueError("cloud group ends must be nonnegative integers")
        if any(left >= right for left, right in zip((0, *self.ends[:-1]), self.ends)):
            raise ValueError("cloud groups must be non-empty and ends must increase")

    def group_for_point(self, point_index: int) -> str:
        return self.labels[bisect_right(self.ends, point_index)]

    @property
    def starts(self) -> tuple[int, ...]:
        return (0, *self.ends[:-1])


@dataclasses.dataclass(frozen=True)
class _PointCloudData:
    points: np.ndarray
    point_weight: float
    group_index: _PointCloudGroupIndex


@dataclasses.dataclass(frozen=True)
class _HardwareSdfPatch:
    label: str
    grid: np.ndarray
    origin_m: np.ndarray
    spacing_m: float
    narrow_band_m: float
    effective_margin_m: float
    sign_method: str
    fill_value_m: float | None = None
    interior_fill_cell_count: int = 0


@dataclasses.dataclass(frozen=True)
class _HardwareSdfGroup:
    label: str
    grid: np.ndarray
    origin_m: np.ndarray
    spacing_m: float
    narrow_band_m: float
    effective_margin_m: float
    sign_method: str
    patches: tuple[_HardwareSdfPatch, ...] = ()
    fill_value_m: float | None = None
    interior_fill_cell_count: int = 0


@dataclasses.dataclass(frozen=True)
class _HardwareSdfData:
    manifest_sha256: str
    data_sha256: str
    groups: tuple[_HardwareSdfGroup, ...]
    safety_margin_m: float
    error_budget_m: Mapping[str, float]
    documented_gate_only: Mapping[str, object]
    covered_by_other_in_loop: Mapping[str, object]
    required_clearance_m: float | None = None
    clearance_policy: str = "validated"
    optimism_allowance_m: Mapping[str, float] = dataclasses.field(
        default_factory=lambda: MappingProxyType({})
    )
    evidence_status: str = "UNVALIDATED"

    @property
    def group_labels(self) -> tuple[str, ...]:
        return tuple(group.label for group in self.groups)

    @property
    def group_margins_m(self) -> Mapping[str, float]:
        return MappingProxyType({group.label: group.effective_margin_m for group in self.groups})


def _half_seg_max_numpy(gamma: np.ndarray) -> float:
    g = np.asarray(gamma, dtype=np.float64)
    return float(0.25 * np.max(np.linalg.norm(np.roll(g, -1, axis=0) - np.roll(g, 1, axis=0), axis=1)))


def _cloud_row_indices_within_reach(
    cloud_tree: cKDTree,
    gamma: np.ndarray,
    half_seg_max: float,
    half_w: float,
    half_d: float,
    clearance: float,
    *,
    group_bbox: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    radius = _keepout_reach(half_seg_max, half_w, half_d, clearance) + _REACH_ROUNDING_SLACK_M
    query_points = gamma
    if group_bbox is not None:
        bbox_min, bbox_max = group_bbox
        clamped = np.clip(gamma, bbox_min, bbox_max)
        delta = gamma - clamped
        dist_sq = np.einsum("ij,ij->i", delta, delta)
        active = dist_sq <= radius * radius
        if not np.any(active):
            return np.empty(0, dtype=np.intp)
        query_points = gamma[active]
    hits = cloud_tree.query_ball_point(query_points, radius)
    return np.unique(np.fromiter(itertools.chain.from_iterable(hits), dtype=np.intp))


def _cloud_points_within_reach(
    cloud: np.ndarray,
    cloud_tree: cKDTree,
    gamma: np.ndarray,
    winding_r0: float,
    half_w: float,
    half_d: float,
    clearance: float,
    *,
    half_seg_max: float | None = None,
    group_bbox: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[jnp.ndarray | None, int]:
    seg_max = _half_seg_max_numpy(gamma) if half_seg_max is None else float(half_seg_max)
    rows = _cloud_row_indices_within_reach(
        cloud_tree, gamma, seg_max, half_w, half_d, clearance, group_bbox=group_bbox
    )
    if rows.size == 0:
        return None, 0
    bucket = max(_MIN_POINT_BUCKET, 1 << (int(rows.size) - 1).bit_length())
    padded = np.full((bucket, 3), _PAD_COORDINATE)
    padded[: rows.size] = cloud[rows]
    return jnp.asarray(padded, dtype=jnp.float64), int(rows.size)


def _keepout_overhang_bound(depth: float, margin: float) -> float:
    if depth <= 0.0 or margin <= -depth:
        return 0.0
    lower, upper = 0.0, max(0.0, margin) + depth
    for _ in range(60):
        middle = 0.5 * (lower + upper)
        value = middle - depth * depth / np.sqrt(depth * depth + middle * middle)
        if value < margin:
            lower = middle
        else:
            upper = middle
    return float(upper)


def _keepout_reach(half_seg_max: float, half_w: float, half_d: float, margin: float) -> float:
    corner_reach = np.hypot(half_w, half_d)
    exterior = np.hypot(half_seg_max, corner_reach) + margin
    depth = min(float(half_w), float(half_d))
    overhang = _keepout_overhang_bound(depth, float(margin))
    interior = np.hypot(half_seg_max + overhang, corner_reach)
    return float(max(exterior, interior))


def _hardware_signed_distances(
    gammac: jnp.ndarray, points: jnp.ndarray, half_w: float, half_d: float, winding_r0: float
) -> jnp.ndarray:
    """Signed distances from points to every station's swept rectangular box, m."""
    tangent, tangential, radial, half_seg = _bracket_frame(gammac, winding_r0)
    d = points[None, :, :] - gammac[:, None, :]
    a = jnp.abs(jnp.sum(d * tangent[:, None, :], axis=2))
    b = jnp.abs(jnp.sum(d * tangential[:, None, :], axis=2))
    c = jnp.abs(jnp.sum(d * radial[:, None, :], axis=2))
    qa = a - half_seg[:, None]
    qb = b - half_w
    qc = c - half_d
    da = jnp.maximum(qa, 0.0)
    db = jnp.maximum(qb, 0.0)
    dc = jnp.maximum(qc, 0.0)
    box_sq = da**2 + db**2 + dc**2
    safe = jnp.where(box_sq > 0.0, box_sq, 1.0)
    exterior = jnp.where(box_sq > 0.0, jnp.sqrt(safe), 0.0)
    lateral_depth = jnp.maximum(-jnp.maximum(qb, qc), 0.0)
    denom_sq = jnp.where(lateral_depth > 0.0, lateral_depth**2 + da**2, 1.0)
    smooth_interior = -jnp.where(
        lateral_depth > 0.0, (lateral_depth**2) / jnp.sqrt(denom_sq), 0.0
    )
    interior = jnp.where(da == 0.0, jnp.minimum(jnp.maximum(qb, qc), 0.0), smooth_interior)
    return exterior + interior


def _point_clearance_residuals(
    gamma: jnp.ndarray,
    winding_r0: float,
    points: jnp.ndarray,
    half_w: float,
    half_d: float,
    margin: float,
    length_scale: float,
    valid_count: int,
) -> jnp.ndarray:
    # Keep each station-point pair in the smooth maximum. A nearest-station
    # reduction would make the gradient jump where two boxes compete and
    # count fewer terms than the screened pairs in _part_values.
    signed = _hardware_signed_distances(gamma, points, half_w, half_d, winding_r0)
    raw = (margin - signed) / length_scale
    clamped = jnp.maximum(raw, -1.0)
    valid = jnp.arange(points.shape[0])[None, :] < valid_count
    return jnp.where(valid, clamped, -jnp.inf)


def _point_part_value(
    gamma: jnp.ndarray,
    winding_r0: float,
    points: jnp.ndarray,
    half_w: float,
    half_d: float,
    margin: float,
    length_scale: float,
    temperature: float,
    valid_count: int,
) -> jnp.ndarray:
    residuals = _point_clearance_residuals(
        gamma, winding_r0, points, half_w, half_d, margin, length_scale, valid_count
    )
    return temperature * logsumexp(residuals / temperature)


_point_part_value_jax = jit(_point_part_value)
_point_part_grad_jax = jit(grad(_point_part_value_jax, argnums=(0, 1)))


def _point_cloud_penalty(
    gammac: jnp.ndarray,
    winding_r0: float,
    points: jnp.ndarray,
    half_w: float,
    half_d: float,
    margin: float,
    denominator: float,
    point_weight: float,
) -> jnp.ndarray:
    """Donor soft penalty: area-weighted squared shortfall of the cloud.

    Each point contributes ``point_weight * max(margin - d, 0)**2`` where ``d``
    is its signed distance to the nearest station box; the sum is divided by the
    donor denominator (``length_scale**2 * reference_area`` with a contract, the
    legacy ``margin**4`` without one). The value is >= 0 and exactly 0, with a
    zero gradient, when every point clears the margin.
    """
    signed = jnp.min(_hardware_signed_distances(gammac, points, half_w, half_d, winding_r0), axis=0)
    return jnp.sum(point_weight * _hinge_sq(signed, margin)) / denominator


_point_cloud_penalty_jax = jit(_point_cloud_penalty)
_point_cloud_penalty_grad_jax = jit(grad(_point_cloud_penalty_jax, argnums=(0, 1)))



def _point_cloud_signed_distance_numpy(
    gammac: np.ndarray,
    points: np.ndarray,
    half_w: float,
    half_d: float,
    winding_r0: float,
    *,
    frame: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    tangent, tangential, radial, half_seg = (
        _bracket_frame_numpy(gammac, winding_r0) if frame is None else frame
    )
    dx = points[None, :, 0] - gammac[:, None, 0]
    dy = points[None, :, 1] - gammac[:, None, 1]
    dz = points[None, :, 2] - gammac[:, None, 2]
    a = np.abs((dx * tangent[:, 0, None] + dy * tangent[:, 1, None]) + dz * tangent[:, 2, None])
    b = np.abs(
        (dx * tangential[:, 0, None] + dy * tangential[:, 1, None]) + dz * tangential[:, 2, None]
    )
    c = np.abs((dx * radial[:, 0, None] + dy * radial[:, 1, None]) + dz * radial[:, 2, None])
    qb = b - half_w
    qc = c - half_d
    da = np.maximum(a - half_seg[:, None], 0.0)
    db = np.maximum(qb, 0.0)
    dc = np.maximum(qc, 0.0)
    distances = np.sqrt(da**2 + db**2 + dc**2)
    lateral_depth = np.maximum(-np.maximum(qb, qc), 0.0)
    denom_sq = np.where(lateral_depth > 0.0, lateral_depth**2 + da**2, 1.0)
    smooth_interior = -np.where(
        lateral_depth > 0.0, (lateral_depth**2) / np.sqrt(denom_sq), 0.0
    )
    return distances + np.where(
        da == 0.0, np.minimum(np.maximum(qb, qc), 0.0), smooth_interior
    )


def _point_cloud_minimum_over_points(
    gammac: np.ndarray,
    points: np.ndarray,
    half_w: float,
    half_d: float,
    winding_r0: float,
    *,
    frame: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> float:
    """Exact minimum NumPy signed distance from ``points`` to one curve, m.

    The points are evaluated in the donor's diagnostic block rows so a large
    in-reach set never materializes a full station-by-point matrix.
    """
    best = np.inf
    resolved_frame = _bracket_frame_numpy(gammac, winding_r0) if frame is None else frame
    for start in range(0, points.shape[0], _DIAGNOSTIC_BLOCK_ROWS):
        block = points[start : start + _DIAGNOSTIC_BLOCK_ROWS]
        distances = _point_cloud_signed_distance_numpy(
            gammac, block, half_w, half_d, winding_r0, frame=resolved_frame
        )
        best = min(best, float(np.min(distances)))
    return best


def _point_cloud_shortest_distances(
    curves: Sequence[Curve],
    winding_r0: float,
    cloud: np.ndarray,
    group_index: _PointCloudGroupIndex,
    half_w: float,
    half_d: float,
    margins: Sequence[float],
    length_scale_m: float,
    group_trees: Sequence[cKDTree],
    *,
    group_bboxes: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
) -> np.ndarray:
    """Per-group exact minimum signed cloud-to-channel distance over every station, m.

    Since a point at signed distance ``<= margin_g + L`` from some station lies
    inside :func:`_keepout_reach` of that station, the in-reach candidates are
    evaluated first; their minimum is exact whenever it is at or below
    ``margin_g + L``. Otherwise each station's nearest group point bounds the
    group minimum from above, and every point at or below that bound is again
    within reach, so evaluating that set gives the exact minimum. Cost therefore
    scales with the points near the coils, not with the cloud size; the callers'
    cached KD trees keep tree construction out of the evaluation path, and the
    same NumPy kernel makes every result equal a full scan bit for bit. Groups
    follow ``group_index.labels`` order.
    """
    labels = len(group_index.labels)
    if len(margins) != labels or len(group_trees) != labels:
        raise ValueError("margins and group_trees must hold one value per cloud group")
    curve_data = []
    for curve in curves:
        gammac = np.asarray(curve.gamma(), dtype=np.float64)
        frame = _bracket_frame_numpy(gammac, winding_r0)
        curve_data.append((gammac, frame, float(frame[3].max())))
    minima = np.full(labels, np.inf)
    for group, (start, end) in enumerate(zip(group_index.starts, group_index.ends)):
        group_cloud = cloud[start:end]
        tree = group_trees[group]
        bbox = None if group_bboxes is None else group_bboxes[group]
        clearance = float(margins[group]) + length_scale_m
        in_reach_min = np.inf
        in_reach_found = False
        for gammac, frame, half_seg_max in curve_data:
            rows = _cloud_row_indices_within_reach(
                tree, gammac, half_seg_max, half_w, half_d, clearance, group_bbox=bbox
            )
            if rows.size == 0:
                continue
            in_reach_found = True
            in_reach_min = min(
                in_reach_min,
                _point_cloud_minimum_over_points(
                    gammac,
                    np.asarray(group_cloud[rows], dtype=np.float64),
                    half_w,
                    half_d,
                    winding_r0,
                    frame=frame,
                ),
            )
        if in_reach_found and in_reach_min <= clearance:
            minima[group] = in_reach_min
            continue
        exact = in_reach_min
        upper = np.inf
        nearest_dists = []
        for gammac, frame, _half_seg_max in curve_data:
            dists, nearest = tree.query(gammac, k=1)
            nearest_dists.append(np.asarray(dists, dtype=np.float64))
            upper = min(
                upper,
                _point_cloud_minimum_over_points(
                    gammac,
                    np.asarray(group_cloud[nearest], dtype=np.float64),
                    half_w,
                    half_d,
                    winding_r0,
                    frame=frame,
                ),
            )
        for (gammac, frame, half_seg_max), dists in zip(curve_data, nearest_dists):
            radius = _keepout_reach(half_seg_max, half_w, half_d, upper) + _REACH_ROUNDING_SLACK_M
            active = dists <= radius
            if not np.any(active):
                continue
            hits = tree.query_ball_point(gammac[active], radius)
            rows = np.unique(np.fromiter(itertools.chain.from_iterable(hits), dtype=np.intp))
            if rows.size == 0:
                continue
            exact = min(
                exact,
                _point_cloud_minimum_over_points(
                    gammac,
                    np.asarray(group_cloud[rows], dtype=np.float64),
                    half_w,
                    half_d,
                    winding_r0,
                    frame=frame,
                ),
            )
        minima[group] = exact
    return minima



def _read_json_bytes(path: Path, label: str) -> tuple[dict[str, object], bytes]:
    if not path.is_file():
        raise ValueError(f"{label} must name an existing regular file; got {str(path)!r}")
    raw = path.read_bytes()
    try:
        content = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} must be valid UTF-8 JSON; got {str(path)!r}") from exc
    if not isinstance(content, dict):
        raise ValueError(f"{label} must hold a JSON object")
    return content, raw


def _json_mapping(name: str, value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    return value


def _json_sequence(name: str, value: object) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a JSON array")
    return value


def _json_positive(name: str, value: object) -> float:
    return _checked_positive(name, value)


def _read_point_cloud_export(
    path: Path, glb_path: Path | None
) -> tuple[_PointCloudData, str, schema.GlbBinding, float]:
    content, raw = _read_json_bytes(path, "keep-out point-cloud path")
    if content.get("schema_version") != 1 or isinstance(content.get("schema_version"), bool):
        raise ValueError(f"unsupported keepout schema_version {content.get('schema_version')!r}")
    if content.get("frame") != "machine_metres_zup" or content.get("units") != "m":
        raise ValueError(
            f"keepout frame/units mismatch: {content.get('frame')!r}/{content.get('units')!r}"
        )
    provenance = content.get("provenance", {})
    if not isinstance(provenance, dict):
        raise ValueError("keepout provenance must be a JSON object")
    recorded_glb = provenance.get("glb_sha256")
    if recorded_glb is not None:
        recorded_glb = _checked_sha256("provenance.glb_sha256", recorded_glb)
    binding = schema.verify_glb_binding(recorded_glb, glb_path)
    spacing = _json_positive("spacing_m", content.get("spacing_m"))
    recorded = _json_positive("recommended_min_distance_m", content.get("recommended_min_distance_m"))
    group_specs = _json_sequence("groups", content.get("groups"))
    if not group_specs:
        raise ValueError("keepout export must contain at least one group")
    labels: list[str] = []
    point_blocks: list[np.ndarray] = []
    ends: list[int] = []
    total = 0
    for index, group in enumerate(group_specs):
        group_map = _json_mapping(f"groups[{index}]", group)
        label = group_map.get("label")
        if not isinstance(label, str) or not label:
            raise ValueError(f"groups[{index}].label must be a non-empty string; got {label!r}")
        if label in labels:
            raise ValueError(f"duplicate keep-out group label {label!r}")
        raw_points = np.asarray(group_map.get("points"))
        if raw_points.dtype.kind not in "fiu":
            raise ValueError(f"groups[{label!r}].points must be a real array")
        points = np.asarray(group_map.get("points"), dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] < 1:
            raise ValueError(f"groups[{label!r}].points must have shape (N, 3) with N >= 1")
        if not np.isfinite(points).all():
            raise ValueError(f"groups[{label!r}].points must be finite")
        labels.append(label)
        point_blocks.append(np.ascontiguousarray(points))
        total += points.shape[0]
        ends.append(total)
    cloud = np.concatenate(point_blocks, axis=0)
    cloud.setflags(write=False)
    group_index = _PointCloudGroupIndex(tuple(labels), tuple(ends))
    data = _PointCloudData(points=cloud, point_weight=spacing * spacing, group_index=group_index)
    return data, hashlib.sha256(raw).hexdigest(), binding, recorded


def _parse_sdf_shape(shape: object, owner: str) -> tuple[int, int, int]:
    if shape is None:
        raise ValueError(f"SDF {owner} sparse layout requires shape")
    values = tuple(shape) if isinstance(shape, (list, tuple)) else ()
    if len(values) != 3:
        raise ValueError(f"SDF {owner} shape must have three dimensions, got {shape!r}")
    parsed = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"SDF {owner} shape values must be integer, got {shape!r}")
        parsed.append(int(value))
    if min(parsed) < 2:
        raise ValueError(f"SDF {owner} must be a 3-D grid with every dimension >= 2")
    return tuple(parsed)


def _sparse_ints(spec: Mapping[str, object], owner: str) -> tuple[int, str, str]:
    count = spec.get("stored_cell_count")
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)):
        raise ValueError(f"SDF {owner} sparse layout requires integer stored_cell_count")
    if int(count) < 0:
        raise ValueError(f"SDF {owner} stored_cell_count must be >= 0")
    indices_key = spec.get("sparse_indices_key", "")
    values_key = spec.get("sparse_values_key", "")
    if not isinstance(indices_key, str) or not isinstance(values_key, str) or not indices_key or not values_key:
        raise ValueError(f"SDF {owner} sparse layout requires sparse_indices_key and sparse_values_key")
    return int(count), indices_key, values_key


def _unstored_component_labels_touching(
    labels: np.ndarray, unstored: np.ndarray, stored_seed: np.ndarray
) -> set[int]:
    touching = ndimage.binary_dilation(stored_seed) & unstored
    found = np.unique(labels[touching])
    return set(found[found > 0].tolist())


def _refuse_mis_signed_band(*, reason: str, cells: np.ndarray, origin: np.ndarray, spacing: float, owner: str) -> None:
    xyz = np.asarray(origin, dtype=np.float64) + spacing * np.argwhere(cells)
    radius = np.hypot(xyz[:, 0], xyz[:, 1])
    raise ValueError(
        f"SDF {owner} stored band contradicts its own sign: {reason}. "
        f"The {int(cells.sum())} stored cells involved span "
        f"R {radius.min():.3f}..{radius.max():.3f} m, "
        f"Z {xyz[:, 2].min():.3f}..{xyz[:, 2].max():.3f} m. Re-export this "
        "group with consistent signs, or declare it gate-only."
    )


def _fill_sparse_interior_components(
    grid: np.ndarray,
    stored_mask: np.ndarray,
    narrow_band: float,
    *,
    origin: np.ndarray,
    spacing: float,
    owner: str,
) -> tuple[np.ndarray, int]:
    """Fill enclosed unstored components with the interior band value, in place.

    A stored band whose signs contradict each other is refused. An unstored
    component touching any grid face is never filled: a body clipped by the grid
    keeps the exterior default. Returns the grid and the number of filled cells,
    the per-group census consumers need to audit real exports.
    """
    unstored = ~stored_mask
    labels, component_count = ndimage.label(unstored)
    if component_count == 0:
        return grid, 0
    negative_stored = stored_mask & (grid < 0.0)
    negative_labels = _unstored_component_labels_touching(labels, unstored, negative_stored)
    contradicted = negative_labels & _unstored_component_labels_touching(
        labels, unstored, stored_mask & ~negative_stored
    )
    if contradicted:
        _refuse_mis_signed_band(
            reason=f"{len(contradicted)} unstored component(s) border both negative and non-negative stored cells",
            cells=stored_mask & ndimage.binary_dilation(np.isin(labels, sorted(contradicted))),
            origin=origin,
            spacing=spacing,
            owner=owner,
        )
    faces = (
        (0, slice(None), slice(None)),
        (-1, slice(None), slice(None)),
        (slice(None), 0, slice(None)),
        (slice(None), -1, slice(None)),
        (slice(None), slice(None), 0),
        (slice(None), slice(None), -1),
    )
    boundary_labels = set(
        np.unique(np.concatenate([labels[face].ravel() for face in faces])).tolist()
    )
    band_reaches_a_face = any(stored_mask[face].any() for face in faces)
    inverted_exterior = set() if band_reaches_a_face else negative_labels & boundary_labels
    if inverted_exterior:
        _refuse_mis_signed_band(
            reason=(
                "the deep exterior (the unstored cells on the grid faces) borders only "
                "negative stored cells, so a body was exported wholly inside-out"
            ),
            cells=negative_stored & ndimage.binary_dilation(np.isin(labels, sorted(inverted_exterior))),
            origin=origin,
            spacing=spacing,
            owner=owner,
        )
    interior_labels = negative_labels - boundary_labels
    if interior_labels:
        interior = np.isin(labels, sorted(interior_labels))
        count = int(np.count_nonzero(interior))
        grid[interior] = -narrow_band
        return grid, count
    return grid, 0


def _load_sparse_sdf_grid(
    *,
    payload,
    spec: Mapping[str, object],
    owner: str,
    origin: np.ndarray,
    effective_margin: float,
    spacing: float,
    narrow_band: float,
    storage_kind: str,
    storage_layout: str,
) -> tuple[np.ndarray, float, int]:
    if storage_kind != _SPARSE_STORAGE_KIND or storage_layout != _SPARSE_STORAGE_LAYOUT:
        raise ValueError(f"SDF {owner} sparse layout has unsupported storage kind/layout")
    if spacing >= narrow_band:
        raise ValueError(
            f"SDF {owner} spacing_m must be finer than narrow_band_m so the stored shell "
            f"separates interior from exterior cells ({spacing} >= {narrow_band})"
        )
    shape = _parse_sdf_shape(spec.get("shape"), owner)
    stored_count, indices_key, values_key = _sparse_ints(spec, owner)
    default_value = _json_positive(f"SDF {owner} sparse_default_value_m", spec.get("sparse_default_value_m"))
    if default_value < effective_margin:
        raise ValueError(f"SDF {owner} sparse_default_value_m must be >= effective_margin_m")
    if indices_key not in payload:
        raise ValueError(f"SDF {owner} data payload is missing sparse field {indices_key!r}")
    if values_key not in payload:
        raise ValueError(f"SDF {owner} data payload is missing sparse field {values_key!r}")
    indices = np.asarray(payload[indices_key])
    if indices.ndim != 2 or indices.shape[1] != 3 or not np.issubdtype(indices.dtype, np.integer):
        raise ValueError(f"SDF {owner} sparse_indices must be an integer (N, 3) array")
    indices = np.ascontiguousarray(indices.astype(np.int64, copy=False))
    raw_values = np.asarray(payload[values_key])
    if raw_values.dtype.kind not in "fiu":
        raise ValueError(f"SDF {owner} sparse_values must be a real array")
    values = np.ascontiguousarray(np.asarray(raw_values, dtype=np.float64))
    if values.ndim != 1 or indices.shape[0] != values.shape[0]:
        raise ValueError(f"SDF {owner} sparse index/value length mismatch")
    if stored_count != values.shape[0]:
        raise ValueError(f"SDF {owner} stored_cell_count mismatch")
    if not np.isfinite(values).all():
        raise ValueError(f"SDF {owner} sparse_values must be finite")
    for axis, axis_size in enumerate(shape):
        if np.any(indices[:, axis] < 0) or np.any(indices[:, axis] >= axis_size):
            raise ValueError(f"SDF {owner} sparse_indices axis {axis} exceed shape {shape}")
    flat = np.ravel_multi_index((indices[:, 0], indices[:, 1], indices[:, 2]), shape)
    if np.unique(flat).size != flat.size:
        raise ValueError(f"SDF {owner} sparse_indices contain duplicates")
    exterior_fill = max(default_value, narrow_band)
    grid = np.full(shape, exterior_fill, dtype=np.float64)
    stored_mask = np.zeros(shape, dtype=bool)
    grid[indices[:, 0], indices[:, 1], indices[:, 2]] = values
    stored_mask[indices[:, 0], indices[:, 1], indices[:, 2]] = True
    filled, interior_count = _fill_sparse_interior_components(
        grid, stored_mask, narrow_band, origin=origin, spacing=spacing, owner=owner
    )
    return np.ascontiguousarray(filled), exterior_fill, interior_count


def _load_sdf_grid_spec(
    *,
    payload,
    spec: Mapping[str, object],
    owner: str,
    field_key_default: str,
    top_margin: float,
    top_narrow_band: float,
    minimum_effective_margin: float,
    manifest_storage_kind: object,
    manifest_storage_layout: object,
    sign_method_default: str | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float, float, str, float | None, int]:
    origin = np.asarray(spec.get("origin_m"), dtype=np.float64)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError(f"SDF {owner} origin_m must be a finite length-3 array")
    spacing = _json_positive(f"SDF {owner} spacing_m", spec.get("spacing_m"))
    effective_margin = _json_positive(
        f"SDF {owner} effective_margin_m", spec.get("effective_margin_m", top_margin)
    )
    if effective_margin + 1.0e-12 < minimum_effective_margin:
        raise ValueError(
            f"SDF {owner} effective_margin_m must cover safety_margin_m plus "
            f"error_budget_m.e_total_m ({effective_margin} < {minimum_effective_margin})"
        )
    narrow_band = _json_positive(
        f"SDF {owner} narrow_band_m", spec.get("narrow_band_m", top_narrow_band)
    )
    if narrow_band + 1.0e-12 < effective_margin:
        raise ValueError(
            f"SDF {owner} narrow_band_m must cover effective_margin_m ({narrow_band} < {effective_margin})"
        )
    sign_method = spec.get("sign_method", sign_method_default or "unknown")
    if sign_method not in _OPTIMIZER_SAFE_SDF_SIGN_METHODS:
        raise ValueError(f"SDF {owner} sign_method {sign_method!r} is not optimizer-safe")
    storage_kind = spec.get("storage_kind", manifest_storage_kind or "")
    storage_layout = spec.get("storage_layout", manifest_storage_layout or "")
    if storage_kind == _SPARSE_STORAGE_KIND or storage_layout == _SPARSE_STORAGE_LAYOUT:
        grid, fill_value, interior_count = _load_sparse_sdf_grid(
            payload=payload,
            spec=spec,
            owner=owner,
            origin=origin,
            effective_margin=effective_margin,
            spacing=spacing,
            narrow_band=narrow_band,
            storage_kind=str(storage_kind),
            storage_layout=str(storage_layout),
        )
    else:
        fill_value = None
        interior_count = 0
        field_key = spec.get("field_key", field_key_default)
        if not isinstance(field_key, str) or field_key not in payload:
            raise ValueError(f"SDF {owner} data payload is missing field {field_key!r}")
        raw_grid = np.asarray(payload[field_key])
        if raw_grid.dtype.kind not in "fiu":
            raise ValueError(f"SDF {owner} grid values must be a real array")
        grid = np.ascontiguousarray(np.asarray(raw_grid, dtype=np.float64))
        if grid.ndim != 3 or min(grid.shape) < 2:
            raise ValueError(f"SDF {owner} must be a 3-D grid with every dimension >= 2")
        if not np.isfinite(grid).all():
            raise ValueError(f"SDF {owner} grid values must be finite")
        expected_shape = spec.get("shape")
        if expected_shape is not None and tuple(expected_shape) != grid.shape:
            raise ValueError(f"SDF {owner} shape mismatch")
    return (
        grid,
        origin,
        spacing,
        narrow_band,
        effective_margin,
        str(sign_method),
        fill_value,
        interior_count,
    )


def _validate_error_budget(manifest: Mapping[str, object]) -> tuple[float, dict[str, float], float]:
    budget = _json_mapping("error_budget_m", manifest.get("error_budget_m"))
    components: dict[str, float] = {}
    for key in _SDF_BUDGET_KEYS:
        value = _checked_real(f"error_budget_m.{key}", budget.get(key))
        if value < 0.0:
            raise ValueError(f"error_budget_m.{key} must be >= 0")
        components[key] = value
    if components["e_sweep_sample_m"] <= 0.0:
        raise ValueError("error_budget_m.e_sweep_sample_m must be > 0")
    total = _checked_real("error_budget_m.e_total_m", budget.get("e_total_m"))
    computed = sum(components.values())
    if not math.isclose(total, computed, rel_tol=0.0, abs_tol=1.0e-12):
        raise ValueError("error_budget_m.e_total_m must equal the sum of its components")
    safety = _json_positive("safety_margin_m", manifest.get("safety_margin_m"))
    effective = _json_positive("effective_margin_m", manifest.get("effective_margin_m"))
    minimum = safety + total
    if effective + 1.0e-12 < minimum:
        raise ValueError("effective_margin_m must cover safety_margin_m plus error_budget_m.e_total_m")
    components["e_total_m"] = total
    return safety, components, minimum


def _coverage_keys(value: object) -> set[str]:
    if isinstance(value, dict):
        return {str(key) for key in value}
    if isinstance(value, (list, tuple)):
        return {str(key) for key in value}
    raise ValueError("coverage declarations must be objects or arrays")


def _validate_sdf_group_margin(group: _HardwareSdfGroup, margin: float | None = None) -> None:
    applied = float(group.effective_margin_m if margin is None else margin)
    for entity in (group, *group.patches):
        if not math.isfinite(applied) or applied <= 0.0:
            raise ValueError(f"SDF group {group.label!r} effective margin must be finite and > 0")
        if entity.narrow_band_m + 1.0e-12 < applied:
            raise ValueError(
                f"SDF {entity.label!r} narrow_band_m must cover effective_margin_m "
                f"({entity.narrow_band_m} < {applied})"
            )
        if entity.fill_value_m is not None and applied >= entity.fill_value_m - 1.0e-12:
            raise ValueError(
                f"SDF group {group.label!r} effective margin must stay below the sparse "
                f"fill value of {entity.label!r}"
            )


def _read_sdf_export(path: Path, glb_path: Path | None) -> tuple[_HardwareSdfData, str, schema.GlbBinding]:
    manifest, raw = _read_json_bytes(path, "keep-out SDF manifest")
    if manifest.get("schema_version") != 1 or isinstance(manifest.get("schema_version"), bool):
        raise ValueError(f"unsupported SDF schema_version {manifest.get('schema_version')!r}")
    if manifest.get("kind") not in {None, "hardware_sdf"}:
        raise ValueError(f"unsupported SDF kind {manifest.get('kind')!r}")
    if manifest.get("frame") != "machine_metres_zup" or manifest.get("units") != "m":
        raise ValueError("SDF frame/units must be machine_metres_zup and m")
    provenance = manifest.get("provenance", {})
    if not isinstance(provenance, dict):
        raise ValueError("SDF provenance must be a JSON object")
    recorded_glb = provenance.get("glb_sha256")
    if recorded_glb is not None:
        recorded_glb = _checked_sha256("provenance.glb_sha256", recorded_glb)
    binding = schema.verify_glb_binding(recorded_glb, glb_path)
    data_file = manifest.get("data_file", "hardware_sdf.npz")
    if not isinstance(data_file, str):
        raise ValueError("SDF data_file must be a string")
    data_path = path.parent / data_file
    if not data_path.is_file():
        raise ValueError(f"SDF data_file must name an existing regular file; got {data_file!r}")
    data_bytes = data_path.read_bytes()
    data_sha = hashlib.sha256(data_bytes).hexdigest()
    recorded_data_sha = _checked_sha256("data_sha256", manifest.get("data_sha256"))
    if recorded_data_sha != data_sha:
        raise ValueError("SDF data payload sha256 does not match the manifest")
    safety, budget, minimum = _validate_error_budget(manifest)
    documented = _json_mapping("documented_gate_only", manifest.get("documented_gate_only", {}))
    covered = _json_mapping("covered_by_other_in_loop", manifest.get("covered_by_other_in_loop", {}))
    group_specs = _json_sequence("groups", manifest.get("groups"))
    if not group_specs:
        raise ValueError("hardware SDF manifest must contain at least one group")
    represented = []
    group_maps = []
    for index, group in enumerate(group_specs):
        group_map = _json_mapping(f"groups[{index}]", group)
        label = group_map.get("label")
        if not isinstance(label, str) or not label:
            raise ValueError(f"groups[{index}].label must be a non-empty string")
        represented.append(label)
        group_maps.append(group_map)
    if len(set(represented)) != len(represented):
        raise ValueError("hardware SDF manifest has duplicate group labels")
    static_keys = manifest.get("static_hardware_keys")
    if not static_keys:
        raise ValueError("hardware SDF manifest must declare non-empty static_hardware_keys")
    missing = sorted(
        _coverage_keys(static_keys) - set(represented) - _coverage_keys(documented) - _coverage_keys(covered)
    )
    if missing:
        raise ValueError(f"hardware SDF manifest does not cover static hardware groups {missing}")
    top_margin = _json_positive("effective_margin_m", manifest.get("effective_margin_m"))
    top_band_value = manifest.get("narrow_band_m")
    top_band = (
        top_margin
        if top_band_value is None
        else _json_positive("narrow_band_m", top_band_value)
    )
    storage_kind = manifest.get("storage_kind")
    storage_layout = manifest.get("storage_layout")
    groups: list[_HardwareSdfGroup] = []
    with np.load(io.BytesIO(data_bytes), allow_pickle=False) as payload:
        for label, group_map in zip(represented, group_maps):
            (
                grid,
                origin,
                spacing,
                narrow_band,
                effective,
                sign_method,
                fill_value,
                interior_count,
            ) = _load_sdf_grid_spec(
                payload=payload,
                spec=group_map,
                owner=f"group {label!r}",
                field_key_default=label,
                top_margin=top_margin,
                top_narrow_band=top_band,
                minimum_effective_margin=minimum,
                manifest_storage_kind=storage_kind,
                manifest_storage_layout=storage_layout,
            )
            patches = []
            seen = set()
            for patch_index, patch in enumerate(_json_sequence(f"groups[{label!r}].patches", group_map.get("patches", []))):
                patch_map = _json_mapping("patch", patch)
                patch_label = str(patch_map.get("label", f"patch_{patch_index}"))
                if patch_label in seen:
                    raise ValueError(f"SDF group {label!r} has duplicate patch label {patch_label!r}")
                seen.add(patch_label)
                (
                    patch_grid,
                    patch_origin,
                    patch_spacing,
                    patch_band,
                    patch_margin,
                    patch_sign,
                    patch_fill,
                    patch_interior_count,
                ) = _load_sdf_grid_spec(
                    payload=payload,
                    spec=patch_map,
                    owner=f"group {label!r} patch {patch_label!r}",
                    field_key_default=patch_label,
                    top_margin=effective,
                    top_narrow_band=narrow_band,
                    minimum_effective_margin=minimum,
                    manifest_storage_kind=storage_kind,
                    manifest_storage_layout=storage_layout,
                    sign_method_default=sign_method,
                )
                if patch_spacing + 1.0e-12 >= spacing:
                    raise ValueError(f"SDF group {label!r} patch spacing must be finer than the base grid")
                patches.append(
                    _HardwareSdfPatch(
                        label=patch_label,
                        grid=patch_grid,
                        origin_m=patch_origin,
                        spacing_m=patch_spacing,
                        narrow_band_m=patch_band,
                        effective_margin_m=patch_margin,
                        sign_method=patch_sign,
                        fill_value_m=patch_fill,
                        interior_fill_cell_count=patch_interior_count,
                    )
                )
            group_obj = _HardwareSdfGroup(
                label=label,
                grid=grid,
                origin_m=origin,
                spacing_m=spacing,
                narrow_band_m=narrow_band,
                effective_margin_m=effective,
                sign_method=sign_method,
                patches=tuple(sorted(patches, key=lambda patch: (-patch.spacing_m, patch.label))),
                fill_value_m=fill_value,
                interior_fill_cell_count=interior_count,
            )
            _validate_sdf_group_margin(group_obj)
            groups.append(group_obj)
    data = _HardwareSdfData(
        manifest_sha256=hashlib.sha256(raw).hexdigest(),
        data_sha256=data_sha,
        groups=tuple(groups),
        safety_margin_m=safety,
        error_budget_m=MappingProxyType(budget),
        documented_gate_only=MappingProxyType(documented),
        covered_by_other_in_loop=MappingProxyType(covered),
    )
    return data, data.manifest_sha256, binding


@dataclasses.dataclass(frozen=True)
class KeepoutConfig:
    """Validated keep-out settings for one run.

    ``agreements`` is :data:`schema.EXPORT_AGREEMENTS` merged with the optional
    agreement file. ``vessel_clearance_m`` is the Type KK envelope standoff from
    the analytic vessel torus, in metres.
    """

    backend: schema.KeepoutBackend
    export_path: Path | None
    glb_path: Path | None
    clearance_policy: schema.ClearancePolicy
    required_clearance_m: float | None
    weight: float
    vessel_weight: float
    vessel_clearance_m: float
    allow_off_spec: bool
    agreements: Mapping[str, schema.ExportAgreement]

    def __post_init__(self) -> None:
        if self.backend not in schema.KEEPOUT_BACKENDS:
            raise ValueError(f"backend must be one of {schema.KEEPOUT_BACKENDS}; got {self.backend!r}")
        if self.clearance_policy not in schema.CLEARANCE_POLICIES:
            raise ValueError(
                f"clearance_policy must be one of {schema.CLEARANCE_POLICIES}; got {self.clearance_policy!r}"
            )
        if not isinstance(self.allow_off_spec, bool):
            raise ValueError(f"allow_off_spec must be a bool; got {self.allow_off_spec!r}")
        object.__setattr__(self, "export_path", _checked_path("export_path", self.export_path))
        object.__setattr__(self, "glb_path", _checked_path("glb_path", self.glb_path))
        object.__setattr__(
            self,
            "required_clearance_m",
            None if self.required_clearance_m is None else _checked_positive(
                "required_clearance_m", self.required_clearance_m
            ),
        )
        object.__setattr__(self, "weight", _checked_weight("weight", self.weight))
        object.__setattr__(self, "vessel_weight", _checked_weight("vessel_weight", self.vessel_weight))
        object.__setattr__(
            self, "vessel_clearance_m", _checked_positive("vessel_clearance_m", self.vessel_clearance_m)
        )
        object.__setattr__(self, "agreements", _checked_agreements(self.agreements))
        if self.backend == "none":
            for name, value in (
                ("export_path", self.export_path),
                ("glb_path", self.glb_path),
                ("required_clearance_m", self.required_clearance_m),
            ):
                if value is not None:
                    raise ValueError(f"{name} is not read for backend {self.backend!r}")
            if self.clearance_policy != "validated":
                raise ValueError(
                    f"clearance_policy {self.clearance_policy!r} is not read for backend {self.backend!r}"
                )
            if self.agreements:
                raise ValueError(f"agreements are not read for backend {self.backend!r}")
        elif self.backend in {"point_cloud", "sdf"}:
            if self.export_path is None:
                flag = "--hardware-keepout-json" if self.backend == "point_cloud" else "--hardware-keepout-sdf-manifest"
                raise ValueError(f"{flag} is required for backend {self.backend!r}")
            if self.backend == "point_cloud" and self.clearance_policy != "validated":
                raise ValueError(
                    f"clearance_policy {self.clearance_policy!r} is not read for backend 'point_cloud'"
                )
            if self.clearance_policy == "measured_correction":
                if self.backend != "sdf":
                    raise ValueError("measured_correction requires backend 'sdf'")
                if not self.allow_off_spec:
                    raise ValueError("measured_correction requires --allow-off-spec")


@dataclasses.dataclass(frozen=True)
class LoadedKeepout:
    """A loaded, sha-checked export with its effective per-group margins."""

    backend: schema.KeepoutBackend
    groups: tuple[str, ...]
    export_sha256: str
    glb: schema.GlbBinding
    clearance_policy: schema.ClearancePolicy
    required_clearance_m: float | None
    group_margins_m: Mapping[str, float]
    evidence_status: str
    agreement_export: str | None
    data: object


def _resolve_point_cloud_clearance(
    recorded_min_distance_m: float,
    corner_reach_m: float,
    requested_m: float | None,
) -> float:
    if requested_m is not None:
        expected = corner_reach_m + requested_m
        if not math.isclose(recorded_min_distance_m, expected, rel_tol=0.0, abs_tol=1.0e-15):
            raise ValueError(
                f"recorded_min_distance_m {recorded_min_distance_m!r} does not match the "
                f"resolved point-cloud contract {expected!r} m"
            )
        return requested_m
    clearance = recorded_min_distance_m - corner_reach_m
    if not math.isfinite(clearance) or clearance <= 0.0:
        raise ValueError(
            "recorded_min_distance_m must exceed the channel corner reach to leave a "
            f"positive clearance; got {recorded_min_distance_m!r} m"
        )
    return clearance


def _replace_sdf_margins(
    data: _HardwareSdfData,
    margins: Mapping[str, float],
    *,
    required_clearance_m: float,
    clearance_policy: str,
    optimism_allowance_m: Mapping[str, float],
    evidence_status: str,
) -> _HardwareSdfData:
    replacements = []
    for group in data.groups:
        margin = margins[group.label]
        replacements.append(
            dataclasses.replace(
                group,
                effective_margin_m=margin,
                patches=tuple(dataclasses.replace(patch, effective_margin_m=margin) for patch in group.patches),
            )
        )
    for group in replacements:
        _validate_sdf_group_margin(group)
    return dataclasses.replace(
        data,
        groups=tuple(replacements),
        required_clearance_m=required_clearance_m,
        clearance_policy=clearance_policy,
        optimism_allowance_m=MappingProxyType(dict(optimism_allowance_m)),
        evidence_status=evidence_status,
    )


def load_keepout(
    config: KeepoutConfig,
    *,
    device: constraint_table.DeviceSpec,
    agreements: Mapping[str, schema.ExportAgreement] | None = None,
) -> LoadedKeepout | None:
    """Load a keep-out export and resolve its effective per-group margins.

    Returns ``None`` for backend ``none``. ``agreements=None`` uses
    ``config.agreements``. A required-clearance override of an SDF needs an
    agreement that covers every group; a missing measurement raises. The
    point-cloud export's recorded centreline distance is authenticated against
    the DeviceSpec channel corner reach and the requested clearance. Groups keep
    the export's order.
    """
    if not isinstance(config, KeepoutConfig):
        raise ValueError("config must be a KeepoutConfig")
    if not isinstance(device, constraint_table.DeviceSpec):
        raise ValueError("device must be a constraint_table.DeviceSpec")
    if config.backend == "none":
        return None
    selected = _checked_agreements(config.agreements if agreements is None else agreements)
    corner_reach = math.hypot(
        device.channel_width_binormal_m / 2.0, device.channel_depth_normal_m / 2.0
    )
    if config.backend == "point_cloud":
        data, export_sha, binding, recorded = _read_point_cloud_export(config.export_path, config.glb_path)
        agreement = selected.get(export_sha)
        if agreement is not None and agreement.kind != "point_cloud":
            raise ValueError("point-cloud export has a non-point-cloud agreement")
        requested = config.required_clearance_m
        agreement_export = None
        if requested is None and agreement is not None:
            requested = agreement.default_required_clearance_m
            if requested is not None:
                agreement_export = agreement.export
        clearance = _resolve_point_cloud_clearance(recorded, corner_reach, requested)
        margins = {label: clearance for label in data.group_index.labels}
        evidence = "UNVALIDATED" if agreement_export is None else "EMPIRICAL_REQUIRES_CANDIDATE_CHECK"
        return LoadedKeepout(
            backend="point_cloud",
            groups=data.group_index.labels,
            export_sha256=export_sha,
            glb=binding,
            clearance_policy=config.clearance_policy,
            required_clearance_m=requested,
            group_margins_m=MappingProxyType(margins),
            evidence_status=evidence,
            agreement_export=agreement_export,
            data=data,
        )
    data, export_sha, binding = _read_sdf_export(config.export_path, config.glb_path)
    agreement = selected.get(export_sha)
    if agreement is not None and agreement.kind != "sdf":
        raise ValueError("SDF export has a non-SDF agreement")
    requested = config.required_clearance_m
    agreement_export = None
    if requested is None and agreement is not None:
        requested = agreement.default_required_clearance_m
        if requested is not None:
            agreement_export = agreement.export
    if requested is None:
        if config.clearance_policy == "measured_correction":
            raise ValueError(
                "measured_correction requires an explicit or agreed required clearance"
            )
        margins = data.group_margins_m
        return LoadedKeepout(
            backend="sdf",
            groups=data.group_labels,
            export_sha256=export_sha,
            glb=binding,
            clearance_policy=config.clearance_policy,
            required_clearance_m=None,
            group_margins_m=MappingProxyType(dict(margins)),
            evidence_status="UNVALIDATED",
            agreement_export=None,
            data=data,
        )
    if agreement is None:
        raise ValueError(
            f"SDF export {export_sha} has no measured agreement; a required clearance "
            "cannot replace its declared margins"
        )
    unmeasured = sorted(set(data.group_labels) - set(agreement.in_loop_minus_cad_m))
    if unmeasured:
        raise ValueError(f"{agreement.export} has no SDF-versus-CAD measurement for groups {unmeasured}")
    margins = {
        label: requested + max(0.0, agreement.in_loop_minus_cad_m[label])
        for label in data.group_labels
    }
    optimism = {label: margins[label] - requested for label in data.group_labels}
    updated = _replace_sdf_margins(
        data,
        margins,
        required_clearance_m=requested,
        clearance_policy=config.clearance_policy,
        optimism_allowance_m=optimism,
        evidence_status="EMPIRICAL_REQUIRES_CANDIDATE_CHECK",
    )
    return LoadedKeepout(
        backend="sdf",
        groups=updated.group_labels,
        export_sha256=export_sha,
        glb=binding,
        clearance_policy=config.clearance_policy,
        required_clearance_m=requested,
        group_margins_m=MappingProxyType(dict(margins)),
        evidence_status="EMPIRICAL_REQUIRES_CANDIDATE_CHECK",
        agreement_export=agreement.export,
        data=updated,
    )


def build_keepout_term(
    loaded: LoadedKeepout,
    curves: Sequence[Curve],
    *,
    half_w: float,
    half_d: float,
    winding_r0: Callable[[], float],
) -> KeepoutTerm:
    """Build the point-cloud or SDF term for the loaded export.

    ``half_w`` and ``half_d`` are the Type KK channel half width (binormal) and
    half depth (normal) in metres, read by the caller from ``DeviceSpec``.
    ``winding_r0`` returns the live winding major radius. The term keeps the
    donor's legacy margin normalization (``clearance_contract=None``): the
    point cloud divides by its own margin and each SDF group by its own
    effective margin.
    """
    if not isinstance(loaded, LoadedKeepout):
        raise ValueError("loaded must be a LoadedKeepout")
    curve_tuple = _checked_curve_sequence(curves)
    half_width = _checked_positive("half_w", half_w)
    half_depth = _checked_positive("half_d", half_d)
    if not callable(winding_r0):
        raise ValueError("winding_r0 must be callable")
    fallback = _checked_real("winding_r0()", winding_r0())
    margins = loaded.group_margins_m
    if not margins:
        raise ValueError("loaded keep-out has no groups")
    if loaded.backend == "point_cloud":
        data = loaded.data
        if not isinstance(data, _PointCloudData):
            raise ValueError("loaded point-cloud data has the wrong type")
        if len(set(margins.values())) != 1:
            raise ValueError("point-cloud keep-out needs one common margin")
        minimum_distance = math.hypot(half_width, half_depth) + next(iter(margins.values()))
        return CurveHardwareKeepout(
            curve_tuple,
            data.points,
            minimum_distance,
            data.point_weight,
            half_width,
            half_depth,
            fallback,
            clearance_contract=None,
            point_group_index=data.group_index,
        )
    if loaded.backend == "sdf":
        data = loaded.data
        if not isinstance(data, _HardwareSdfData):
            raise ValueError("loaded SDF data has the wrong type")
        return CurveHardwareSdfKeepout(
            curve_tuple,
            data,
            half_width,
            half_depth,
            fallback,
            clearance_contract=None,
        )
    raise ValueError(f"unsupported loaded backend {loaded.backend!r}")


def build_vessel_band_term(
    curves: Sequence[Curve],
    *,
    half_w: float,
    half_d: float,
    minimum_clearance_m: float,
    winding_r0: Callable[[], float],
    vessel_r0: float,
    vessel_minor_radius: float,
) -> "CurveVesselWallBand":
    """Vessel-wall band with the legacy_band proximity mode and no exploit side.

    The term keeps the donor's legacy margin normalization
    (``clearance_contract=None``): the row and the penalty both divide by the
    minimum clearance, and the row samples the eight envelope corners of every
    station.
    """
    curve_tuple = _checked_curve_sequence(curves)
    half_width = _checked_positive("half_w", half_w)
    half_depth = _checked_positive("half_d", half_d)
    clearance = _checked_positive("minimum_clearance_m", minimum_clearance_m)
    if not callable(winding_r0):
        raise ValueError("winding_r0 must be callable")
    fallback = _checked_real("winding_r0()", winding_r0())
    return CurveVesselWallBand(
        curve_tuple,
        half_width,
        half_depth,
        clearance,
        fallback,
        _checked_positive("vessel_r0", vessel_r0),
        _checked_positive("vessel_minor_radius", vessel_minor_radius),
        clearance_contract=None,
        reference_length_m=None,
    )


def _station_bucket(mask: np.ndarray) -> tuple[jnp.ndarray, jnp.ndarray] | None:
    selected = np.flatnonzero(mask)
    if selected.size == 0:
        return None
    bucket = max(_MIN_STATION_BUCKET, 1 << (int(selected.size) - 1).bit_length())
    stations = np.zeros(bucket, dtype=np.int32)
    stations[: selected.size] = selected
    valid = np.zeros(bucket, dtype=bool)
    valid[: selected.size] = True
    return jnp.asarray(stations), jnp.asarray(valid)


def _sdf_trilinear(
    grid: jnp.ndarray,
    origin_m: jnp.ndarray,
    spacing_m: float,
    points: jnp.ndarray,
    outside_value: float,
) -> jnp.ndarray:
    """Trilinear interpolation; out-of-grid points take ``outside_value``."""
    shape = jnp.asarray(grid.shape)
    local = (points - origin_m) / spacing_m
    lower_f = jnp.floor(local)
    lower = lower_f.astype(jnp.int32)
    valid = jnp.all((local >= 0.0) & (local <= (shape - 1)), axis=1)
    lower = jnp.clip(lower, 0, shape - 2)
    frac = local - lower
    i0, j0, k0 = lower[:, 0], lower[:, 1], lower[:, 2]
    i1, j1, k1 = i0 + 1, j0 + 1, k0 + 1
    tx, ty, tz = frac[:, 0], frac[:, 1], frac[:, 2]
    c000 = grid[i0, j0, k0]
    c100 = grid[i1, j0, k0]
    c010 = grid[i0, j1, k0]
    c110 = grid[i1, j1, k0]
    c001 = grid[i0, j0, k1]
    c101 = grid[i1, j0, k1]
    c011 = grid[i0, j1, k1]
    c111 = grid[i1, j1, k1]
    c00 = c000 * (1.0 - tx) + c100 * tx
    c10 = c010 * (1.0 - tx) + c110 * tx
    c01 = c001 * (1.0 - tx) + c101 * tx
    c11 = c011 * (1.0 - tx) + c111 * tx
    c0 = c00 * (1.0 - ty) + c10 * ty
    c1 = c01 * (1.0 - ty) + c11 * ty
    value = c0 * (1.0 - tz) + c1 * tz
    return jnp.where(valid, value, outside_value)


def _sdf_grid_contains(
    grid: jnp.ndarray, origin_m: jnp.ndarray, spacing_m: float, points: jnp.ndarray
) -> jnp.ndarray:
    shape = jnp.asarray(grid.shape)
    local = (points - origin_m) / spacing_m
    return jnp.all((local >= 0.0) & (local <= (shape - 1)), axis=1)


def _sdf_gridset_trilinear(
    grid_fields, points: jnp.ndarray, outside_value: float
) -> jnp.ndarray:
    base_grid, base_origin, base_spacing = grid_fields[0]
    value = _sdf_trilinear(base_grid, base_origin, base_spacing, points, outside_value)
    for patch_grid, patch_origin, patch_spacing in grid_fields[1:]:
        patch_value = _sdf_trilinear(patch_grid, patch_origin, patch_spacing, points, outside_value)
        value = jnp.where(
            _sdf_grid_contains(patch_grid, patch_origin, patch_spacing, points), patch_value, value
        )
    return value


def _sdf_trilinear_numpy(
    grid: np.ndarray,
    origin_m: np.ndarray,
    spacing_m: float,
    points: np.ndarray,
    outside_value: float,
) -> np.ndarray:
    local = (points - origin_m) / spacing_m
    shape = np.asarray(grid.shape, dtype=np.intp)
    valid = (
        (local[:, 0] >= 0.0)
        & (local[:, 0] <= shape[0] - 1)
        & (local[:, 1] >= 0.0)
        & (local[:, 1] <= shape[1] - 1)
        & (local[:, 2] >= 0.0)
        & (local[:, 2] <= shape[2] - 1)
    )
    if not np.any(valid):
        return np.full(points.shape[0], outside_value, dtype=np.float64)
    all_valid = bool(np.all(valid))
    v_local = local if all_valid else local[valid]
    lower = np.clip(np.floor(v_local).astype(np.intp), 0, shape - 2)
    frac = np.clip(v_local - lower, 0.0, 1.0)
    i0, j0, k0 = lower[:, 0], lower[:, 1], lower[:, 2]
    i1, j1, k1 = i0 + 1, j0 + 1, k0 + 1
    tx, ty, tz = frac[:, 0], frac[:, 1], frac[:, 2]
    omx = 1.0 - tx
    omy = 1.0 - ty
    omz = 1.0 - tz
    c00 = grid[i0, j0, k0] * omx + grid[i1, j0, k0] * tx
    c10 = grid[i0, j1, k0] * omx + grid[i1, j1, k0] * tx
    c01 = grid[i0, j0, k1] * omx + grid[i1, j0, k1] * tx
    c11 = grid[i0, j1, k1] * omx + grid[i1, j1, k1] * tx
    c0 = c00 * omy + c10 * ty
    c1 = c01 * omy + c11 * ty
    vals = c0 * omz + c1 * tz
    if all_valid:
        return vals
    out = np.full(points.shape[0], outside_value, dtype=np.float64)
    out[valid] = vals
    return out


def _sdf_inside(values: np.ndarray | jnp.ndarray) -> np.ndarray | jnp.ndarray:
    """The single inside/outside comparison for SDF values (strictly negative)."""
    return values < 0.0


def _sdf_gridset_trilinear_numpy(
    grid_fields, points: np.ndarray, outside_value: float
) -> np.ndarray:
    base_grid, base_origin, base_spacing = grid_fields[0]
    value = _sdf_trilinear_numpy(base_grid, base_origin, base_spacing, points, outside_value)
    for patch_grid, patch_origin, patch_spacing in grid_fields[1:]:
        local = (points - patch_origin) / patch_spacing
        shape = np.asarray(patch_grid.shape, dtype=np.intp)
        covered = (
            (local[:, 0] >= 0.0)
            & (local[:, 0] <= shape[0] - 1)
            & (local[:, 1] >= 0.0)
            & (local[:, 1] <= shape[1] - 1)
            & (local[:, 2] >= 0.0)
            & (local[:, 2] <= shape[2] - 1)
        )
        if np.any(covered):
            value[covered] = _sdf_trilinear_numpy(
                patch_grid, patch_origin, patch_spacing, points[covered], outside_value
            )
    return value


def _sdf_group_jax_fields(group: _HardwareSdfGroup):
    fields = [
        (jnp.asarray(group.grid), jnp.asarray(group.origin_m, dtype=jnp.float64), float(group.spacing_m))
    ]
    fields.extend(
        (jnp.asarray(patch.grid), jnp.asarray(patch.origin_m, dtype=jnp.float64), float(patch.spacing_m))
        for patch in group.patches
    )
    return tuple(fields)


def _sdf_group_numpy_fields(group: _HardwareSdfGroup):
    fields = [
        (
            np.ascontiguousarray(group.grid, dtype=np.float64),
            np.asarray(group.origin_m, dtype=np.float64),
            float(group.spacing_m),
        )
    ]
    fields.extend(
        (
            np.ascontiguousarray(patch.grid, dtype=np.float64),
            np.asarray(patch.origin_m, dtype=np.float64),
            float(patch.spacing_m),
        )
        for patch in group.patches
    )
    return tuple(fields)


def _sdf_station_residuals(
    gamma: jnp.ndarray,
    winding_r0: float,
    stations: jnp.ndarray,
    valid: jnp.ndarray,
    coefficients: jnp.ndarray,
    witnesses,
    fields,
    margin: float,
    band: float,
    half_w: float,
    half_d: float,
    length_scale: float,
) -> jnp.ndarray:
    points = _swept_station_points(gamma, winding_r0, stations, coefficients, half_w, half_d)
    distances = _sdf_gridset_trilinear(fields, points.reshape((-1, 3)), outside_value=band)
    # Recompute the signed box distance for the selected hardware node so
    # derivatives include translation, frame rotation and station length.
    positions, present = witnesses
    tangent, tangential, radial, half_seg = _bracket_frame(gamma, winding_r0)
    offset = positions[stations] - gamma[stations]
    overhang = jnp.stack(
        [
            jnp.abs(jnp.sum(offset * axis[stations], axis=1)) - extent
            for axis, extent in ((tangent, half_seg[stations]), (tangential, half_w), (radial, half_d))
        ],
        axis=1,
    )
    reverse = jnp.where(present[stations], _box_signed_distance(overhang, jnp), jnp.inf)
    distances = jnp.column_stack((distances.reshape(points.shape[:2]), reverse))
    return jnp.where(valid[:, None], (margin - distances) / length_scale, -jnp.inf)


@dataclasses.dataclass(frozen=True)
class _SdfSweepOverlap:
    """Adjacent sweep grid and its smooth weight near a subdivision boundary."""

    adjacent: np.ndarray | None = None
    extra: np.ndarray | None = None
    weight: float = 0.0
    gradient: np.ndarray | float = 0.0

    def sample_count(self, base: int) -> tuple[float, float]:
        """Effective samples per station and derivative with respect to the blend.

        Interpolating log-sums at a constant residual interpolates log counts.
        Use that same count for screened stations and the global temperature.
        """
        if self.extra is None:
            return float(base), 0.0
        ratio = np.log1p(len(self.extra) / base)
        count = base * np.exp(self.weight * ratio)
        return count, count * ratio


def _sdf_sweep_overlap(counts, frame, covering_radius_m):
    """Blend adjacent sweep grids by quintic Hermite interpolation.

    The half-grid has ceil(q) intervals. For u equal to four times the
    distance to the nearest positive integer, the unique quintic with
    w(0) = 1, w(1) = 0 and zero slopes and curvatures at both ends gives
    both sides the same limiting quadrature. The gradient is with respect
    to the (n, 3) centreline positions in metres.
    """
    tangent, _, _, half_seg = frame
    spacing = np.sqrt(2.0) * covering_radius_m
    q = half_seg.max() / spacing
    boundary = round(q)
    u = 4.0 * abs(q - boundary)
    if boundary < 1 or u >= 1.0:
        return _SdfSweepOverlap()
    intervals = 2 * (2 * boundary + 1) - counts[0]
    adjacent = np.asarray(_swept_surface_sample_coefficients(intervals, *counts[1:]))
    # Consecutive half-grid counts are coprime, sharing just the end and
    # centre sections. Count each of those only once in the smooth maximum.
    rings = adjacent.reshape(intervals + 1, -1, 3)
    extra = np.delete(rings, [0, intervals // 2, intervals], axis=0).reshape(-1, 3)
    weight = (1.0 - u)**3 * (1.0 + 3.0 * u + 6.0 * u**2)
    slope = -120.0 * np.sign(q - boundary) * u**2 * (1.0 - u)**2
    # half_seg[i] = |gamma[i+1] - gamma[i-1]| / 4. Split max ties evenly.
    longest = half_seg == half_seg.max()
    partial = tangent * longest[:, None] * (slope / (4.0 * spacing * longest.sum()))
    gradient = np.roll(partial, 1, axis=0) - np.roll(partial, -1, axis=0)
    return _SdfSweepOverlap(adjacent, extra, weight, gradient)


def _sdf_part_value(
    gamma: jnp.ndarray,
    winding_r0: float,
    stations: jnp.ndarray,
    valid: jnp.ndarray,
    coefficients: jnp.ndarray,
    witnesses,
    fields,
    margin: float,
    band: float,
    half_w: float,
    half_d: float,
    length_scale: float,
    temperature: float,
    extra,
    blend,
    floor,
) -> jnp.ndarray:
    samples = coefficients if extra is None else jnp.concatenate((coefficients, extra))
    residuals = _sdf_station_residuals(
        gamma, winding_r0, stations, valid, samples, witnesses, fields,
        margin, band, half_w, half_d, length_scale
    )
    if floor is not None:
        # At the screen boundary every surface sample is at or below
        # the same shortfall floor as an omitted sample. The last column
        # holds an optional reverse witness, not a swept sample.
        swept = jnp.maximum(residuals[:, :-1], floor)
        residuals = jnp.column_stack((jnp.where(valid[:, None], swept, -jnp.inf), residuals[:, -1]))
    # The shared reciprocal preserves the constant-temperature JIT rounding.
    if blend is None:
        return temperature * logsumexp(residuals * (1.0 / temperature))
    # With variable temperature keep -inf out of its derivative.
    present = residuals != -jnp.inf
    finite = jnp.where(present, residuals, 0.0)
    scaled = jnp.where(present, finite * (1.0 / temperature), -jnp.inf)
    if extra is None:
        return temperature * logsumexp(scaled)
    # Blend each station independently. Otherwise removing a station at
    # the floor changes the blend for all remaining stations. Avoid an
    # all-minus-infinity reduction on padded rows in the derivative.
    scaled = jnp.where(valid[:, None], scaled, 0.0)
    active = jnp.column_stack((scaled[:, :coefficients.shape[0]], scaled[:, -1]))
    current = logsumexp(active, axis=1)
    union = logsumexp(scaled, axis=1)
    stations_log = (1.0 - blend) * current + blend * union
    return temperature * logsumexp(jnp.where(valid, stations_log, -jnp.inf))


_sdf_part_value_jax = jit(_sdf_part_value)
_sdf_part_grad_jax = jit(grad(_sdf_part_value_jax, argnums=(0, 1)))
_sdf_overlap_grad_jax = jit(grad(_sdf_part_value_jax, argnums=(0, 1, 12, 14)))


def _sdf_station_hinge_sum(
    gamma: jnp.ndarray,
    winding_r0: float,
    stations: jnp.ndarray,
    valid: jnp.ndarray,
    coefficients: jnp.ndarray,
    witnesses,
    fields,
    margin: float,
    half_w: float,
    half_d: float,
    length_scale: float,
    adjacent,
    blend,
) -> jnp.ndarray:
    """Sum per-station mean hinges, replacing the worst if the reverse check is worse."""
    def station_means(samples):
        residuals = _sdf_station_residuals(
            gamma, winding_r0, stations, valid, samples, witnesses, fields,
            margin, margin, half_w, half_d, length_scale
        )
        hinges = jnp.maximum(residuals, 0.0) ** 2
        sampled = hinges[:, :-1]
        extra = jnp.maximum(hinges[:, -1] - jnp.max(sampled, axis=1), 0.0)
        return (jnp.sum(sampled) + jnp.sum(extra)) / samples.shape[0]

    current = station_means(coefficients)
    if adjacent is None:
        return current
    return (1.0 - 0.5 * blend) * current + 0.5 * blend * station_means(adjacent)


_sdf_station_hinge_sum_jax = jit(_sdf_station_hinge_sum)
_sdf_station_hinge_grad_jax = jit(grad(_sdf_station_hinge_sum_jax, argnums=(0, 1, 12)))


def _box_signed_distance(overhang, xp):
    r"""Signed distances [m] for face overhangs :math:`q` of shape (n, 3).

    .. math::
        d = \|\max(q, 0)\|_2 + \min(\max_i q_i, 0).
    """
    squared = xp.sum(xp.maximum(overhang, 0.0) ** 2, axis=1)
    # Keep the inactive sqrt branch differentiable for interior points.
    exterior = xp.sqrt(xp.where(squared > 0.0, squared, 1.0))
    return xp.where(squared > 0.0, exterior, xp.max(overhang, axis=1))


@dataclasses.dataclass(frozen=True)
class _SdfStationScreen:
    minima: np.ndarray
    positions: np.ndarray
    box_distances: np.ndarray

    @property
    def witnesses(self):
        """Return one node per station [m, shape (n, 3)] and its validity mask."""
        return jnp.asarray(self.positions), jnp.asarray(np.isfinite(self.box_distances))


class _SdfBandNodes:
    """Index all nodes that could raise the smooth row above its clear bound."""

    def __init__(self, numpy_fields, group, length_scale: float) -> None:
        margin = group.effective_margin_m
        # Trilinear interpolation is bounded below by the cell minimum.
        # Cap the threshold so neither sparse fill nor off-grid samples
        # can undercut it. Avoid indexing the entire unstored region.
        threshold = min(margin + length_scale, group.narrow_band_m)
        for field in (group, *group.patches):
            if field.fill_value_m is not None:
                threshold = min(threshold, field.fill_value_m)
        bound = (margin - threshold) / length_scale
        # T <= 0.01 and T log(N) <= 0.01, so even N omitted samples
        # contribute at most exp(-60) at contact. A tighter band requires
        # explicit evaluation. Eligibility must be independent of geometry.
        self.outside_shortfall = bound if bound <= -0.61 else None
        positions = []
        values = []
        inside = []
        for index, (grid, origin, spacing) in enumerate(numpy_fields):
            nodes = np.argwhere(grid < threshold)
            points = origin + nodes * spacing
            distances = grid[tuple(nodes.T)]
            visible_inside = _sdf_inside(distances)
            # A coarse node still matters for interpolating outside a patch,
            # but its sign inside the patch cannot establish penetration.
            for patch, patch_origin, patch_spacing in numpy_fields[index + 1:]:
                local = (points - patch_origin) / patch_spacing
                visible_inside &= ~np.all((local >= 0) & (local <= np.asarray(patch.shape) - 1), axis=1)
            positions.append(points)
            values.append(distances)
            inside.append(visible_inside)
        self.threshold = float(threshold)
        self.positions = np.concatenate(positions)
        self.values = np.concatenate(values)
        self.inside = np.concatenate(inside)
        if self.positions.shape[0] > 0:
            self._pos_min: np.ndarray | None = np.min(self.positions, axis=0)
            self._pos_max: np.ndarray | None = np.max(self.positions, axis=0)
        else:
            self._pos_min = None
            self._pos_max = None
        self.reach = (
            np.sqrt(3.0) * max(spacing for _, _, spacing in numpy_fields) + _REACH_ROUNDING_SLACK_M
        )
        self.witness_reach = margin + self.reach
        self.tree = cKDTree(self.positions)

    def station_screen(
        self, gamma: np.ndarray, frame, half_w: float, half_d: float
    ) -> _SdfStationScreen:
        """Find the closest negative grid node to each swept box, including a
        halo beyond the margin so a witness remains active through contact.
        """
        tangent, tangential, radial, half_seg = frame
        n_stations = len(gamma)
        minima = np.full(n_stations, np.inf)
        positions = np.zeros_like(gamma)
        box_distances = np.full(n_stations, np.inf)
        if self._pos_min is None or n_stations == 0:
            return _SdfStationScreen(minima, positions, box_distances)
        radii = np.sqrt(half_seg**2 + half_w**2 + half_d**2) + self.witness_reach
        clamped = np.clip(gamma, self._pos_min, self._pos_max)
        delta = gamma - clamped
        aabb_dist_sq = np.einsum("ij,ij->i", delta, delta)
        cand_idx = np.flatnonzero(aabb_dist_sq <= (radii + _REACH_ROUNDING_SLACK_M) ** 2)
        if cand_idx.size == 0:
            return _SdfStationScreen(minima, positions, box_distances)
        hits_list = self.tree.query_ball_point(gamma[cand_idx], radii[cand_idx])
        # Bound temporary storage by one station's candidates.
        for i, raw_nodes in zip(cand_idx.tolist(), hits_list):
            if not raw_nodes:
                continue
            nodes = np.asarray(raw_nodes, dtype=np.intp)
            center = gamma[i]
            axes = np.stack((tangent[i], tangential[i], radial[i]))
            overhang = np.abs((self.positions[nodes] - center) @ axes.T) - (
                half_seg[i],
                half_w,
                half_d,
            )
            distances = _box_signed_distance(overhang, np)
            near = distances <= self.reach
            if np.any(near):
                minima[i] = np.min(self.values[nodes[near]])
            distances[~self.inside[nodes]] = np.inf
            closest = int(np.argmin(distances))
            if distances[closest] <= self.witness_reach:
                positions[i] = self.positions[nodes[closest]]
                box_distances[i] = distances[closest]
                minima[i] = min(minima[i], self.values[nodes[closest]])
        return _SdfStationScreen(minima, positions, box_distances)


def _build_sdf_block_min_grid(
    grid: np.ndarray, stride: int = _SDF_BLOCK_STRIDE
) -> np.ndarray:
    """Coarse cell-block minimum array bounding every trilinear cell in ``grid``.

    Cell ``(i0, j0, k0)`` with ``0 <= i0 <= nx - 2`` belongs to block
    ``(i0 // stride, j0 // stride, k0 // stride)``. Taking the minimum over
    nodes ``[bi*stride .. min((bi+1)*stride, nx-1)]`` along each axis includes
    all eight corners of every cell in the block, guaranteeing
    ``trilinear(p) >= block_min[bi, bj, bk]`` for every point ``p`` in it.
    Computes one x-slab at a time to keep peak temporary memory minimal.
    """
    nx, ny, nz = grid.shape
    cx, cy, cz = nx - 1, ny - 1, nz - 1
    bx = (cx + stride - 1) // stride
    by = (cy + stride - 1) // stride
    bz = (cz + stride - 1) // stride
    py = by * stride - cy
    pz = bz * stride - cz
    out = np.empty((bx, by, bz), dtype=np.float64)
    for bi in range(bx):
        i0 = bi * stride
        i1 = min(i0 + stride, cx)
        slab = grid[i0 : i1 + 1, :, :].min(axis=0)
        cell = np.minimum(slab[:-1, :], slab[1:, :])
        cell = np.minimum(cell[:, :-1], cell[:, 1:])
        if py or pz:
            cell = np.pad(
                cell, ((0, py), (0, pz)), mode="constant", constant_values=np.inf
            )
        out[bi] = cell.reshape(by, stride, bz, stride).min(axis=(1, 3))
    return out


def _station_box_half_extents(
    frame: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    half_w: float,
    half_d: float,
) -> np.ndarray:
    """World-axis AABB half-extents of each station's swept box, shape (N, 3)."""
    tangent, tangential, radial, half_seg = frame
    return (
        np.abs(tangent) * half_seg[:, None]
        + np.abs(tangential) * half_w
        + np.abs(radial) * half_d
        + _REACH_ROUNDING_SLACK_M
    )


def _station_gridset_lower_bounds(
    gamma: np.ndarray,
    half_extents: np.ndarray,
    block_fields,
    band: float,
    stride: int = _SDF_BLOCK_STRIDE,
) -> tuple[np.ndarray, np.ndarray]:
    """Provable per-station lower bound on trilinear values and in-grid mask."""
    n_stations = len(gamma)
    lb = np.full(n_stations, np.inf, dtype=np.float64)
    in_any_grid = np.zeros(n_stations, dtype=bool)
    p_lo = gamma - half_extents
    p_hi = gamma + half_extents
    for idx_field, (block_min, shape, origin, spacing) in enumerate(block_fields):
        max_idx = np.asarray(shape, dtype=np.float64) - 1.0
        local_lo = (p_lo - origin) / spacing
        local_hi = (p_hi - origin) / spacing
        overlaps = (
            (local_hi[:, 0] >= 0.0)
            & (local_lo[:, 0] <= max_idx[0])
            & (local_hi[:, 1] >= 0.0)
            & (local_lo[:, 1] <= max_idx[1])
            & (local_hi[:, 2] >= 0.0)
            & (local_lo[:, 2] <= max_idx[2])
        )
        in_any_grid |= overlaps
        if idx_field == 0:
            fully_inside = (
                (local_lo[:, 0] >= 0.0)
                & (local_hi[:, 0] <= max_idx[0])
                & (local_lo[:, 1] >= 0.0)
                & (local_hi[:, 1] <= max_idx[1])
                & (local_lo[:, 2] >= 0.0)
                & (local_hi[:, 2] <= max_idx[2])
            )
            lb[~fully_inside] = np.minimum(lb[~fully_inside], band)
        hit_idx = np.flatnonzero(overlaps)
        if hit_idx.size == 0:
            continue
        max_cell = np.asarray(shape, dtype=np.intp) - 2
        c_lo = np.clip(np.floor(local_lo[hit_idx]).astype(np.intp), 0, max_cell)
        c_hi = np.clip(np.floor(local_hi[hit_idx]).astype(np.intp), 0, max_cell)
        b_lo = c_lo // stride
        b_hi = c_hi // stride
        for pos, st in enumerate(hit_idx.tolist()):
            val = float(
                np.min(
                    block_min[
                        b_lo[pos, 0] : b_hi[pos, 0] + 1,
                        b_lo[pos, 1] : b_hi[pos, 1] + 1,
                        b_lo[pos, 2] : b_hi[pos, 2] + 1,
                    ]
                )
            )
            if val < lb[st]:
                lb[st] = val
    lb[~in_any_grid] = band
    return lb, in_any_grid


def _station_intersects_any_grid(
    gamma: np.ndarray,
    radii: np.ndarray,
    fields,
) -> np.ndarray:
    """True for each station whose bounding sphere intersects at least one grid AABB."""
    hit = np.zeros(len(gamma), dtype=bool)
    padded_sq = (radii + _REACH_ROUNDING_SLACK_M) ** 2
    for grid, origin, spacing in fields:
        hi = origin + (np.asarray(grid.shape, dtype=np.float64) - 1.0) * spacing
        clamped = np.clip(gamma, origin, hi)
        delta = gamma - clamped
        dist_sq = np.einsum("ij,ij->i", delta, delta)
        hit |= dist_sq <= padded_sq
    return hit


def _sdf_eval_stations_min(
    gamma: np.ndarray,
    frame: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    coefficients: np.ndarray,
    station_indices: np.ndarray,
    fields,
    band: float,
    half_w: float,
    half_d: float,
    chunk: int,
) -> float:
    best = np.inf
    count = int(station_indices.size)
    for start in range(0, count, chunk):
        batch = station_indices[start : start + chunk]
        points = _swept_station_points_numpy(
            gamma, frame, batch, coefficients, half_w, half_d
        ).reshape((-1, 3))
        values = _sdf_gridset_trilinear_numpy(fields, points, outside_value=band)
        best = min(best, float(np.min(values)))
    return best


def _sdf_group_min_distances(
    curves: Sequence[Curve],
    winding_r0: float,
    fields_by_group,
    bands: Sequence[float],
    half_w: float,
    half_d: float,
    samples_by_curve,
    *,
    thresholds: Sequence[float] | None = None,
    grid_maxima: Sequence[float] | None = None,
    frames_by_curve: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = None,
    block_fields_by_group=None,
) -> np.ndarray:
    """Per-group minimum of the swept samples and reverse box distances, m.

    Samples outside every grid of a group read that group's narrow band, the
    single finite out-of-grid sentinel used by the smooth row. When screening
    thresholds or coarse block-minimum bounds are supplied, stations are
    pruned only using provable trilinear-convexity lower bounds; any group
    whose active minimum does not beat its threshold falls back conservatively
    over all unscreened stations so clear-side distances and multiplier updates
    remain exact.
    """
    curve_data = []
    for idx, (curve, (coefficients, screens)) in enumerate(zip(curves, samples_by_curve)):
        gammac = np.asarray(curve.gamma(), dtype=np.float64)
        frame = (
            _bracket_frame_numpy(gammac, winding_r0)
            if frames_by_curve is None
            else frames_by_curve[idx]
        )
        coeffs_np = np.asarray(coefficients, dtype=np.float64)
        chunk = max(1, _DIAGNOSTIC_BLOCK_ROWS // max(int(coeffs_np.shape[0]), 1))
        radii = np.sqrt(frame[3] ** 2 + half_w**2 + half_d**2)
        half_extents = _station_box_half_extents(frame, half_w, half_d)
        curve_data.append((gammac, frame, coeffs_np, chunk, radii, half_extents, screens))

    minima = np.full(len(fields_by_group), np.inf)
    for group, (fields, band) in enumerate(zip(fields_by_group, bands)):
        band_f = float(band)
        threshold = None if thresholds is None else float(thresholds[group])
        grid_max = None if grid_maxima is None else float(grid_maxima[group])
        block_fields = (
            None if block_fields_by_group is None else block_fields_by_group[group]
        )
        group_min = min(
            float(np.min(screens[group].box_distances))
            for _, _, _, _, _, _, screens in curve_data
        )
        any_unscreened = False
        if threshold is not None:
            # Pass 1: evaluate screened stations (lb < threshold) ordered so the
            # tightest lower-bound station immediately shrinks group_min.
            screened_by_curve: list[tuple[int, np.ndarray, np.ndarray]] = []
            best_cand: tuple[float, int, int] | None = None
            for c_idx, (_g, _f, _c, _ch, _r, _he, screens) in enumerate(curve_data):
                smin = screens[group].minima
                fin_mask = np.isfinite(smin)
                if not np.all(fin_mask):
                    any_unscreened = True
                fin_idx = np.flatnonzero(fin_mask)
                if fin_idx.size > 0:
                    lbs = smin[fin_idx]
                    screened_by_curve.append((c_idx, fin_idx, lbs))
                    local_pos = int(np.argmin(lbs))
                    local_lb = float(lbs[local_pos])
                    if best_cand is None or local_lb < best_cand[0]:
                        best_cand = (local_lb, c_idx, int(fin_idx[local_pos]))
            if best_cand is not None and best_cand[0] <= group_min + _REACH_ROUNDING_SLACK_M:
                _, bc_idx, bs_idx = best_cand
                gammac, frame, coeffs_np, chunk, _radii, _he, _screens = curve_data[bc_idx]
                seed_val = _sdf_eval_stations_min(
                    gammac,
                    frame,
                    coeffs_np,
                    np.array([bs_idx], dtype=np.intp),
                    fields,
                    band_f,
                    half_w,
                    half_d,
                    chunk,
                )
                group_min = min(group_min, seed_val)
            for c_idx, fin_idx, lbs in screened_by_curve:
                keep = lbs <= group_min + _REACH_ROUNDING_SLACK_M
                if not np.any(keep):
                    continue
                gammac, frame, coeffs_np, chunk, _radii, _he, _screens = curve_data[c_idx]
                selected = fin_idx[keep]
                val = _sdf_eval_stations_min(
                    gammac, frame, coeffs_np, selected, fields, band_f, half_w, half_d, chunk
                )
                group_min = min(group_min, val)
            if group_min < threshold - _REACH_ROUNDING_SLACK_M:
                minima[group] = group_min
                continue
            if (
                any_unscreened
                and grid_max is not None
                and threshold >= band_f - 1.0e-15
                and grid_max <= band_f + 1.0e-15
            ):
                # Every unscreened station satisfies band <= threshold <= T(p) <= band.
                minima[group] = min(group_min, band_f)
                continue
        # Pass 2: provably conservative fallback over all unscreened stations
        # (or all stations when thresholds were not provided).
        if block_fields is not None:
            fallback_by_curve: list[tuple[int, np.ndarray, np.ndarray]] = []
            best_fb: tuple[float, int, int] | None = None
            for c_idx, (gammac, _f, _c, _ch, _r, half_extents, screens) in enumerate(curve_data):
                rem = (
                    np.flatnonzero(~np.isfinite(screens[group].minima))
                    if threshold is not None
                    else np.arange(len(gammac), dtype=np.intp)
                )
                if rem.size == 0:
                    continue
                lb_rem, in_grid = _station_gridset_lower_bounds(
                    gammac[rem], half_extents[rem], block_fields, band_f
                )
                if not np.all(in_grid):
                    group_min = min(group_min, band_f)
                eval_mask = in_grid
                if threshold is not None:
                    lb_rem = np.maximum(lb_rem, threshold)
                eval_pos = np.flatnonzero(eval_mask)
                if eval_pos.size == 0:
                    continue
                st_idx = rem[eval_pos]
                st_lb = lb_rem[eval_pos]
                fallback_by_curve.append((c_idx, st_idx, st_lb))
                local_pos = int(np.argmin(st_lb))
                local_lb = float(st_lb[local_pos])
                if best_fb is None or local_lb < best_fb[0]:
                    best_fb = (local_lb, c_idx, int(st_idx[local_pos]))
            if best_fb is not None and best_fb[0] <= group_min + _REACH_ROUNDING_SLACK_M:
                _, bc_idx, bs_idx = best_fb
                gammac, frame, coeffs_np, chunk, _r, _he, _s = curve_data[bc_idx]
                seed_val = _sdf_eval_stations_min(
                    gammac,
                    frame,
                    coeffs_np,
                    np.array([bs_idx], dtype=np.intp),
                    fields,
                    band_f,
                    half_w,
                    half_d,
                    chunk,
                )
                group_min = min(group_min, seed_val)
            for c_idx, st_idx, st_lb in fallback_by_curve:
                keep = st_lb <= group_min + _REACH_ROUNDING_SLACK_M
                if not np.any(keep):
                    continue
                gammac, frame, coeffs_np, chunk, _r, _he, _s = curve_data[c_idx]
                order = np.argsort(st_lb[keep])
                sorted_idx = st_idx[keep][order]
                sorted_lb = st_lb[keep][order]
                for start in range(0, int(sorted_idx.size), chunk):
                    if float(sorted_lb[start]) > group_min + _REACH_ROUNDING_SLACK_M:
                        break
                    batch = sorted_idx[start : start + chunk]
                    val = _sdf_eval_stations_min(
                        gammac, frame, coeffs_np, batch, fields, band_f, half_w, half_d, chunk
                    )
                    group_min = min(group_min, val)
        else:
            for gammac, frame, coeffs_np, chunk, radii, _he, screens in curve_data:
                if threshold is not None:
                    rem = np.flatnonzero(~np.isfinite(screens[group].minima))
                else:
                    rem = np.arange(len(gammac), dtype=np.intp)
                if rem.size == 0:
                    continue
                in_grid = _station_intersects_any_grid(gammac[rem], radii[rem], fields)
                if not np.all(in_grid):
                    group_min = min(group_min, band_f)
                eval_idx = rem[in_grid]
                if eval_idx.size > 0:
                    val = _sdf_eval_stations_min(
                        gammac, frame, coeffs_np, eval_idx, fields, band_f, half_w, half_d, chunk
                    )
                    group_min = min(group_min, val)
        minima[group] = group_min
    return minima


def _vessel_corner_clearances(
    gammac: jnp.ndarray,
    half_w: float,
    half_d: float,
    winding_r0: float,
    vessel_r0: float,
    vessel_minor_radius: float,
) -> jnp.ndarray:
    """Signed wall clearance of each of the ``8N`` Type KK envelope corners, m.

    Positive inside the vessel tube, negative past its wall, in
    :func:`_bracket_corners` order. The double-``where`` square-root guard keeps
    the backward pass finite for a corner exactly on the vessel centre circle.
    """
    corners = _bracket_corners(gammac, half_w, half_d, winding_r0)
    major_radius = jnp.sqrt(corners[:, 0] ** 2 + corners[:, 1] ** 2)
    tube_sq = (major_radius - vessel_r0) ** 2 + corners[:, 2] ** 2
    safe_tube_sq = jnp.where(tube_sq > 0.0, tube_sq, 1.0)
    tube_radius = jnp.where(tube_sq > 0.0, jnp.sqrt(safe_tube_sq), 0.0)
    return vessel_minor_radius - tube_radius


def _vessel_wall_band_value(
    gammac: jnp.ndarray,
    winding_r0: float,
    half_w: float,
    half_d: float,
    vessel_r0: float,
    vessel_minor_radius: float,
    margin: float,
    length_scale: float,
) -> jnp.ndarray:
    """Donor ``vessel_wall_band_pure`` avoid side with uniform corner weights.

    The mean squared shortfall of the eight envelope corners over
    ``length_scale**2`` is >= 0, and exactly 0 with a zero gradient when every
    corner keeps the margin. Without a contract the caller passes
    ``length_scale = margin = d_min``, reproducing the donor's ``d_min**2``
    normalization; with one it passes the contract's fixed scale.
    """
    clearance = _vessel_corner_clearances(
        gammac, half_w, half_d, winding_r0, vessel_r0, vessel_minor_radius
    )
    return jnp.mean(_hinge_sq(clearance, margin)) / length_scale**2


_vessel_wall_band_value_jax = jit(_vessel_wall_band_value)
_vessel_wall_band_grad_jax = jit(grad(_vessel_wall_band_value_jax, argnums=(0, 1)))


def _vessel_zero_safe_sqrt(squared: jnp.ndarray) -> jnp.ndarray:
    safe = jnp.where(squared > 0.0, squared, 1.0)
    return jnp.where(squared > 0.0, jnp.sqrt(safe), 0.0)


def _vessel_station_enclosure(
    gammac: jnp.ndarray,
    half_w: float,
    half_d: float,
    winding_r0: float,
    vessel_r0: float,
    vessel_minor_radius: float,
    *,
    cross_section: bool = False,
):
    """Per-station torus-gap lower bounds, sampled gaps, witnesses and errors.

    A station's box (or centre-plane cross-section) is bounded by its edges;
    the edge extrema plus the curvature bound enclose the continuous face. All
    terms remain differentiable.
    """
    tangent, width, depth, half_seg = _bracket_frame(gammac, winding_r0)
    axes = (tangent, width, depth)
    half_extents = (
        jnp.zeros_like(half_seg) if cross_section else half_seg,
        jnp.full_like(half_seg, half_w),
        jnp.full_like(half_seg, half_d),
    )
    active_axes = (1, 2) if cross_section else (0, 1, 2)
    center_radius = _vessel_zero_safe_sqrt(jnp.sum(gammac[:, :2] ** 2, axis=1))
    radial_lower = center_radius
    for axis, extent in zip(axes, half_extents):
        radial_lower = radial_lower - extent * _vessel_zero_safe_sqrt(
            jnp.sum(axis[:, :2] ** 2, axis=1)
        )
    safe_radial_lower = jnp.where(radial_lower > 0.0, radial_lower, 1.0)
    fractions = jnp.linspace(-1.0, 1.0, _VESSEL_EDGE_INTERVALS + 1)
    edge_values, edge_points, edge_bounds = [], [], []
    for moving in active_axes:
        fixed = tuple(index for index in active_axes if index != moving)
        for signs in itertools.product((-1.0, 1.0), repeat=len(fixed)):
            center = gammac
            for index, sign in zip(fixed, signs):
                center = center + sign * half_extents[index][:, None] * axes[index]
            points = (
                center[:, None, :]
                + fractions[None, :, None]
                * half_extents[moving][:, None, None]
                * axes[moving][:, None, :]
            )
            radius = _vessel_zero_safe_sqrt(jnp.sum(points[:, :, :2] ** 2, axis=2))
            tube_squared = (radius - vessel_r0) ** 2 + points[:, :, 2] ** 2
            curvature = 2.0 * jnp.maximum(
                vessel_r0
                * jnp.sum(axes[moving][:, :2] ** 2, axis=1)
                / safe_radial_lower
                - jnp.sum(axes[moving] ** 2, axis=1),
                0.0,
            )
            edge_values.append(tube_squared)
            edge_points.append(points)
            edge_bounds.append(
                jnp.max(tube_squared, axis=1)
                + curvature * half_extents[moving] ** 2 / (2.0 * _VESSEL_EDGE_INTERVALS**2)
            )
    values = jnp.stack(edge_values, axis=1)
    points = jnp.stack(edge_points, axis=1)
    bounds = jnp.stack(edge_bounds, axis=1)
    edge = jnp.argmax(bounds, axis=1)
    station = jnp.arange(gammac.shape[0])
    sample = jnp.argmax(values[station, edge], axis=1)
    witness = points[station, edge, sample]
    sampled_tube = _vessel_zero_safe_sqrt(jnp.max(values, axis=(1, 2)))
    bounded_squared = jnp.max(bounds, axis=1)
    safe_squared = jnp.where(bounded_squared > 0.0, bounded_squared, 1.0)
    bounded_tube = jnp.where(bounded_squared > 0.0, jnp.sqrt(safe_squared), 0.0)
    center_squared = (center_radius - vessel_r0) ** 2 + gammac[:, 2] ** 2
    safe_center = jnp.where(center_squared > 0.0, center_squared, 1.0)
    ball_tube = jnp.where(center_squared > 0.0, jnp.sqrt(safe_center), 0.0)
    for axis, extent in zip(axes, half_extents):
        ball_tube = ball_tube + extent * jnp.linalg.norm(axis, axis=1)
    bounded_tube = jnp.where(
        radial_lower > 0.0, jnp.minimum(bounded_tube, ball_tube), ball_tube
    )
    return (
        vessel_minor_radius - bounded_tube,
        vessel_minor_radius - sampled_tube,
        witness,
        jnp.maximum(bounded_tube - sampled_tube, 0.0),
    )


def _vessel_part_value(
    gamma: jnp.ndarray,
    winding_r0: float,
    half_w: float,
    half_d: float,
    margin: float,
    vessel_r0: float,
    vessel_minor_radius: float,
    length_scale: float,
    temperature: float,
) -> jnp.ndarray:
    """Contract row: log-sum-exp over the per-station envelope lower bounds."""
    gaps = _vessel_station_enclosure(
        gamma, half_w, half_d, winding_r0, vessel_r0, vessel_minor_radius
    )[0]
    return temperature * logsumexp((margin - gaps) / length_scale / temperature)


_vessel_part_value_jax = jit(_vessel_part_value)
_vessel_part_grad_jax = jit(grad(_vessel_part_value_jax, argnums=(0, 1)))


def _vessel_corner_part_value(
    gamma: jnp.ndarray,
    winding_r0: float,
    half_w: float,
    half_d: float,
    margin: float,
    vessel_r0: float,
    vessel_minor_radius: float,
    length_scale: float,
    temperature: float,
) -> jnp.ndarray:
    """Legacy row: log-sum-exp over the eight corner clearances of every station.

    The donor's ``_vessel_clearance_residuals`` with ``length_scale_m=None``
    samples ``_vessel_corner_clearances`` rather than the station enclosure, so
    each station contributes eight normalized shortfalls.
    """
    clearances = _vessel_corner_clearances(
        gamma, half_w, half_d, winding_r0, vessel_r0, vessel_minor_radius
    )
    return temperature * logsumexp((margin - clearances) / length_scale / temperature)


_vessel_corner_part_value_jax = jit(_vessel_corner_part_value)
_vessel_corner_part_grad_jax = jit(grad(_vessel_corner_part_value_jax, argnums=(0, 1)))


def _vessel_group_min_distances(
    curves: Sequence[Curve],
    winding_r0: float,
    half_w: float,
    half_d: float,
    vessel_r0: float,
    vessel_minor_radius: float,
    *,
    corner_based: bool,
) -> np.ndarray:
    """Minimum vessel clearance proxy over all curves, one group.

    ``corner_based`` selects the donor's legacy corner samples (minimum of the
    eight corner clearances of every station); otherwise the contract branch
    keeps the per-station envelope lower bound, a conservative gap bound.
    """
    minimum = np.inf
    for curve in curves:
        gammac = jnp.asarray(np.asarray(curve.gamma(), dtype=np.float64))
        if corner_based:
            values = np.asarray(
                _vessel_corner_clearances(
                    gammac, half_w, half_d, winding_r0, vessel_r0, vessel_minor_radius
                )
            )
        else:
            values = np.asarray(
                _vessel_station_enclosure(
                    gammac, half_w, half_d, winding_r0, vessel_r0, vessel_minor_radius
                )[0]
            )
        minimum = min(minimum, float(np.min(values)))
    return np.array([minimum], dtype=np.float64)


class CurveHardwareKeepout(Optimizable):
    """Point-cloud keep-out row on the swept Type KK channel envelope.

    ``J``/``dJ`` are the donor's soft penalty: the area-weighted sum of squared
    normalized shortfalls of the cloud points to the swept channel, exactly 0
    with a zero gradient when every point clears its margin. ``alm_row`` carries
    the log-sum-exp of signed shortfalls over station-point pairs and the
    exact hard maximum, with each shortfall floored at -1 beyond reach.

    Parameters
    ----------
    curves : sequence of Curve
        Symmetry-expanded coil centrelines, shape ``(N, 3)`` per curve.
    points : (P, 3) array
        Hardware surface samples in machine metres.
    minimum_distance : float
        Centreline keep-out threshold in metres. With a clearance contract the
        contract's effective margin is the hinge margin; without one the margin
        is ``minimum_distance - hypot(half_w, half_d)``.
    point_weight : float
        Surface patch area represented by each point, m^2.
    half_w, half_d : float
        Type KK channel half width (binormal) and half depth (normal), m.
    winding_r0 : float
        Fallback winding major radius, m; the live value is read each call.
    clearance_contract : _ClearanceContract or None
        Fixed physical gap, optimism and normalization scale.
    point_group_index : _PointCloudGroupIndex or None
        Authenticated ordered group labels and cumulative point ends.
    """

    def __init__(
        self,
        curves,
        points,
        minimum_distance,
        point_weight,
        half_w,
        half_d,
        winding_r0,
        *,
        clearance_contract: _ClearanceContract | None = None,
        point_group_index: _PointCloudGroupIndex | None = None,
    ) -> None:
        self.curves = _checked_curve_sequence(curves)
        cloud = np.asarray(points)
        if cloud.dtype.kind not in "fiu":
            raise ValueError("points must be a real array")
        cloud = np.array(cloud, dtype=np.float64, order="C", copy=True)
        if cloud.ndim != 2 or cloud.shape[1] != 3 or cloud.shape[0] < 1:
            raise ValueError(f"points must be a non-empty (P, 3) array, got {cloud.shape}")
        if not np.isfinite(cloud).all():
            raise ValueError("points must be finite")
        self.point_weight = _checked_positive("point_weight", point_weight)
        self.half_w = _checked_positive("half_w", half_w)
        self.half_d = _checked_positive("half_d", half_d)
        self.minimum_distance = _checked_positive("minimum_distance", minimum_distance)
        self.corner_reach = float(np.hypot(self.half_w, self.half_d))
        self._winding_r0_fallback = _checked_real("winding_r0", winding_r0)
        self.clearance_contract = clearance_contract
        if clearance_contract is None:
            self.margin = self.minimum_distance - self.corner_reach
            self.length_scale_m = self.margin
            self.normalization_version = "legacy_margin_v0"
        else:
            if not isinstance(clearance_contract, _ClearanceContract):
                raise ValueError("clearance_contract must be a _ClearanceContract")
            self.margin = clearance_contract.effective_margin_m
            self.length_scale_m = clearance_contract.length_scale_m
            self.normalization_version = "fixed_scale_v1"
        if self.margin <= 0.0:
            raise ValueError(
                f"minimum_distance {minimum_distance} m must exceed the bracket corner "
                f"reach {self.corner_reach:.4f} m to leave a positive margin"
            )
        if point_group_index is not None:
            if not isinstance(point_group_index, _PointCloudGroupIndex):
                raise ValueError("point_group_index must be a _PointCloudGroupIndex")
            if point_group_index.ends[-1] != len(cloud):
                raise ValueError("cloud group ends must cover exactly the loaded point count")
        self.point_group_index = point_group_index
        cloud.setflags(write=False)
        self._cloud = cloud
        self.reference_area_m2 = len(cloud) * self.point_weight
        self._penalty_denominator = (
            self.margin**4
            if self.clearance_contract is None
            else self.length_scale_m**2 * self.reference_area_m2
        )
        self._group_index = (
            _PointCloudGroupIndex(("hardware",), (len(cloud),))
            if point_group_index is None
            else point_group_index
        )
        self._group_clouds = tuple(
            self._cloud[start:end]
            for start, end in zip(self._group_index.starts, self._group_index.ends)
        )
        self._group_bboxes = tuple(
            (np.min(group_cloud, axis=0), np.max(group_cloud, axis=0))
            for group_cloud in self._group_clouds
        )
        self._group_trees = tuple(cKDTree(group_cloud) for group_cloud in self._group_clouds)
        self._group_margins = {label: self.margin for label in self._group_index.labels}
        total_pairs = sum(len(curve.gamma()) * len(cloud) for curve in self.curves)
        self.temperature = min(0.02, 0.25 / max(float(np.log(max(total_pairs, 1))), 1.0))
        self._parts = None
        self._value = None
        self._penalty_cache = None
        self._per_group_minima_cache = None
        super().__init__(depends_on=list(self.curves))

    @property
    def group_labels(self) -> tuple[str, ...]:
        return self._group_index.labels

    @property
    def winding_r0(self) -> float:
        return self._winding_r0_fallback

    def live_winding_r0(self) -> float:
        return live_winding_r0(self.curves, self._winding_r0_fallback)

    def recompute_bell(self, parent=None) -> None:
        self._parts = None
        self._value = None
        self._penalty_cache = None
        self._per_group_minima_cache = None

    def _part_values(self):
        if self._parts is None:
            winding = self.live_winding_r0()
            parts = []
            values = []
            out_pairs = 0
            for index, curve in enumerate(self.curves):
                gamma = np.asarray(curve.gamma(), dtype=np.float64)
                half_seg_max = _half_seg_max_numpy(gamma)
                for group, (start, end) in enumerate(zip(self._group_index.starts, self._group_index.ends)):
                    group_cloud = self._group_clouds[group]
                    group_tree = self._group_trees[group]
                    points, count = _cloud_points_within_reach(
                        group_cloud,
                        group_tree,
                        gamma,
                        winding,
                        self.half_w,
                        self.half_d,
                        self.margin + self.length_scale_m,
                        half_seg_max=half_seg_max,
                        group_bbox=self._group_bboxes[group],
                    )
                    out_pairs += len(gamma) * (len(group_cloud) - count)
                    parts.append((index, group, points, count))
                    if points is None:
                        values.append(-np.inf)
                    else:
                        values.append(
                            float(
                                _point_part_value_jax(
                                    jnp.asarray(gamma),
                                    winding,
                                    points,
                                    self.half_w,
                                    self.half_d,
                                    self.margin,
                                    self.length_scale_m,
                                    self.temperature,
                                    count,
                                )
                            )
                        )
            self._parts = (parts, np.asarray(values, dtype=np.float64), out_pairs)
        return self._parts

    def _smooth_row_value(self) -> float:
        if self._value is None:
            _, values, out_pairs = self._part_values()
            terms = values / self.temperature
            if out_pairs > 0:
                terms = np.append(terms, np.log(out_pairs) - 1.0 / self.temperature)
            self._value = float(self.temperature * logsumexp(terms)) if terms.size else -1.0
        return self._value

    @derivative_dec
    def _smooth_row_gradient(self):
        _, values, _ = self._part_values()
        value = self._smooth_row_value()
        weights = np.exp((values - value) / self.temperature)
        winding = self.live_winding_r0()
        gamma_partials = [np.zeros_like(curve.gamma()) for curve in self.curves]
        frame_partial = 0.0
        for weight, (index, _group, points, count) in zip(weights, self._parts[0]):
            if points is None or weight == 0.0:
                continue
            gamma_partial, r0_partial = _point_part_grad_jax(
                jnp.asarray(self.curves[index].gamma()),
                winding,
                points,
                self.half_w,
                self.half_d,
                self.margin,
                self.length_scale_m,
                self.temperature,
                count,
            )
            gamma_partials[index] += weight * np.asarray(gamma_partial)
            frame_partial += weight * float(r0_partial)
        return _assemble_gradient(self.curves, gamma_partials, frame_partial)

    def _penalty_parts(self):
        if self._penalty_cache is None:
            winding = self.live_winding_r0()
            parts = []
            values = []
            for index, curve in enumerate(self.curves):
                gamma = np.asarray(curve.gamma(), dtype=np.float64)
                half_seg_max = _half_seg_max_numpy(gamma)
                for group, (start, end) in enumerate(zip(self._group_index.starts, self._group_index.ends)):
                    margin = self._group_margins[self._group_index.labels[group]]
                    points, count = _cloud_points_within_reach(
                        self._group_clouds[group],
                        self._group_trees[group],
                        gamma,
                        winding,
                        self.half_w,
                        self.half_d,
                        margin,
                        half_seg_max=half_seg_max,
                        group_bbox=self._group_bboxes[group],
                    )
                    parts.append((index, points, count, margin))
                    values.append(
                        0.0
                        if points is None
                        else float(
                            _point_cloud_penalty_jax(
                                jnp.asarray(gamma),
                                winding,
                                points,
                                self.half_w,
                                self.half_d,
                                margin,
                                self._penalty_denominator,
                                self.point_weight,
                            )
                        )
                    )
            self._penalty_cache = (parts, np.asarray(values, dtype=np.float64))
        return self._penalty_cache

    def J(self) -> float:
        _, values = self._penalty_parts()
        return float(np.sum(values))

    @derivative_dec
    def dJ(self):
        parts, values = self._penalty_parts()
        winding = self.live_winding_r0()
        gamma_partials = [np.zeros_like(curve.gamma()) for curve in self.curves]
        frame_partial = 0.0
        for value, (index, points, _count, margin) in zip(values, parts):
            if points is None or value == 0.0:
                continue
            gamma_partial, r0_partial = _point_cloud_penalty_grad_jax(
                jnp.asarray(self.curves[index].gamma()),
                winding,
                points,
                self.half_w,
                self.half_d,
                margin,
                self._penalty_denominator,
                self.point_weight,
            )
            gamma_partials[index] += np.asarray(gamma_partial)
            frame_partial += float(r0_partial)
        return _assemble_gradient(self.curves, gamma_partials, frame_partial)

    def per_group_proxy_min_clearance_m(self) -> Mapping[str, float]:
        winding = self.live_winding_r0()
        scan_fn = _point_cloud_shortest_distances
        cached = self._per_group_minima_cache
        if cached is not None and cached[0] == winding and cached[1] is scan_fn:
            return cached[2]
        minima = scan_fn(
            self.curves,
            winding,
            self._cloud,
            self._group_index,
            self.half_w,
            self.half_d,
            tuple(self._group_margins[label] for label in self._group_index.labels),
            self.length_scale_m,
            self._group_trees,
            group_bboxes=self._group_bboxes,
        )
        if minima.shape != (len(self._group_index.labels),):
            raise ValueError("shortest-distance function returned the wrong group count")
        result = MappingProxyType(
            {label: float(value) for label, value in zip(self._group_index.labels, minima)}
        )
        self._per_group_minima_cache = (winding, scan_fn, result)
        return result

    def proxy_min_clearance_m(self) -> float:
        return float(min(self.per_group_proxy_min_clearance_m().values()))

    def _row_value(self, minima: Mapping[str, float]) -> float:
        """Donor ``hard_J``: worst normalized shortfall, floored at -1.

        The row evaluates the in-reach candidates explicitly; a pair beyond
        ``margin + length_scale`` has shortfall < -1 and enters the donor row
        as the fixed out-of-reach floor, so ``max(-1, ...)`` is the donor's
        exact unsmoothed value. The hard and dual-update values are equal
        because the donor's point-cloud row has no separate measured value.
        """
        worst = max(
            (margin - minima[label]) / self.length_scale_m
            for label, margin in self._group_margins.items()
        )
        return float(max(_OUT_OF_REACH_SHORTFALL, worst))

    def hard_row_value(self) -> float:
        """Hard signed row value from measured proxy minima (no smooth row or gradient)."""
        return self._row_value(self.per_group_proxy_min_clearance_m())

    def row_values(self) -> tuple[float, float]:
        """Smooth and hard signed row values from the measured proxy minima (no gradient)."""
        minima = self.per_group_proxy_min_clearance_m()
        return self._smooth_row_value(), self._row_value(minima)

    def alm_row(self) -> tuple[float, np.ndarray, float, float]:
        minima = self.per_group_proxy_min_clearance_m()
        hard = self._row_value(minima)
        return (
            self._smooth_row_value(),
            np.asarray(self._smooth_row_gradient(), dtype=np.float64),
            hard,
            hard,
        )

    return_fn_map = {"J": J, "dJ": dJ}


class CurveHardwareSdfKeepout(Optimizable):
    """SDF keep-out row on the swept Type KK channel envelope.

    Each group contributes its own declared or measured margin and, without a
    clearance contract, its own effective margin as the shortfall scale (the
    donor's legacy normalization); a contract replaces that scale with its fixed
    length. Every station's surface is sampled with the export's
    ``e_sweep_sample_m`` covering radius. To detect enclosed hardware, each
    station also scores the minimum signed distance from nearby negative grid
    nodes to its box. In the mean squared hinge ``J`` this witness replaces
    the worst sample if larger. Its gradient follows the selected node and face
    away from ties. ``alm_row`` carries the smooth signed row (log-sum-exp of
    the normalized shortfalls with the narrow band as the out-of-grid sentinel)
    and the full scan of station samples and nearby witnesses for both its
    hard and dual-update values. Near a change in sweep resolution, the
    penalty blends the two grid means and the smooth row approaches the
    log-sum-exp on their union. The hard scan always uses the grid required
    by the covering radius.
    """

    def __init__(
        self,
        curves,
        sdf_data,
        half_w,
        half_d,
        winding_r0,
        *,
        clearance_contract: _ClearanceContract | None = None,
    ) -> None:
        if not isinstance(sdf_data, _HardwareSdfData):
            raise ValueError("sdf_data must come from load_keepout(...)")
        if not sdf_data.groups:
            raise ValueError("hardware SDF payload must contain at least one group")
        self.curves = _checked_curve_sequence(curves)
        self.sdf_data = sdf_data
        self.half_w = _checked_positive("half_w", half_w)
        self.half_d = _checked_positive("half_d", half_d)
        self._winding_r0_fallback = _checked_real("winding_r0", winding_r0)
        self.clearance_contract = clearance_contract
        if clearance_contract is None:
            self.length_scale_m = max(group.effective_margin_m for group in sdf_data.groups)
            self.normalization_version = "legacy_margin_v0"
        else:
            if not isinstance(clearance_contract, _ClearanceContract):
                raise ValueError("clearance_contract must be a _ClearanceContract")
            self.length_scale_m = clearance_contract.length_scale_m
            self.normalization_version = "fixed_scale_v1"
        self.covering_radius_m = _checked_positive(
            "error_budget_m.e_sweep_sample_m", sdf_data.error_budget_m["e_sweep_sample_m"]
        )
        fields = []
        for group in sdf_data.groups:
            numpy_fields = _sdf_group_numpy_fields(group)
            scale = self.length_scale_m if clearance_contract is not None else float(group.effective_margin_m)
            fields.append({
                "group": group,
                "fields": _sdf_group_jax_fields(group),
                "numpy_fields": numpy_fields,
                "block_fields": tuple(
                    (_build_sdf_block_min_grid(grid), grid.shape, origin, spacing)
                    for grid, origin, spacing in numpy_fields
                ),
                "grid_max": max(float(np.max(grid)) for grid, _, _ in numpy_fields),
                "margin": float(group.effective_margin_m),
                "band": float(group.narrow_band_m),
                "length_scale": scale,
                "band_nodes": _SdfBandNodes(numpy_fields, group, scale),
            })
        self.group_fields = tuple(fields)
        self._screens = {}
        self._frames = {}
        self._screens_winding_r0: float | None = None
        self._overlaps = {}
        self._parts = None
        self._value = None
        self._temperature = 0.01
        self._penalty_cache = None
        self._per_group_minima_cache = None
        super().__init__(depends_on=list(self.curves))

    @property
    def group_labels(self) -> tuple[str, ...]:
        return self.sdf_data.group_labels

    @property
    def winding_r0(self) -> float:
        return self._winding_r0_fallback

    def live_winding_r0(self) -> float:
        return live_winding_r0(self.curves, self._winding_r0_fallback)

    def recompute_bell(self, parent=None) -> None:
        """Discard the sweep grids, screens and objective caches after a geometry change."""
        self._screens = {}
        self._frames = {}
        self._screens_winding_r0 = None
        self._overlaps = {}
        self._parts = None
        self._value = None
        self._penalty_cache = None
        self._per_group_minima_cache = None

    def screen(self, index: int):
        """Return sample coefficients and per-group station screening minima [m]."""
        coefficients, screens = self._station_samples(range(len(self.curves))[index])
        return coefficients, tuple(screen.minima for screen in screens)

    def _station_samples(self, index: int):
        winding = self.live_winding_r0()
        if self._screens_winding_r0 != winding:
            self._screens = {}
            self._frames = {}
            self._overlaps = {}
            self._screens_winding_r0 = winding
        if index not in self._screens:
            gamma = np.asarray(self.curves[index].gamma(), dtype=np.float64)
            frame = _bracket_frame_numpy(gamma, winding)
            counts = _swept_surface_sample_counts(
                self.covering_radius_m, self.half_w, self.half_d, frame[3].max()
            )
            coefficients = np.asarray(_swept_surface_sample_coefficients(*counts))
            screens = tuple(
                term["band_nodes"].station_screen(gamma, frame, self.half_w, self.half_d)
                for term in self.group_fields
            )
            self._overlaps[index] = _sdf_sweep_overlap(counts, frame, self.covering_radius_m)
            self._frames[index] = frame
            self._screens[index] = (coefficients, screens)
        return self._screens[index]

    def _part_values(self):
        if self._parts is None:
            winding = self.live_winding_r0()
            # Only swept samples set the temperature. A reserved witness
            # slot is not a sample and may be absent entirely.
            sample_count = 0
            for index, curve in enumerate(self.curves):
                coefficients, _ = self._station_samples(index)
                overlap = self._overlaps[index]
                count, _ = overlap.sample_count(len(coefficients))
                sample_count += len(curve.gamma()) * count
            self._variable_temperature = any(item.extra is not None for item in self._overlaps.values())
            self._sample_count = sample_count * len(self.group_fields)
            self._temperature = 0.01 / max(np.log(self._sample_count), 1.0)
            parts = []
            values = []
            for index, curve in enumerate(self.curves):
                coefficients, screens = self._station_samples(index)
                overlap = self._overlaps[index]
                gamma = jnp.asarray(curve.gamma())
                for group_index, (term, screen) in enumerate(zip(self.group_fields, screens)):
                    bound = term["band_nodes"].outside_shortfall
                    reach = np.isfinite(screen.minima) if bound is not None else np.ones(len(gamma), dtype=bool)
                    omitted = np.count_nonzero(~reach)
                    if omitted:
                        count, _ = overlap.sample_count(len(coefficients))
                        parts.append((index, group_index, None))
                        values.append(bound + self._temperature * np.log(omitted * count))
                    bucket = _station_bucket(reach)
                    if bucket is not None:
                        parts.append((index, group_index, bucket))
                        stations, valid = bucket
                        values.append(
                            float(
                                _sdf_part_value_jax(
                                    gamma,
                                    winding,
                                    stations,
                                    valid,
                                    jnp.asarray(coefficients),
                                    screen.witnesses,
                                    term["fields"],
                                    term["margin"],
                                    term["band"],
                                    self.half_w,
                                    self.half_d,
                                    term["length_scale"],
                                    self._temperature,
                                    overlap.extra,
                                    overlap.weight if self._variable_temperature else None,
                                    bound,
                                )
                            )
                        )
            self._parts = (parts, np.asarray(values, dtype=np.float64))
        return self._parts

    def _smooth_row_value(self) -> float:
        if self._value is None:
            _, values = self._part_values()
            self._value = (
                float(self._temperature * logsumexp(values / self._temperature))
                if values.size
                else -1.0
            )
            if not math.isfinite(self._value):
                self._value = -1.0
        return self._value

    @derivative_dec
    def _smooth_row_gradient(self):
        parts, values = self._part_values()
        value = self._smooth_row_value()
        weights = np.exp((values - value) / self._temperature)
        winding = self.live_winding_r0()
        gamma_partials = [np.zeros_like(curve.gamma()) for curve in self.curves]
        frame_partial = 0.0
        temperature_partial = 0.0
        for weight, part_value, (index, group_index, bucket) in zip(weights, values, parts):
            if weight == 0.0:
                continue
            term = self.group_fields[group_index]
            coefficients, screens = self._station_samples(index)
            overlap = self._overlaps[index]
            if bucket is None:
                # Differentiate the omitted mass exp(bound / T) * n.
                # The outer log-sum-exp contributes (value - part_value) / T.
                bound = term["band_nodes"].outside_shortfall
                temperature_partial += weight * (value - bound) / self._temperature
                samples, slope = overlap.sample_count(len(coefficients))
                blend_partial = self._temperature * slope / samples
                gamma_partials[index] += weight * blend_partial * overlap.gradient
                continue
            stations, valid = bucket
            gradient = _sdf_overlap_grad_jax if self._variable_temperature else _sdf_part_grad_jax
            gamma_partial, r0_partial, *grid_partials = gradient(
                jnp.asarray(self.curves[index].gamma()),
                winding,
                stations,
                valid,
                jnp.asarray(coefficients),
                screens[group_index].witnesses,
                term["fields"],
                term["margin"],
                term["band"],
                self.half_w,
                self.half_d,
                term["length_scale"],
                self._temperature,
                overlap.extra,
                overlap.weight if self._variable_temperature else None,
                term["band_nodes"].outside_shortfall,
            )
            gamma_partials[index] += weight * np.asarray(gamma_partial)
            frame_partial += weight * float(r0_partial)
            if self._variable_temperature:
                temp_partial, blend_partial = grid_partials
                gamma_partials[index] += weight * float(blend_partial) * overlap.gradient
                # Include the entropy derivative of the outer log-sum-exp.
                temperature_partial += weight * (float(temp_partial) + (value - part_value) / self._temperature)
        # The global temperature couples every changing grid to every part,
        # including curves with no stations inside the active band.
        dtemp_dn = -self._temperature / (self._sample_count * np.log(self._sample_count))
        for index, curve in enumerate(self.curves):
            overlap = self._overlaps[index]
            if overlap.extra is not None:
                coefficients, _ = self._station_samples(index)
                _, slope = overlap.sample_count(len(coefficients))
                dn_dw = len(curve.gamma()) * len(self.group_fields) * slope
                gamma_partials[index] += temperature_partial * dtemp_dn * dn_dw * overlap.gradient
        return _assemble_gradient(self.curves, gamma_partials, frame_partial)

    def _penalty_parts(self):
        if self._penalty_cache is None:
            winding = self.live_winding_r0()
            parts = []
            values = []
            for index, curve in enumerate(self.curves):
                coefficients, screens = self._station_samples(index)
                gamma = jnp.asarray(curve.gamma())
                normalizer = 1.0 / int(gamma.shape[0])
                for group_index, (term, screen) in enumerate(zip(self.group_fields, screens)):
                    bucket = _station_bucket(screen.minima < term["margin"])
                    if bucket is None:
                        continue
                    stations, valid = bucket
                    parts.append((index, group_index, stations, valid, normalizer))
                    values.append(
                        float(
                            _sdf_station_hinge_sum_jax(
                                gamma,
                                winding,
                                stations,
                                valid,
                                jnp.asarray(coefficients),
                                screen.witnesses,
                                term["fields"],
                                term["margin"],
                                self.half_w,
                                self.half_d,
                                term["length_scale"],
                                self._overlaps[index].adjacent,
                                self._overlaps[index].weight,
                            )
                        )
                    )
            self._penalty_cache = (parts, np.asarray(values, dtype=np.float64))
        return self._penalty_cache

    def J(self) -> float:
        parts, values = self._penalty_parts()
        return float(sum(part[4] * value for part, value in zip(parts, values)))

    @derivative_dec
    def dJ(self):
        """Return the dimensionless penalty's gradient over the free DOFs, shape (n,)."""
        parts, values = self._penalty_parts()
        winding = self.live_winding_r0()
        gamma_partials = [np.zeros_like(curve.gamma()) for curve in self.curves]
        frame_partial = 0.0
        for value, (index, group_index, stations, valid, normalizer) in zip(values, parts):
            if value == 0.0:
                continue
            term = self.group_fields[group_index]
            coefficients, screens = self._station_samples(index)
            overlap = self._overlaps[index]
            gamma_partial, r0_partial, blend_partial = _sdf_station_hinge_grad_jax(
                jnp.asarray(self.curves[index].gamma()),
                winding,
                stations,
                valid,
                jnp.asarray(coefficients),
                screens[group_index].witnesses,
                term["fields"],
                term["margin"],
                self.half_w,
                self.half_d,
                term["length_scale"],
                overlap.adjacent,
                overlap.weight,
            )
            gamma_partials[index] += normalizer * (
                np.asarray(gamma_partial) + float(blend_partial) * overlap.gradient
            )
            frame_partial += normalizer * float(r0_partial)
        return _assemble_gradient(self.curves, gamma_partials, frame_partial)

    def per_group_proxy_min_clearance_m(self) -> Mapping[str, float]:
        """Return minimum signed proxy distances [m] over both checks per group."""
        winding = self.live_winding_r0()
        scan_fn = _sdf_group_min_distances
        cached = self._per_group_minima_cache
        if cached is not None and cached[0] == winding and cached[1] is scan_fn:
            return cached[2]
        samples = [self._station_samples(index) for index in range(len(self.curves))]
        frames = [self._frames[index] for index in range(len(self.curves))]
        minima = scan_fn(
            self.curves,
            winding,
            [term["numpy_fields"] for term in self.group_fields],
            [term["band"] for term in self.group_fields],
            self.half_w,
            self.half_d,
            samples,
            thresholds=[term["band_nodes"].threshold for term in self.group_fields],
            grid_maxima=[term["grid_max"] for term in self.group_fields],
            frames_by_curve=frames,
            block_fields_by_group=[term["block_fields"] for term in self.group_fields],
        )
        if minima.shape != (len(self.group_fields),):
            raise ValueError("shortest-distance function returned the wrong group count")
        result = MappingProxyType(
            {
                term["group"].label: float(value)
                for term, value in zip(self.group_fields, minima)
            }
        )
        self._per_group_minima_cache = (winding, scan_fn, result)
        return result

    def proxy_min_clearance_m(self) -> float:
        return float(min(self.per_group_proxy_min_clearance_m().values()))

    def _row_value(self, minima: Mapping[str, float]) -> float:
        """Worst normalized shortfall from the exact full-station scan.

        Both row values use it: the donor's dual-update value
        (``measured_hard_J``) is exactly this unscreened worst, so the hard and
        dual-update values are equal. The donor's hard value additionally takes
        the negative floor of the stations its screen omitted; that floor never
        changes ``max(0, hard)`` because a violated station always exceeds it,
        so the same exact value certifies feasibility here.
        """
        return float(
            max(
                (term["margin"] - minima[term["group"].label]) / term["length_scale"]
                for term in self.group_fields
            )
        )

    def hard_row_value(self) -> float:
        """Hard signed row value from measured proxy minima (no smooth row or gradient)."""
        return self._row_value(self.per_group_proxy_min_clearance_m())

    def row_values(self) -> tuple[float, float]:
        """Smooth and hard signed row values from the measured proxy minima (no gradient)."""
        minima = self.per_group_proxy_min_clearance_m()
        return self._smooth_row_value(), self._row_value(minima)

    def alm_row(self) -> tuple[float, np.ndarray, float, float]:
        minima = self.per_group_proxy_min_clearance_m()
        hard = self._row_value(minima)
        return (
            self._smooth_row_value(),
            np.asarray(self._smooth_row_gradient(), dtype=np.float64),
            hard,
            hard,
        )

    return_fn_map = {"J": J, "dJ": dJ}


class CurveVesselWallBand(Optimizable):
    """Vessel-wall band row on the Type KK station envelope.

    ``legacy_band`` proximity (no arclength attraction and no exploit side).
    Without a clearance contract the row is the donor's
    ``_vessel_clearance_residuals`` legacy map: the soft maximum over the eight
    corner clearances of every station, each shortfall ``(d_min - corner) /
    d_min``. With a contract the row keeps the per-station envelope lower bound
    and the contract's fixed length scale. ``J``/``dJ`` are the donor's
    ``vessel_wall_band_pure`` avoid side: the uniform mean squared corner
    shortfall divided by the length scale squared (``d_min**2`` without a
    contract), exactly 0 with a zero gradient when every corner keeps the
    margin. ``reference_length_m`` is the frozen total chord length, kept for
    provenance with the legacy band.
    """

    def __init__(
        self,
        curves,
        half_w,
        half_d,
        minimum_clearance,
        winding_r0,
        vessel_r0,
        vessel_minor_radius,
        *,
        clearance_contract: _ClearanceContract | None = None,
        reference_length_m: float | None = None,
    ) -> None:
        self.curves = _checked_curve_sequence(curves)
        self.half_w = _checked_positive("half_w", half_w)
        self.half_d = _checked_positive("half_d", half_d)
        self.minimum_clearance = _checked_positive("minimum_clearance", minimum_clearance)
        self._winding_r0_fallback = _checked_real("winding_r0", winding_r0)
        self.vessel_r0 = _checked_positive("vessel_r0", vessel_r0)
        self.vessel_minor_radius = _checked_positive("vessel_minor_radius", vessel_minor_radius)
        if self.minimum_clearance >= self.vessel_minor_radius:
            raise ValueError("minimum_clearance must be smaller than the vessel minor radius")
        self.clearance_contract = clearance_contract
        if clearance_contract is None:
            self.margin = self.minimum_clearance
            self.length_scale_m = self.minimum_clearance
            self.normalization_version = "legacy_margin_v0"
            self._row_part_value_jax = _vessel_corner_part_value_jax
            self._row_part_grad_jax = _vessel_corner_part_grad_jax
            self._row_samples_per_station = 8
        else:
            if not isinstance(clearance_contract, _ClearanceContract):
                raise ValueError("clearance_contract must be a _ClearanceContract")
            self.margin = clearance_contract.effective_margin_m
            self.length_scale_m = clearance_contract.length_scale_m
            self.normalization_version = "fixed_scale_v1"
            self._row_part_value_jax = _vessel_part_value_jax
            self._row_part_grad_jax = _vessel_part_grad_jax
            self._row_samples_per_station = 1
        if reference_length_m is None:
            self.reference_length_m = sum(
                float(
                    np.linalg.norm(
                        np.roll(np.asarray(curve.gamma()), -1, axis=0) - np.asarray(curve.gamma()),
                        axis=1,
                    ).sum()
                )
                for curve in self.curves
            )
            if not math.isfinite(self.reference_length_m) or self.reference_length_m <= 0.0:
                raise ValueError("reference_length_m must be finite and positive")
        else:
            self.reference_length_m = _checked_positive("reference_length_m", reference_length_m)
        self.proximity_mode = "legacy_band"
        self.vessel_geometry_version = "station_box_edges_semiconvex_v2"
        self._parts = None
        self._value = None
        self._temperature = 0.01
        self._penalty_cache = None
        self._per_group_minima_cache = None
        super().__init__(depends_on=list(self.curves))

    @property
    def winding_r0(self) -> float:
        return self._winding_r0_fallback

    def live_winding_r0(self) -> float:
        return live_winding_r0(self.curves, self._winding_r0_fallback)

    def recompute_bell(self, parent=None) -> None:
        self._parts = None
        self._value = None
        self._penalty_cache = None
        self._per_group_minima_cache = None

    def _part_values(self):
        if self._parts is None:
            winding = self.live_winding_r0()
            sample_count = (
                sum(len(curve.gamma()) for curve in self.curves)
                * self._row_samples_per_station
            )
            self._temperature = 0.01 / max(np.log(max(sample_count, 1)), 1.0)
            values = np.asarray(
                [
                    float(
                        self._row_part_value_jax(
                            jnp.asarray(curve.gamma()),
                            winding,
                            self.half_w,
                            self.half_d,
                            self.margin,
                            self.vessel_r0,
                            self.vessel_minor_radius,
                            self.length_scale_m,
                            self._temperature,
                        )
                    )
                    for curve in self.curves
                ],
                dtype=np.float64,
            )
            self._parts = values
        return self._parts

    def _smooth_row_value(self) -> float:
        if self._value is None:
            values = self._part_values()
            self._value = float(self._temperature * logsumexp(values / self._temperature))
        return self._value

    @derivative_dec
    def _smooth_row_gradient(self):
        values = self._part_values()
        value = self._smooth_row_value()
        weights = np.exp((values - value) / self._temperature)
        winding = self.live_winding_r0()
        gamma_partials = [np.zeros_like(curve.gamma()) for curve in self.curves]
        frame_partial = 0.0
        for index, (weight, curve) in enumerate(zip(weights, self.curves)):
            if weight == 0.0:
                continue
            gamma_partial, r0_partial = self._row_part_grad_jax(
                jnp.asarray(curve.gamma()),
                winding,
                self.half_w,
                self.half_d,
                self.margin,
                self.vessel_r0,
                self.vessel_minor_radius,
                self.length_scale_m,
                self._temperature,
            )
            gamma_partials[index] += weight * np.asarray(gamma_partial)
            frame_partial += weight * float(r0_partial)
        return _assemble_gradient(self.curves, gamma_partials, frame_partial)

    def _penalty_values(self):
        if self._penalty_cache is None:
            winding = self.live_winding_r0()
            self._penalty_cache = np.asarray(
                [
                    float(
                        _vessel_wall_band_value_jax(
                            jnp.asarray(curve.gamma()),
                            winding,
                            self.half_w,
                            self.half_d,
                            self.vessel_r0,
                            self.vessel_minor_radius,
                            self.margin,
                            self.length_scale_m,
                        )
                    )
                    for curve in self.curves
                ],
                dtype=np.float64,
            )
        return self._penalty_cache

    def J(self) -> float:
        return float(np.sum(self._penalty_values()))

    @derivative_dec
    def dJ(self):
        values = self._penalty_values()
        winding = self.live_winding_r0()
        gamma_partials = [np.zeros_like(curve.gamma()) for curve in self.curves]
        frame_partial = 0.0
        for index, (value, curve) in enumerate(zip(values, self.curves)):
            if value == 0.0:
                continue
            gamma_partial, r0_partial = _vessel_wall_band_grad_jax(
                jnp.asarray(curve.gamma()),
                winding,
                self.half_w,
                self.half_d,
                self.vessel_r0,
                self.vessel_minor_radius,
                self.margin,
                self.length_scale_m,
            )
            gamma_partials[index] += np.asarray(gamma_partial)
            frame_partial += float(r0_partial)
        return _assemble_gradient(self.curves, gamma_partials, frame_partial)

    def per_group_proxy_min_clearance_m(self) -> Mapping[str, float]:
        winding = self.live_winding_r0()
        scan_fn = _vessel_group_min_distances
        cached = self._per_group_minima_cache
        if cached is not None and cached[0] == winding and cached[1] is scan_fn:
            return cached[2]
        minima = scan_fn(
            self.curves,
            winding,
            self.half_w,
            self.half_d,
            self.vessel_r0,
            self.vessel_minor_radius,
            corner_based=self.clearance_contract is None,
        )
        if minima.shape != (1,):
            raise ValueError("shortest-distance function returned the wrong group count")
        result = MappingProxyType({"vessel": float(minima[0])})
        self._per_group_minima_cache = (winding, scan_fn, result)
        return result

    def proxy_min_clearance_m(self) -> float:
        return self.per_group_proxy_min_clearance_m()["vessel"]

    def _row_value(self, minima: Mapping[str, float]) -> float:
        return float((self.margin - minima["vessel"]) / self.length_scale_m)

    def hard_row_value(self) -> float:
        """Hard signed row value from measured proxy minima (no smooth row or gradient)."""
        return self._row_value(self.per_group_proxy_min_clearance_m())

    def row_values(self) -> tuple[float, float]:
        """Smooth and hard signed row values from the measured proxy minima (no gradient)."""
        minima = self.per_group_proxy_min_clearance_m()
        return self._smooth_row_value(), self._row_value(minima)

    def alm_row(self) -> tuple[float, np.ndarray, float, float]:
        minima = self.per_group_proxy_min_clearance_m()
        hard = self._row_value(minima)
        return (
            self._smooth_row_value(),
            np.asarray(self._smooth_row_gradient(), dtype=np.float64),
            hard,
            hard,
        )

    return_fn_map = {"J": J, "dJ": dJ}


def _finite_or_none(value: float | None) -> float | None:
    if value is None or not math.isfinite(float(value)):
        return None
    return float(value)


def keepout_results_fields(
    loaded: LoadedKeepout | None, term: KeepoutTerm | None
) -> dict[str, object]:
    """Results keys for the loaded keep-out, with no paths and PROXY wording."""
    fields: dict[str, object] = {
        "HARDWARE_KEEPOUT_BACKEND": "none",
        "HARDWARE_KEEPOUT_EXPORT_SHA256": None,
        "HARDWARE_KEEPOUT_GLB_SHA256": None,
        "HARDWARE_KEEPOUT_GLB_VERIFIED": None,
        "HARDWARE_SDF_CLEARANCE_POLICY": None,
        "HARDWARE_SDF_EVIDENCE_STATUS": None,
        "HARDWARE_KEEPOUT_REQUIRED_CLEARANCE_M": None,
        "HARDWARE_KEEPOUT_PROXY_MIN_CLEARANCE_M": None,
        "HARDWARE_KEEPOUT_PROXY_MIN_CLEARANCE_BY_GROUP_M": None,
    }
    if loaded is None:
        return fields
    fields.update(
        {
            "HARDWARE_KEEPOUT_BACKEND": loaded.backend,
            "HARDWARE_KEEPOUT_EXPORT_SHA256": loaded.export_sha256,
            "HARDWARE_KEEPOUT_GLB_SHA256": loaded.glb.sha256,
            "HARDWARE_KEEPOUT_GLB_VERIFIED": loaded.glb.verified,
            "HARDWARE_SDF_CLEARANCE_POLICY": loaded.clearance_policy,
            "HARDWARE_SDF_EVIDENCE_STATUS": loaded.evidence_status,
            "HARDWARE_KEEPOUT_REQUIRED_CLEARANCE_M": loaded.required_clearance_m,
        }
    )
    if term is not None:
        by_group = term.per_group_proxy_min_clearance_m()
        fields["HARDWARE_KEEPOUT_PROXY_MIN_CLEARANCE_BY_GROUP_M"] = {
            label: _finite_or_none(value) for label, value in by_group.items()
        }
        fields["HARDWARE_KEEPOUT_PROXY_MIN_CLEARANCE_M"] = _finite_or_none(
            min(by_group.values())
        )
    return fields


def add_keepout_arguments(parser: argparse.ArgumentParser, *, stage: constraint_table.Stage) -> None:
    """Add the keep-out flags that read for ``stage``.

    Single stage adds the policy, agreement, required-clearance and vessel
    clearance flags; Stage 2 keeps only the six flags its route reads.
    """
    if stage not in ("stage2", "single_stage"):
        raise ValueError(f"stage must be 'stage2' or 'single_stage'; got {stage!r}")
    parser.add_argument(
        "--hardware-keepout-backend",
        choices=schema.KEEPOUT_BACKENDS,
        default="none",
        help="keep-out backend; none disables the hardware term",
    )
    parser.add_argument(
        "--hardware-keepout-json",
        type=Path,
        default=None,
        metavar="PATH",
        help="point-cloud export (required for backend point_cloud)",
    )
    parser.add_argument(
        "--hardware-keepout-sdf-manifest",
        type=Path,
        default=None,
        metavar="PATH",
        help="SDF manifest (required for backend sdf)",
    )
    parser.add_argument(
        "--hardware-keepout-glb",
        type=Path,
        default=None,
        metavar="PATH",
        help="optional GLB whose sha256 must match the export",
    )
    if stage == "single_stage":
        parser.add_argument(
            "--hardware-keepout-sdf-clearance-policy",
            choices=schema.CLEARANCE_POLICIES,
            default="validated",
            help="SDF margin policy",
        )
        parser.add_argument(
            "--hardware-keepout-agreement-file",
            type=Path,
            default=None,
            metavar="PATH",
            help="JSON agreement entries keyed by export sha256 (private data)",
        )
        parser.add_argument(
            "--hardware-keepout-required-clearance-mm",
            type=float,
            default=None,
            metavar="MM",
            help="required proxy clearance in millimetres",
        )
    parser.add_argument(
        "--hardware-keepout-weight",
        type=float,
        default=1000.0,
        help="hardware keep-out report weight (finite, >= 0)",
    )
    parser.add_argument(
        "--vessel-keepout-weight",
        type=float,
        default=1000.0,
        help="vessel-wall report weight (finite, >= 0)",
    )
    if stage == "single_stage":
        parser.add_argument(
            "--vessel-keepout-clearance",
            type=float,
            default=None,
            metavar="M",
            help="vessel-wall standoff in metres (default: DeviceSpec safety margin)",
        )


def keepout_config_from_args(
    args: argparse.Namespace,
    *,
    stage: constraint_table.Stage,
    device: constraint_table.DeviceSpec | None,
) -> KeepoutConfig:
    """Build and validate :class:`KeepoutConfig` from parsed keep-out flags."""
    if stage not in ("stage2", "single_stage"):
        raise ValueError(f"stage must be 'stage2' or 'single_stage'; got {stage!r}")
    backend = getattr(args, "hardware_keepout_backend", "none")
    json_path = getattr(args, "hardware_keepout_json", None)
    manifest_path = getattr(args, "hardware_keepout_sdf_manifest", None)
    glb_path = getattr(args, "hardware_keepout_glb", None)
    if stage == "single_stage":
        policy = getattr(args, "hardware_keepout_sdf_clearance_policy", "validated")
        agreement_path = getattr(args, "hardware_keepout_agreement_file", None)
        required_mm = getattr(args, "hardware_keepout_required_clearance_mm", None)
        allow_off_spec = getattr(args, "allow_off_spec", False)
    else:
        policy = "validated"
        agreement_path = None
        required_mm = None
        allow_off_spec = False
    if backend == "none":
        for name, value in (
            ("--hardware-keepout-json", json_path),
            ("--hardware-keepout-sdf-manifest", manifest_path),
            ("--hardware-keepout-glb", glb_path),
            ("--hardware-keepout-required-clearance-mm", required_mm),
            ("--hardware-keepout-agreement-file", agreement_path),
        ):
            if value is not None:
                raise ValueError(f"{name} is not read for backend 'none'")
        if policy != "validated":
            raise ValueError(
                f"--hardware-keepout-sdf-clearance-policy {policy!r} is not read for backend 'none'"
            )
    elif backend == "point_cloud":
        if manifest_path is not None:
            raise ValueError(
                "--hardware-keepout-sdf-manifest is not read for backend 'point_cloud'"
            )
        if policy != "validated":
            raise ValueError(
                f"--hardware-keepout-sdf-clearance-policy {policy!r} is not read for backend 'point_cloud'"
            )
        if json_path is None:
            raise ValueError("--hardware-keepout-json is required for backend 'point_cloud'")
    elif backend == "sdf":
        if json_path is not None:
            raise ValueError("--hardware-keepout-json is not read for backend 'sdf'")
        if manifest_path is None:
            raise ValueError("--hardware-keepout-sdf-manifest is required for backend 'sdf'")
    else:
        raise ValueError(f"unsupported hardware keep-out backend {backend!r}")
    required_m = None if required_mm is None else 1.0e-3 * _checked_positive(
        "--hardware-keepout-required-clearance-mm", required_mm
    )
    if stage == "single_stage":
        vessel_clearance = constraint_table.device_default(
            getattr(args, "vessel_keepout_clearance", None),
            device,
            "hardware_keepout_safety_margin_m",
            feature="--vessel-keepout-clearance",
        )
    else:
        vessel_clearance = constraint_table.device_default(
            None,
            device,
            "hardware_keepout_safety_margin_m",
            feature="--vessel-keepout-clearance",
        )
    agreements = schema.EXPORT_AGREEMENTS
    if agreement_path is not None:
        agreements = schema.merge_agreements(agreements, schema.load_agreement_file(agreement_path))
    export_path = json_path if backend == "point_cloud" else manifest_path if backend == "sdf" else None
    return KeepoutConfig(
        backend=backend,
        export_path=export_path,
        glb_path=glb_path,
        clearance_policy=policy,
        required_clearance_m=required_m,
        weight=getattr(args, "hardware_keepout_weight", 1000.0),
        vessel_weight=getattr(args, "vessel_keepout_weight", 1000.0),
        vessel_clearance_m=float(vessel_clearance),
        allow_off_spec=allow_off_spec,
        agreements=agreements,
    )
