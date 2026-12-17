"""Single-stage coils-plus-Boozer-surface objective, ALM rows and state.

The problem owns the packet's coils, one least-squares vacuum Boozer surface,
the weighted penalty terms and the raw rows of the augmented Lagrangian. It is
not thread-safe. Lengths are metres, currents amperes, angles radians.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import math
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

import numpy as np
from jax import grad

import alm_adapter
import coil_terms
import constraint_table
import handoff
import keepout
import stage2_objectives
from simsopt._core import Optimizable
from simsopt._core.derivative import Derivative, derivative_dec
from simsopt._core.optimizable import load
from simsopt.field import BiotSavart
from simsopt.geo import SurfaceXYZTensorFourier, Volume
from simsopt.geo.boozersurface import BoozerSurface
from simsopt.geo.curveobjectives import CurveLength, LpCurveCurvature
from simsopt.geo.jit import jit
from simsopt.geo.signed_constraints import (
    smooth_max_curvature_signed_constraint,
    smooth_min_curve_curve_signed_constraint,
    smooth_min_curve_self_signed_constraint,
    soft_min_pair_distance,
    surface_dgamma_by_dcoeff_derivative,
)
from simsopt.geo.surfaceobjectives import (
    Iotas,
    MajorRadius,
    MinorRadius,
    NonQuasiSymmetricRatio,
    _boozer_plu_or_none,
    _boozer_residual_dJ_by_dB,
    _nan_boozer_derivative,
    boozer_lsqgrad_dcoils_vjp,
    boozer_surface_residual_dB,
)
from simsopt.objectives.utilities import QuadraticPenalty, forward_backward

_TERM_NAMES = (
    "res",
    "iotas",
    "qs",
    "length",
    "cc",
    "cs",
    "curvature",
    "poloidal",
    "width",
    "selfint",
    "self_envelope",
    "hardware_keepout",
    "vessel_keepout",
)
# The donor's ALM base is the seed-normalized QS term plus the residual, iota
# and self-envelope penalties. Length is not in it: the donor base carried only
# the max-length penalty and refused any nonzero --length-weight under ALM, so
# that term was always zero there. The coil-length limits are the
# coil_length_upper_bound and coil_length_min rows; the penalty route keeps the
# weighted length term below.
_BASE_TERM_NAMES = ("qs", "res", "iotas", "self_envelope")
_POSITIVE_MIN = 1e-12
_POSITIVE_MAX = 1e6
_QS_SDIM = 20
_WINDING_FREE_MAX = 16


@dataclasses.dataclass(frozen=True)
class WindingSurfaceFreedom:
    """Winding-surface modes the single-stage optimizer may vary.

    ``mpol`` and ``ntor`` free the shape modes in that window (the size modes
    are governed by ``r0`` and ``minor``); ``r0`` frees ``rc(0,0)`` and
    ``minor`` frees ``rc(1,0)`` and ``zs(1,0)``. The device's radius
    limits apply to each freed size coefficient in metres.
    """

    mpol: int
    ntor: int
    r0: bool
    minor: bool

    def __post_init__(self) -> None:
        _int_value("winding_surface_free.mpol", self.mpol, 0, _WINDING_FREE_MAX)
        _int_value("winding_surface_free.ntor", self.ntor, 0, _WINDING_FREE_MAX)
        _bool_value("winding_surface_free.r0", self.r0)
        _bool_value("winding_surface_free.minor", self.minor)


@dataclasses.dataclass(frozen=True)
class SingleStageSettings:
    """Every objective input the single-stage driver resolves from its CLI.

    Built by :func:`single_stage_settings_from_args`; all ranges and weights are
    validated here. ``thresholds`` holds the static ALM row limits keyed by row
    name; the four LCFS limits are live and are not stored.
    """

    nphi: int
    ntheta: int
    mpol: int
    ntor: int
    vol_target: float
    constraint_weight: float
    iota_target: float | None
    boozer_stage: str
    chord_newton_warmstart: bool
    weights: Mapping[str, float]
    thresholds: Mapping[str, float]
    curvature_p_norm: int
    lcfs_constraint_mode: str
    winding_surface_free: WindingSurfaceFreedom
    banana_surf_radius_m: float
    banana_surf_major_radius_m: float
    banana_current_max_A: float
    hold_banana_current: bool
    smoothing: Mapping[str, float]
    keepout: keepout.LoadedKeepout | None
    vessel_keepout_clearance_m: float
    allow_off_spec: bool
    device: constraint_table.DeviceSpec

    def __post_init__(self) -> None:
        _int_value("nphi", self.nphi, 8, 4096)
        _int_value("ntheta", self.ntheta, 8, 4096)
        _int_value("mpol", self.mpol, 1, 64)
        _int_value("ntor", self.ntor, 0, 64)
        _positive_value("vol_target", self.vol_target)
        _positive_value("constraint_weight", self.constraint_weight)
        if self.iota_target is not None:
            target = _real_value("iota_target", self.iota_target)
            if target == 0.0:
                raise ValueError("iota_target must be nonzero")
        if self.boozer_stage not in ("initial", "final"):
            raise ValueError(
                f"boozer_stage must be 'initial' or 'final'; got {self.boozer_stage!r}"
            )
        _bool_value("chord_newton_warmstart", self.chord_newton_warmstart)
        if not isinstance(self.weights, Mapping):
            raise ValueError("weights must be a mapping")
        if set(self.weights) != set(_TERM_NAMES):
            raise ValueError(f"weights must have exactly the keys {_TERM_NAMES}")
        object.__setattr__(
            self,
            "weights",
            {name: _nonnegative_value(f"weights[{name!r}]", self.weights[name]) for name in _TERM_NAMES},
        )
        if not isinstance(self.thresholds, Mapping):
            raise ValueError("thresholds must be a mapping")
        checked_thresholds = {}
        for name, value in self.thresholds.items():
            if name not in constraint_table.CONSTRAINT_ROWS:
                raise ValueError(f"thresholds: {name!r} is not a constraint row")
            checked_thresholds[name] = _positive_value(f"thresholds[{name!r}]", value)
        required = {
            "coil_coil_spacing",
            "coil_surface_spacing",
            "max_curvature",
            "coil_length_upper_bound",
            "coil_length_min",
            "poloidal_extent",
            "width_min",
            "width_max",
            "self_intersect",
            "banana_current_upper_bound",
            "vessel_wall_band",
        }
        if self.keepout is not None:
            required.add("hardware_keepout")
        missing = sorted(required - set(checked_thresholds))
        if missing:
            raise ValueError(f"thresholds is missing rows {missing}")
        object.__setattr__(self, "thresholds", checked_thresholds)
        _int_value("curvature_p_norm", self.curvature_p_norm, 1, 16)
        if self.lcfs_constraint_mode not in ("centered", "edge_envelope"):
            raise ValueError(
                "lcfs_constraint_mode must be 'centered' or 'edge_envelope'; "
                f"got {self.lcfs_constraint_mode!r}"
            )
        if not isinstance(self.winding_surface_free, WindingSurfaceFreedom):
            raise ValueError("winding_surface_free must be a WindingSurfaceFreedom")
        _positive_value("banana_surf_radius_m", self.banana_surf_radius_m)
        _positive_value("banana_surf_major_radius_m", self.banana_surf_major_radius_m)
        _positive_value("banana_current_max_A", self.banana_current_max_A)
        _bool_value("hold_banana_current", self.hold_banana_current)
        if not isinstance(self.smoothing, Mapping) or set(self.smoothing) != {
            "distance",
            "curvature",
        }:
            raise ValueError("smoothing must have exactly the keys 'distance' and 'curvature'")
        object.__setattr__(
            self,
            "smoothing",
            {
                name: _positive_value(f"smoothing[{name!r}]", self.smoothing[name])
                for name in ("distance", "curvature")
            },
        )
        if self.keepout is not None and not isinstance(self.keepout, keepout.LoadedKeepout):
            raise ValueError("keepout must be a keepout.LoadedKeepout or None")
        _positive_value("vessel_keepout_clearance_m", self.vessel_keepout_clearance_m)
        _bool_value("allow_off_spec", self.allow_off_spec)
        if not isinstance(self.device, constraint_table.DeviceSpec):
            raise ValueError("device must be a constraint_table.DeviceSpec")


def _real_value(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a real number; got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite; got {value!r}")
    return number


def _positive_value(name: str, value: object) -> float:
    number = _real_value(name, value)
    if not _POSITIVE_MIN <= number <= _POSITIVE_MAX:
        raise ValueError(f"{name} must lie in [1e-12, 1e6]; got {value!r}")
    return number


def _nonnegative_value(name: str, value: object) -> float:
    number = _real_value(name, value)
    if number < 0.0:
        raise ValueError(f"{name} must be >= 0; got {value!r}")
    return number


def _int_value(name: str, value: object, low: int, high: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an int; got {value!r}")
    number = int(value)
    if not low <= number <= high:
        raise ValueError(f"{name} must lie in [{low}, {high}]; got {value!r}")
    return number


def _bool_value(name: str, value: object) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a bool; got {value!r}")
    return value


def _arg(args: argparse.Namespace, name: str):
    """The parser attribute ``name``; a missing attribute names its flag."""
    try:
        return getattr(args, name)
    except AttributeError:
        flag = f"--{name.replace('_', '-')}"
        raise ValueError(f"{flag} is missing from args") from None


def _device_default(args, dest: str, device, field: str, flag: str):
    value = _arg(args, dest)
    if value is not None:
        return _real_value(flag, value)
    if device is None:
        raise ValueError(f"--device-spec is required for {flag}")
    if field not in constraint_table.DEVICE_SPEC_FIELDS:
        raise ValueError(f"{field!r} is not a DeviceSpec field; --device-spec is required for {flag}")
    return float(getattr(device, field))


def single_stage_settings_from_args(
    args: argparse.Namespace,
    packet: handoff.ResumePacket,
    keepout_loaded: keepout.LoadedKeepout | None,
    *,
    device,
) -> SingleStageSettings:
    """Resolve and validate every single-stage CLI setting.

    Device-defaulted flags fall back to ``device``; a missing DeviceSpec raises
    ``ValueError`` naming the flag. ``--iota-target`` defaults to the packet's
    solved iota. Off-spec rules: a packet with ``WOUT_OFF_SPEC`` needs
    ``allow_off_spec`` and a banana current cap above the DeviceSpec limit needs
    it too.
    """
    if not isinstance(packet, handoff.ResumePacket):
        raise ValueError("packet must be a handoff.ResumePacket")
    if not isinstance(device, constraint_table.DeviceSpec):
        raise ValueError("device must be a constraint_table.DeviceSpec")
    allow_off_spec = _bool_value("--allow-off-spec", _arg(args, "allow_off_spec"))
    if packet.wout_off_spec and not allow_off_spec:
        raise ValueError("--allow-off-spec is required for a WOUT_OFF_SPEC packet")
    nphi = _int_value("--nphi", _arg(args, "nphi"), 8, 4096)
    ntheta = _int_value("--ntheta", _arg(args, "ntheta"), 8, 4096)
    mpol = _int_value("--mpol", _arg(args, "mpol"), 1, 64)
    ntor = _int_value("--ntor", _arg(args, "ntor"), 0, 64)
    vol_target = _device_default(args, "vol_target", device, "volume_target_m3", "--vol-target")
    constraint_weight = _positive_value(
        "--constraint-weight", _arg(args, "constraint_weight")
    )
    iota_target_value = _arg(args, "iota_target")
    iota_target = None if iota_target_value is None else _real_value(
        "--iota-target", iota_target_value
    )
    if iota_target == 0.0:
        raise ValueError("--iota-target must be nonzero")
    if iota_target is None:
        iota_target = packet.iota
    boozer_stage = _arg(args, "boozer_stage")
    if boozer_stage not in ("initial", "final"):
        raise ValueError(f"--boozer-stage must be 'initial' or 'final'; got {boozer_stage!r}")
    chord = _bool_value(
        "--boozer-chord-newton-warmstart",
        _arg(args, "boozer_chord_newton_warmstart"),
    )
    offgrid = _real_value(
        "--offgrid-flux-surface-max-bn-over-b",
        _arg(args, "offgrid_flux_surface_max_bn_over_b"),
    )
    if not _POSITIVE_MIN <= offgrid <= 1.0:
        raise ValueError(
            "--offgrid-flux-surface-max-bn-over-b must lie in [1e-12, 1]; got "
            f"{offgrid!r}"
        )
    banana_surf_radius_flag = _arg(args, "banana_surf_radius")
    if banana_surf_radius_flag is None:
        banana_surf_radius = packet.banana_surf_radius_m
    else:
        banana_surf_radius = _positive_value("--banana-surf-radius", banana_surf_radius_flag)
        if abs(banana_surf_radius - packet.banana_surf_radius_m) > 1e-12:
            raise ValueError(
                "--banana-surf-radius must equal the packet banana_surf_radius "
                f"{packet.banana_surf_radius_m!r} m"
            )
    banana_surf_major = _device_default(
        args,
        "banana_surf_major_radius",
        device,
        "winding_surface_major_radius_m",
        "--banana-surf-major-radius",
    )
    free = WindingSurfaceFreedom(
        mpol=_int_value(
            "--winding-surface-free-mpol", _arg(args, "winding_surface_free_mpol"), 0, 16
        ),
        ntor=_int_value(
            "--winding-surface-free-ntor", _arg(args, "winding_surface_free_ntor"), 0, 16
        ),
        r0=_bool_value(
            "--winding-surface-free-r0", _arg(args, "winding_surface_free_r0")
        ),
        minor=_bool_value(
            "--winding-surface-free-minor",
            _arg(args, "winding_surface_free_minor"),
        ),
    )
    lcfs_mode = _arg(args, "lcfs_constraint_mode")
    if lcfs_mode not in ("centered", "edge_envelope"):
        raise ValueError(
            "--lcfs-constraint-mode must be 'centered' or 'edge_envelope'; got "
            f"{lcfs_mode!r}"
        )
    cc_dist = _device_default(
        args, "cc_dist", device, "coil_coil_min_dist_m", "--cc-dist"
    )
    cs_dist = _device_default(
        args, "cs_dist", device, "coil_plasma_min_dist_m", "--cs-dist"
    )
    curvature_value = _arg(args, "curvature_threshold")
    curvature_threshold = (
        device.max_curvature_inv_m
        if curvature_value is None
        else _positive_value("--curvature-threshold", curvature_value)
    )
    length_value = _arg(args, "length_target")
    length_target = (
        _device_default(args, "length_target", device, "coil_length_target_m", "--length-target")
        if length_value is None
        else _positive_value("--length-target", length_value)
    )
    if length_target > device.coil_length_hard_limit_m:
        raise ValueError(
            "--length-target must not exceed the DeviceSpec coil length hard limit; "
            f"got {length_target!r} m"
        )
    poloidal = _device_default(
        args,
        "single_stage_poloidal_threshold_rad",
        device,
        "poloidal_extent_half_width_rad",
        "--single-stage-poloidal-threshold-rad",
    )
    if not 0.0 < poloidal <= math.pi:
        raise ValueError(
            "--single-stage-poloidal-threshold-rad must lie in (0, pi]; got "
            f"{poloidal!r}"
        )
    width_min = _device_default(
        args,
        "single_stage_width_min_threshold",
        device,
        "width_min_m",
        "--single-stage-width-min-threshold",
    )
    width_max = _device_default(
        args,
        "single_stage_width_max_threshold",
        device,
        "width_max_m",
        "--single-stage-width-max-threshold",
    )
    if width_min >= width_max:
        raise ValueError(
            "--single-stage-width-min-threshold must be below the maximum; got "
            f"{width_min!r} >= {width_max!r}"
        )
    banana_max_value = _arg(args, "banana_current_max_A")
    banana_current_max = (
        float(device.banana_current_hard_limit_a)
        if banana_max_value is None
        else _positive_value("--banana-current-max-A", banana_max_value)
    )
    if banana_current_max > device.banana_current_hard_limit_a and not allow_off_spec:
        raise ValueError(
            "--banana-current-max-A exceeds the DeviceSpec banana current hard limit; "
            "pass --allow-off-spec to accept it"
        )
    hold_current = _bool_value(
        "--single-stage-hold-banana-current",
        _arg(args, "single_stage_hold_banana_current"),
    )
    config = keepout.keepout_config_from_args(args, stage="single_stage", device=device)
    weight_flags = {
        "res": "res_weight",
        "iotas": "iotas_weight",
        "qs": "single_stage_qs_weight",
        "length": "length_weight",
        "cc": "cc_weight",
        "cs": "cs_weight",
        "curvature": "curvature_weight",
        "poloidal": "single_stage_poloidal_weight",
        "width": "single_stage_width_weight",
        "selfint": "single_stage_selfint_weight",
        "self_envelope": "single_stage_self_envelope_weight",
    }
    weights = {
        name: _nonnegative_value(
            f"--{dest.replace('_', '-')}", _arg(args, dest)
        )
        for name, dest in weight_flags.items()
    }
    weights["hardware_keepout"] = _nonnegative_value(
        "hardware_keepout_weight", config.weight
    )
    weights["vessel_keepout"] = _nonnegative_value(
        "vessel_keepout_weight", config.vessel_weight
    )
    curvature_p = _int_value(
        "--curvature-p-norm", _arg(args, "curvature_p_norm"), 1, 16
    )
    vessel_clearance = _positive_value(
        "vessel_keepout_clearance_m", config.vessel_clearance_m
    )
    if keepout_loaded is not None and not isinstance(keepout_loaded, keepout.LoadedKeepout):
        raise ValueError("keepout must be a keepout.LoadedKeepout or None")
    thresholds = {
        "coil_coil_spacing": _positive_value("--cc-dist", cc_dist),
        "coil_surface_spacing": _positive_value("--cs-dist", cs_dist),
        "max_curvature": _positive_value("--curvature-threshold", curvature_threshold),
        "coil_length_upper_bound": _positive_value("--length-target", length_target),
        "coil_length_min": _positive_value(
            "coil_length_min", device.coil_length_min_fraction * length_target
        ),
        "poloidal_extent": _positive_value(
            "--single-stage-poloidal-threshold-rad", poloidal
        ),
        "width_min": _positive_value("--single-stage-width-min-threshold", width_min),
        "width_max": _positive_value("--single-stage-width-max-threshold", width_max),
        "self_intersect": _positive_value(
            "self_intersect", device.single_filament_min_bend_radius_m
        ),
        "banana_current_upper_bound": _positive_value(
            "--banana-current-max-A", banana_current_max
        ),
        "vessel_wall_band": vessel_clearance,
    }
    if keepout_loaded is not None:
        margins = keepout_loaded.group_margins_m
        required = keepout_loaded.required_clearance_m
        if required is None:
            required = min(margins.values())
        thresholds["hardware_keepout"] = _positive_value(
            "hardware_keepout", required
        )
    smoothing = {
        "distance": _positive_value(
            "--alm-distance-smoothing", _arg(args, "alm_distance_smoothing")
        ),
        "curvature": _positive_value(
            "--alm-curvature-smoothing", _arg(args, "alm_curvature_smoothing")
        ),
    }
    return SingleStageSettings(
        nphi=nphi,
        ntheta=ntheta,
        mpol=mpol,
        ntor=ntor,
        vol_target=vol_target,
        constraint_weight=constraint_weight,
        iota_target=iota_target,
        boozer_stage=boozer_stage,
        chord_newton_warmstart=chord,
        weights=weights,
        thresholds=thresholds,
        curvature_p_norm=curvature_p,
        lcfs_constraint_mode=lcfs_mode,
        winding_surface_free=free,
        banana_surf_radius_m=banana_surf_radius,
        banana_surf_major_radius_m=banana_surf_major,
        banana_current_max_A=banana_current_max,
        hold_banana_current=hold_current,
        smoothing=smoothing,
        keepout=keepout_loaded,
        vessel_keepout_clearance_m=vessel_clearance,
        allow_off_spec=allow_off_spec,
        device=device,
    )


@dataclasses.dataclass(frozen=True)
class SurfaceSolveReport:
    """Outcome and chord-Newton counter deltas of one surface solve."""

    success: bool
    iterations: int
    residual_norm: float
    self_intersecting: bool | None
    chord_hits: int
    lbfgs_fallbacks: int
    abort_reasons: Mapping[str, int]


@dataclasses.dataclass(frozen=True)
class LastEvaluation:
    """Read-only readout of the most recent public evaluation.

    ``value`` and ``grad`` are NaN on a failed solve or a rejected trial;
    ``thresholds`` and ``term_values`` are immutable copies keyed by row and
    term name. ``report`` is the solve's own report. ``rejection_reason`` is the
    ``reject_solved`` reason or None. ``hard_row_values`` maps row names to the
    hard signed row values when requested or computed by ``evaluate_alm_raw``,
    and is None otherwise.
    """

    value: float
    grad: np.ndarray
    thresholds: Mapping[str, float]
    term_values: Mapping[str, float]
    report: SurfaceSolveReport
    rejection_reason: str | None
    hard_row_values: Mapping[str, float] | None


@dataclasses.dataclass(frozen=True)
class OffgridGateResult:
    """Fail-closed 4x off-grid ``max |B.n| / |B|`` gate result."""

    passed: bool
    max_bn_over_b: float


@dataclasses.dataclass(frozen=True)
class _SolveState:
    surface_dofs: np.ndarray
    res: dict[str, object] | None
    need_to_run_code: bool
    chord_cache: tuple[object, ...]


@dataclasses.dataclass(frozen=True)
class _SingleStageSnapshot:
    x: np.ndarray
    solve: _SolveState


@dataclasses.dataclass
class _Term:
    name: str
    weight: float
    objective: Optimizable | None
    scale: float = 1.0

    def value(self) -> float:
        if self.objective is None:
            return 0.0
        return float(self.objective.J()) / self.scale

    def gradient(self, optimizable: Optimizable) -> np.ndarray:
        if self.objective is None:
            return np.zeros(len(optimizable.dof_names))
        derivative = self.objective.dJ(partials=True)
        return np.asarray(derivative(optimizable), dtype=float) / self.scale


@dataclasses.dataclass(frozen=True)
class _Evaluation:
    value: float
    grad: np.ndarray
    base_value: float
    base_grad: np.ndarray
    term_values: dict[str, float]
    report: SurfaceSolveReport
    rows: tuple[np.ndarray, ...] | None
    thresholds: dict[str, float]
    threshold_grads: dict[str, np.ndarray] = dataclasses.field(default_factory=dict)


def _objective_gradient(objective: Optimizable, optimizable: Optimizable) -> np.ndarray:
    derivative = objective.dJ(partials=True)
    return np.asarray(derivative(optimizable), dtype=float)


def _mean_objective(objectives):
    objectives = tuple(objectives)
    if not objectives:
        raise ValueError("objective list must not be empty")
    total = objectives[0]
    for objective in objectives[1:]:
        total = total + objective
    return (1.0 / len(objectives)) * total


def _self_intersect_signed_row(curve, minimum_distance, temperature, optimizable):
    """Self-distance row with the donor's neighbour skip and arc shield, metres."""
    return smooth_min_curve_self_signed_constraint(
        curve,
        minimum_distance,
        coil_terms.self_intersect_neighbor_skip(curve),
        temperature,
        optimizable,
        arc_mask_m=2.0 * float(minimum_distance),
    )


def _live_winding_radii(curves, fallback_major: float, fallback_minor: float):
    for curve in curves:
        source = curve
        seen = set()
        while source is not None and id(source) not in seen:
            seen.add(id(source))
            surface = getattr(source, "surf", None)
            if surface is not None and hasattr(surface, "get_rc"):
                return float(surface.get_rc(0, 0)), float(surface.get_rc(1, 0)), surface
            source = getattr(source, "curve", None)
    return float(fallback_major), float(fallback_minor), None


def _surface_coefficient_gradient(surface, coefficients, optimizable):
    if surface is None:
        return np.zeros(len(optimizable.dof_names))
    names = list(surface.local_full_dof_names)
    local = np.zeros(len(names))
    for name, coefficient in coefficients:
        if name not in names:
            raise ValueError(f"winding surface has no DOF {name!r}")
        local[names.index(name)] += float(coefficient)
    return np.asarray(Derivative({surface: local})(optimizable), dtype=float)


def _hard_curve_curve_signed(curves, minimum_distance: float) -> float:
    points = [np.asarray(curve.gamma(), dtype=float) for curve in curves]
    trees = [coil_terms.point_tree(point) for point in points]
    minima = [
        coil_terms.pairwise_block_min(
            points[index], points[previous], right_tree=trees[previous]
        )
        for index in range(len(points))
        for previous in range(index)
    ]
    if not minima:
        return -float(minimum_distance)
    return float(minimum_distance) - float(min(minima))


def _hard_curve_surface_signed(curves, surface, minimum_distance: float) -> float:
    points, tree = coil_terms.surface_points_and_tree(surface)
    minimum = min(
        coil_terms.pairwise_block_min(
            np.asarray(curve.gamma(), dtype=float), points, right_tree=tree
        )
        for curve in curves
    )
    return float(minimum_distance) - float(minimum)


def _surface_dof_gradient(surface, gamma_gradient, normal_gradient=None) -> np.ndarray:
    """Pull point and normal gradients back to a surface's Fourier coefficients.

    ``gamma_gradient`` is shaped like ``surface.gamma()``; ``normal_gradient``,
    when given, is shaped like ``surface.normal()`` (upstream's area-weighted
    normals, as the curve-surface distance uses them).
    """
    gamma = np.asarray(surface.gamma(), dtype=float)
    local_gamma = np.asarray(gamma_gradient, dtype=float)
    if local_gamma.shape != gamma.shape:
        raise ValueError(
            f"gamma_gradient must have shape {gamma.shape}; got {local_gamma.shape}"
        )
    gradient = np.asarray(surface.dgamma_by_dcoeff_vjp(local_gamma), dtype=float)
    if normal_gradient is not None:
        normal = np.asarray(surface.normal(), dtype=float)
        local_normal = np.asarray(normal_gradient, dtype=float)
        if local_normal.shape != normal.shape:
            raise ValueError(
                f"normal_gradient must have shape {normal.shape}; got {local_normal.shape}"
            )
        gradient = gradient + np.asarray(
            surface.dnormal_by_dcoeff_vjp(local_normal), dtype=float
        )
    return gradient


def _boozer_surface_adjoint_derivative(
    boozer_surface, surface_gradient
) -> Derivative:
    """Surface-coefficient gradient carried to coil DOFs by the solve adjoint.

    The native least-squares solve holds ``g(s(coils), coils) = 0``. Solving the
    transposed system with :func:`forward_backward` and contracting with the
    solve's own VJP gives the surface-response part of ``df/dcoils``, with the
    opposite sign to the direct coil derivative (see ``MajorRadius``).
    """
    res = boozer_surface.res
    if res is None or res.get("PLU") is None or "vjp" not in res:
        raise ValueError("the Boozer surface has no least-squares solve adjoint")
    surface = boozer_surface.surface
    count = int(np.asarray(surface.get_dofs()).size)
    gradient = np.asarray(surface_gradient, dtype=float)
    if gradient.ndim != 1 or gradient.size != count:
        raise ValueError(
            f"surface_gradient must have shape ({count},); got {gradient.shape}"
        )
    P, L, U = res["PLU"]
    adjoint = np.zeros(int(L.shape[0]))
    adjoint[:count] = gradient
    adjoint = forward_backward(P, L, U, adjoint)
    return res["vjp"](
        adjoint, boozer_surface, float(res["iota"]), float(res["G"])
    )


def _curve_surface_pair_state(curves, surface, minimum_distance: float, temperature: float):
    """One coil-to-surface pair search: signed values, derivative and surface gradient.

    Returns ``(smooth_signed_value, derivative, hard_signed_value,
    surface_point_gradient)``. ``derivative`` is the ``Derivative`` of the
    smooth signed value with respect to the curve and surface coefficients, and
    ``surface_point_gradient`` has the shape of ``surface.gamma()``. Both the
    coil gradient and the surface response come from this one pass over the
    pairs.
    """
    threshold = _positive_value("minimum_distance", minimum_distance)
    surface_gamma = np.asarray(surface.gamma(), dtype=float)
    point_sets = [np.asarray(curve.gamma(), dtype=float) for curve in curves]
    surface_index = len(point_sets)
    point_sets.append(surface_gamma.reshape((-1, 3)))
    hard_min, smooth_min, point_gradients = soft_min_pair_distance(
        point_sets,
        [(curve_index, surface_index) for curve_index in range(surface_index)],
        temperature,
    )
    derivative = Derivative({})
    for curve, point_gradient in zip(curves, point_gradients[:surface_index]):
        if np.any(point_gradient):
            derivative = derivative + curve.dgamma_by_dcoeff_vjp(point_gradient)
    surface_point_gradient = np.asarray(
        point_gradients[surface_index], dtype=float
    ).reshape(surface_gamma.shape)
    if np.any(surface_point_gradient):
        derivative = derivative + surface_dgamma_by_dcoeff_derivative(
            surface, surface_point_gradient
        )
    return (
        float(threshold - smooth_min),
        derivative,
        float(threshold - hard_min),
        surface_point_gradient,
    )


def _curve_surface_signed_row(
    curves, surface, minimum_distance, temperature, boozer_surface, optimizable
):
    """Curve-surface ALM row on the live surface, with the surface response.

    The value, hard signal, coil gradient and surface point gradient come from
    one pair search; the gradient adds the surface's response through the
    Boozer solve adjoint to the direct coil part.
    """
    value, derivative, hard, surface_point_gradient = _curve_surface_pair_state(
        curves, surface, minimum_distance, temperature
    )
    if np.size(optimizable.x) == 0:
        gradient = np.zeros(0)
    else:
        gradient = -np.asarray(derivative(optimizable), dtype=float)
    surface_gradient = _surface_dof_gradient(surface, surface_point_gradient)
    if np.any(surface_gradient):
        response = _boozer_surface_adjoint_derivative(
            boozer_surface, surface_gradient
        )
        gradient = gradient + np.asarray(response(optimizable), dtype=float)
    return value, gradient, hard


class _LiveCurveSurfaceDistance(Optimizable):
    """Curve-to-live-Boozer-surface clearance with its exact total gradient.

    The value is upstream's :class:`CurveSurfaceDistance` against the surface the
    native least-squares Boozer solve just produced. The gradient is the exact
    total derivative with respect to the coil DOFs: the curve part with the
    surface fixed plus the surface's response through the solve's implicit
    adjoint. The donor held the surface fixed in this derivative; this branch
    adds the response so the value and its gradient describe the same function.
    """

    def __init__(self, curves, boozer_surface, biot_savart, minimum_distance):
        self.curves = tuple(curves)
        self.boozer_surface = boozer_surface
        self.surface = boozer_surface.surface
        self.biot_savart = biot_savart
        self.distance = coil_terms.OrderedCurveSurfaceDistance(
            list(self.curves), self.surface, minimum_distance
        )
        self._surface_gradient = jit(grad(self.distance.J_jax, argnums=(2, 3)))
        super().__init__(depends_on=[biot_savart])

    def J(self) -> float:
        return float(self.distance.J())

    @derivative_dec
    def dJ(self):
        direct = self.distance.dJ(partials=True)
        surface_gradient = self._surface_dof_gradient()
        if not np.any(surface_gradient):
            return direct
        return direct - _boozer_surface_adjoint_derivative(
            self.boozer_surface, surface_gradient
        )

    def _surface_dof_gradient(self) -> np.ndarray:
        self.distance.compute_candidates()
        surface = self.surface
        surface_gamma = np.asarray(surface.gamma(), dtype=float)
        surface_normal = np.asarray(surface.normal(), dtype=float)
        gamma_gradient = np.zeros_like(surface_gamma)
        normal_gradient = np.zeros_like(surface_normal)
        gammas = surface_gamma.reshape((-1, 3))
        normals = surface_normal.reshape((-1, 3))
        for index, _ in self.distance.candidates:
            curve = self.curves[index]
            d_gamma, d_normal = self._surface_gradient(
                curve.gamma(), curve.gammadash(), gammas, normals
            )
            gamma_gradient += np.asarray(d_gamma, dtype=float).reshape(
                surface_gamma.shape
            )
            normal_gradient += np.asarray(d_normal, dtype=float).reshape(
                surface_normal.shape
            )
        return _surface_dof_gradient(surface, gamma_gradient, normal_gradient)

    return_fn_map = {"J": J, "dJ": dJ}


def _hard_max_curvature_signed(curve, threshold: float) -> float:
    return float(np.max(np.asarray(curve.kappa(), dtype=float))) - float(threshold)


def _copy_surface_to_grid(surface, multiplier: int):
    """Copy Fourier coefficients onto the native or a ``multiplier``-refined grid."""
    multiplier = _int_value("grid_multiplier", multiplier, 1, 64)
    if multiplier == 1:
        phis = np.asarray(surface.quadpoints_phi, dtype=float).copy()
        thetas = np.asarray(surface.quadpoints_theta, dtype=float).copy()
    else:
        phis = np.linspace(
            0.0,
            1.0 / int(surface.nfp),
            int(surface.quadpoints_phi.size) * multiplier,
            endpoint=False,
        )
        thetas = np.linspace(
            0.0, 1.0, int(surface.quadpoints_theta.size) * multiplier, endpoint=False
        )
    copied = SurfaceXYZTensorFourier(
        mpol=int(surface.mpol),
        ntor=int(surface.ntor),
        stellsym=bool(surface.stellsym),
        nfp=int(surface.nfp),
        quadpoints_phi=phis,
        quadpoints_theta=thetas,
    )
    copied.set_dofs(np.asarray(surface.get_dofs(), dtype=float).copy())
    return copied


class _RefinedBoozerResidual(Optimizable):
    """Vacuum Boozer least-squares residual on a refined uniform grid.

    The donor's ``RefinedBoozerResidual`` with every finite-current path removed
    (decision A5): the surface is solved on its native grid, the residual value
    and its field derivative are evaluated on a fresh ``grid_multiplier`` times
    the native resolution over one field period, and the gradient is carried
    back through the native least-squares surface's implicit adjoint. A label
    constraint is included exactly when the surface has a numeric constraint
    weight, as upstream ``BoozerResidual`` does.
    """

    def __init__(
        self,
        boozer_surface,
        biot_savart,
        *,
        grid_multiplier: int = 1,
        include_label_constraint: bool = True,
        weight_inv_modB: bool | None = None,
    ):
        super().__init__(depends_on=[boozer_surface])
        self.boozer_surface = boozer_surface
        self.grid_multiplier = _int_value("grid_multiplier", grid_multiplier, 1, 64)
        if include_label_constraint and boozer_surface.constraint_weight is None:
            raise ValueError(
                "a Boozer label constraint needs a numeric constraint_weight"
            )
        self.include_label_constraint = bool(include_label_constraint)
        self.weight_inv_modB = weight_inv_modB
        self.in_surface = boozer_surface.surface
        self.surface = _copy_surface_to_grid(self.in_surface, self.grid_multiplier)
        self.evaluation_matches_native_grid = bool(
            np.array_equal(self.surface.quadpoints_phi, self.in_surface.quadpoints_phi)
            and np.array_equal(
                self.surface.quadpoints_theta, self.in_surface.quadpoints_theta
            )
        )
        self.biotsavart = biot_savart
        self.recompute_bell()

    def recompute_bell(self, parent=None):
        self._J = None
        self._dJ = None

    def J(self) -> float:
        """Return the refined-grid Boozer residual penalty value.

        Returns:
            float: Mean-squared refined-grid residual plus label penalty
            (``m^2 T^2`` when ``weight_inv_modB=False``, ``m^2`` when
            ``weight_inv_modB=True``), or ``float('nan')`` when the Boozer
            solve failed without ``PLU``.

        Raises:
            RuntimeError: If the Boozer solve reported ``success=True`` but
                omitted ``PLU`` factors.
        """
        if self._J is None:
            self.compute()
        return float("nan") if self._J is None else self._J

    @derivative_dec
    def dJ(self):
        """Return the total gradient of the refined-grid Boozer residual w.r.t. coil DOFs.

        Returns:
            Derivative: Mapping from coil/current optimizables to 1-D arrays of
            shape ``(n_dofs,)`` (flattened to shape ``(n_free_dofs,)`` by
            ``@derivative_dec`` unless ``partials=True``). Returns an all-NaN
            ``Derivative`` preserving the exact keyset and ordering when the
            Boozer solve failed without ``PLU``.

        Raises:
            RuntimeError: If the Boozer solve reported ``success=True`` but
                omitted ``PLU`` factors.
        """
        if self._dJ is None:
            self.compute()
        return (
            _nan_boozer_derivative(
                self.boozer_surface,
                extra_biotsavart=self.biotsavart,
                ls_adjoint_uses_extra=True,
            )
            if self._dJ is None
            else self._dJ
        )

    def _weight_inv_modB(self) -> bool:
        if self.weight_inv_modB is None:
            return bool(self.boozer_surface.res["weight_inv_modB"])
        return bool(self.weight_inv_modB)

    def compute(self) -> None:
        """Evaluate and cache the refined-grid Boozer residual and its coil-DOF gradient.

        Leaves ``self._J`` and ``self._dJ`` uncached (``None``) when the Boozer
        solve failed without LU factors ``PLU``, so :meth:`J` and :meth:`dJ`
        return ``NaN`` without caching stale state.

        Raises:
            RuntimeError: If the Boozer solve reported ``success=True`` but
                omitted ``PLU`` factors.
        """
        res = self.boozer_surface.run_code_from_last_solution()
        plu = _boozer_plu_or_none(res)
        if plu is None:
            self._J = None
            self._dJ = None
            return
        self.surface.set_dofs(self.in_surface.get_dofs())
        sqrt_n = math.sqrt(
            3
            * self.surface.quadpoints_phi.size
            * self.surface.quadpoints_theta.size
        )
        iota = float(res["iota"])
        G = float(res["G"])
        weight_inv_modB = self._weight_inv_modB()
        r, r_dB, jacobian = boozer_surface_residual_dB(
            self.surface,
            iota,
            G,
            self.biotsavart,
            derivatives=1,
            weight_inv_modB=weight_inv_modB,
            include_mixed_derivatives=False,
        )
        rtil = r / sqrt_n
        jacobian_til = jacobian / sqrt_n
        if self.include_label_constraint:
            constraint_scale = math.sqrt(float(self.boozer_surface.constraint_weight))
            label_residual = (
                self.boozer_surface.label.J() - self.boozer_surface.targetlabel
            )
            rtil = np.concatenate((rtil, [constraint_scale * label_residual]))
            label_gradient = np.zeros(jacobian.shape[1])
            dlabel = self.boozer_surface.label.dJ_by_dsurfacecoefficients()
            label_gradient[: dlabel.size] = dlabel
            jacobian_til = np.concatenate(
                (jacobian_til, constraint_scale * label_gradient[None, :]), axis=0
            )
        value = max(0.0, 0.5 * float(np.sum(rtil**2)))
        dJ_by_dB = _boozer_residual_dJ_by_dB(r, r_dB, sqrt_n)
        dJ_by_dcoils = self.biotsavart.B_vjp(dJ_by_dB)
        P, L, U = plu
        adjoint = forward_backward(P, L, U, jacobian_til.T @ rtil)
        if res["type"] == "ls":
            adjoint_coils = boozer_lsqgrad_dcoils_vjp(
                adjoint,
                self.in_surface,
                iota,
                G,
                self.biotsavart,
                weight_inv_modB=weight_inv_modB,
                field_ready=self.evaluation_matches_native_grid,
            )
        else:
            adjoint_coils = res["vjp"](adjoint, self.boozer_surface, iota, G)
        self._J = value
        self._dJ = dJ_by_dcoils - adjoint_coils

    return_fn_map = {"J": J, "dJ": dJ}


class SingleStageProblem:
    """One single-stage design problem: packet coils, one Boozer surface, terms.

    The free DOFs are the banana-curve geometry and current, plus any selected
    winding-surface modes. Not thread-safe.
    """

    def __init__(
        self,
        *,
        packet: handoff.ResumePacket,
        settings: SingleStageSettings,
        biot_savart: BiotSavart,
        boozer_surface: BoozerSurface,
    ) -> None:
        self._packet = packet
        self._settings = settings
        self._biot_savart = biot_savart
        self._boozer_surface = boozer_surface
        # BiotSavart orders free bounds and x by the same DOF lineage.
        self._lower_bounds, self._upper_bounds = biot_savart.bounds
        initial_x = self._checked_x(biot_savart.x)
        self._last_report = SurfaceSolveReport(False, 0, float("nan"), None, 0, 0, {})
        self._last_term_values = {name: 0.0 for name in _TERM_NAMES}
        self._last_value = float("nan")
        self._last_grad = np.full(len(biot_savart.dof_names), float("nan"))
        self._last_rows = None
        self._last_thresholds = dict(settings.thresholds)
        self._last_rejection_reason: str | None = None
        self._last_hard_row_values: dict[str, float] | None = None
        self._last_evaluation: LastEvaluation | None = None
        groups = packet.coil_groups
        self._tf_coils = tuple(biot_savart.coils[groups.tf[0] : groups.tf[0] + groups.tf[1]])
        self._banana_coils = tuple(
            biot_savart.coils[
                groups.banana[0] : groups.banana[0] + groups.banana[1]
            ]
        )
        self._curves = tuple(coil.curve for coil in biot_savart.coils)
        self._banana_curves = tuple(coil.curve for coil in self._banana_coils)
        self._build_terms()
        self._lcfs_major = MajorRadius(boozer_surface)
        self._lcfs_minor = MinorRadius(boozer_surface)
        self._row_names = self._resolve_row_names()
        res = boozer_surface.res
        if res is None:
            boozer_surface.res = {
                "iota": packet.iota,
                "G": packet.G,
                "success": True,
                "type": "ls",
                "weight_inv_modB": True,
            }
        boozer_surface.need_to_run_code = True
        evaluation = self._evaluate(initial_x, with_rows=False)
        if evaluation is None or not evaluation.report.success:
            raise ValueError("the packet surface does not solve for the packet coils")
        self._set_qs_seed_scale()

    # -- construction -------------------------------------------------------

    def _build_terms(self) -> None:
        settings = self._settings
        device = settings.device
        weights = settings.weights
        thresholds = settings.thresholds
        terms: dict[str, _Term] = {}
        if settings.boozer_stage == "final":
            residual = _RefinedBoozerResidual(
                self._boozer_surface,
                self._biot_savart,
                grid_multiplier=4,
                include_label_constraint=self._boozer_surface.constraint_weight
                is not None,
                weight_inv_modB=True,
            )
        else:
            residual = _RefinedBoozerResidual(
                self._boozer_surface,
                self._biot_savart,
                grid_multiplier=1,
                include_label_constraint=self._boozer_surface.constraint_weight
                is not None,
            )
        terms["res"] = _Term("res", weights["res"], residual)
        iota_target = (
            float(settings.iota_target)
            if settings.iota_target is not None
            else float(self._packet.iota)
        )
        terms["iotas"] = _Term(
            "iotas",
            weights["iotas"],
            QuadraticPenalty(Iotas(self._boozer_surface), iota_target),
        )
        qs = (
            NonQuasiSymmetricRatio(self._boozer_surface, self._biot_savart, sDIM=_QS_SDIM)
            if weights["qs"] > 0.0
            else None
        )
        terms["qs"] = _Term("qs", weights["qs"], qs)
        length_target = thresholds["coil_length_upper_bound"]
        length_min_target = thresholds["coil_length_min"]
        length_terms = []
        for curve in self._banana_curves:
            length = CurveLength(curve)
            length_terms.append(
                QuadraticPenalty(length, length_target, "max")
                + QuadraticPenalty(length, length_min_target, "min")
            )
        terms["length"] = _Term("length", weights["length"], _mean_objective(length_terms))
        terms["cc"] = _Term(
            "cc",
            weights["cc"],
            coil_terms.OrderedCurveCurveDistance(
                self._curves, thresholds["coil_coil_spacing"]
            ),
        )
        terms["cs"] = _Term(
            "cs",
            weights["cs"],
            _LiveCurveSurfaceDistance(
                self._curves,
                self._boozer_surface,
                self._biot_savart,
                thresholds["coil_surface_spacing"],
            ),
        )
        terms["curvature"] = _Term(
            "curvature",
            weights["curvature"],
            _mean_objective(
                [
                    LpCurveCurvature(
                        curve, settings.curvature_p_norm, thresholds["max_curvature"]
                    )
                    for curve in self._banana_curves
                ]
            ),
        )
        terms["poloidal"] = _Term(
            "poloidal",
            weights["poloidal"],
            _mean_objective(
                [
                    coil_terms.PoloidalExtent(
                        curve,
                        settings.banana_surf_major_radius_m,
                        thresholds["poloidal_extent"],
                    )
                    for curve in self._banana_curves
                ]
            ),
        )
        width_terms = []
        for curve in self._banana_curves:
            width = coil_terms.EllipseWidth(curve)
            width_terms.append(
                QuadraticPenalty(width, thresholds["width_min"], "min")
                + QuadraticPenalty(width, thresholds["width_max"], "max")
            )
        terms["width"] = _Term("width", weights["width"], _mean_objective(width_terms))
        self_terms = []
        for curve in self._banana_curves:
            self_terms.append(
                coil_terms.CurveSelfIntersect(
                    curve,
                    thresholds["self_intersect"],
                    coil_terms.self_intersect_neighbor_skip(curve),
                )
            )
        terms["selfint"] = _Term(
            "selfint", weights["selfint"], _mean_objective(self_terms)
        )
        terms["self_envelope"] = _Term(
            "self_envelope",
            weights["self_envelope"],
            _mean_objective(
                [
                    coil_terms.CurveSelfDistance(
                        curve, device.coil_coil_min_dist_m
                    )
                    for curve in self._banana_curves
                ]
            ),
        )
        winding_r0 = lambda: keepout.live_winding_r0(
            self._banana_curves, settings.banana_surf_major_radius_m
        )
        hardware = None
        if settings.keepout is not None:
            hardware = keepout.build_keepout_term(
                settings.keepout,
                self._banana_curves,
                half_w=device.channel_width_binormal_m / 2.0,
                half_d=device.channel_depth_normal_m / 2.0,
                winding_r0=winding_r0,
            )
        terms["hardware_keepout"] = _Term(
            "hardware_keepout", weights["hardware_keepout"], hardware
        )
        vessel = None
        if weights["vessel_keepout"] > 0.0:
            vessel = keepout.build_vessel_band_term(
                self._banana_curves,
                half_w=device.channel_width_binormal_m / 2.0,
                half_d=device.channel_depth_normal_m / 2.0,
                minimum_clearance_m=settings.vessel_keepout_clearance_m,
                winding_r0=winding_r0,
                vessel_r0=device.vacuum_vessel_major_radius_m,
                vessel_minor_radius=device.vacuum_vessel_minor_radius_m,
            )
        terms["vessel_keepout"] = _Term(
            "vessel_keepout", weights["vessel_keepout"], vessel
        )
        self._terms = terms

    def _resolve_row_names(self) -> tuple[str, ...]:
        available = set(constraint_table.STAGE_ROWS["single_stage"])
        if self._settings.keepout is None:
            available.discard("hardware_keepout")
        if self._terms["vessel_keepout"].objective is None:
            available.discard("vessel_wall_band")
        if self._settings.lcfs_constraint_mode == "centered":
            available.discard("lcfs_outboard_edge")
            available.discard("lcfs_inboard_edge")
        else:
            available.discard("lcfs_major_radius")
        return tuple(name for name in constraint_table.ROW_ORDER if name in available)

    def _set_qs_seed_scale(self) -> None:
        term = self._terms["qs"]
        if term.objective is None:
            return
        raw = float(term.objective.J())
        scale = max(abs(raw), _POSITIVE_MIN)
        term.scale = scale
        weight = term.weight
        if weight != 0.0:
            gradient = _objective_gradient(term.objective, self._biot_savart)
            self._last_value += weight * (raw / scale - raw)
            self._last_grad = self._last_grad + weight * (gradient / scale - gradient)
            self._last_term_values["qs"] = weight * raw / scale

    # -- public interface ---------------------------------------------------

    @property
    def dof_names(self) -> tuple[str, ...]:
        """Free DOF names in optimizer order."""
        return tuple(self._biot_savart.dof_names)

    @property
    def x(self) -> np.ndarray:
        """Current free DOFs (an owned copy)."""
        return np.array(self._biot_savart.x, dtype=float, copy=True)

    def optimizer_bounds(
        self, box: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> tuple[tuple[float | None, float | None], ...] | None:
        """Inclusive limits in free DOF order, intersected with an optional step box.

        Both box vectors have shape ``(n_dof,)`` in raw coordinates. An unbounded
        side is None, as is the whole result when all coordinates are unbounded.
        """
        lower, upper = self._lower_bounds, self._upper_bounds
        if box is not None:
            lower = np.maximum(lower, box[0])
            upper = np.minimum(upper, box[1])
        if np.all(lower == -np.inf) and np.all(upper == np.inf):
            return None
        return tuple(
            (None if lo == -np.inf else float(lo), None if hi == np.inf else float(hi))
            for lo, hi in zip(lower, upper)
        )

    @property
    def boozer_surface(self) -> BoozerSurface:
        """The problem's Boozer surface; callers must not change it."""
        return self._boozer_surface

    @property
    def biot_savart(self) -> BiotSavart:
        """The problem's magnetic field; callers must not change it."""
        return self._biot_savart

    @property
    def coils(self) -> tuple:
        """The packet's coils in packet order; callers must not change them."""
        return tuple(self._biot_savart.coils)

    @property
    def last_surface_solve(self) -> SurfaceSolveReport:
        """The most recent surface-solve report."""
        return self._last_report

    def last_evaluation(self) -> LastEvaluation | None:
        """Readout of the most recent value_and_grad or evaluate_alm_raw call."""
        return self._last_evaluation

    def term_values(self) -> Mapping[str, float]:
        """Weighted penalty terms at the last evaluated DOF vector."""
        return dict(self._last_term_values)

    def alm_row_names(self) -> tuple[str, ...]:
        """ALM rows in ``constraint_table.ROW_ORDER`` order."""
        return self._row_names

    def hardware_keepout_objective(self) -> Optimizable | None:
        """The hardware keep-out term's objective, or None without a keep-out term."""
        return self._terms["hardware_keepout"].objective

    def value_and_grad(
        self,
        x: np.ndarray,
        *,
        reject_solved=None,
        with_hard_rows: bool = False,
    ) -> tuple[float, np.ndarray]:
        """Penalty objective and gradient at ``x``; NaN on a failed solve.

        ``reject_solved`` is called with the trial DOF vector after a successful
        surface solve and before any term is evaluated; a non-empty reason string
        rejects the trial exactly like a failed solve. ``with_hard_rows`` also
        computes the hard row values, values only, without changing the
        objective or gradient.
        """
        if reject_solved is not None and not callable(reject_solved):
            raise ValueError("reject_solved must be None or callable")
        _bool_value("with_hard_rows", with_hard_rows)
        entry = self.snapshot()
        evaluation = self._evaluate(
            self._checked_x(x),
            with_rows=False,
            reject_solved=reject_solved,
            with_hard_rows=with_hard_rows,
        )
        hard_rows_ok = self._last_hard_row_values is None or all(
            math.isfinite(float(val)) for val in self._last_hard_row_values.values()
        )
        if (
            evaluation is None
            or not math.isfinite(evaluation.value)
            or not np.all(np.isfinite(evaluation.grad))
            or not hard_rows_ok
        ):
            self.restore(entry)
            value = float("nan")
            gradient = np.full(len(self.dof_names), float("nan"))
            self._record_last_evaluation(
                value=value,
                grad=gradient,
                rejection_reason=self._last_rejection_reason,
            )
            return value, gradient
        self._record_last_evaluation(
            value=evaluation.value,
            grad=evaluation.grad,
            rejection_reason=None,
        )
        return evaluation.value, evaluation.grad

    def evaluate_alm_raw(
        self,
        x: np.ndarray,
        *,
        reject_solved=None,
    ) -> alm_adapter.RawEvaluation:
        """Raw signed ALM rows and donor base value at ``x``.

        ``reject_solved`` is called with the trial DOF vector after a successful
        surface solve and before any term or row is evaluated; a non-empty
        reason string rejects the trial with the failed-solve RawEvaluation.
        """
        if reject_solved is not None and not callable(reject_solved):
            raise ValueError("reject_solved must be None or callable")
        entry = self.snapshot()
        checked = self._checked_x(x)
        evaluation = self._evaluate(
            checked, with_rows=True, reject_solved=reject_solved
        )
        n = len(self.dof_names)
        m = len(self._row_names)
        thresholds = (
            dict(evaluation.thresholds) if evaluation is not None else dict(self._last_thresholds)
        )
        if evaluation is None:
            self.restore(entry)
            rejection_reason = self._last_rejection_reason
            raw = alm_adapter.RawEvaluation(
                base_value=float("nan"),
                base_grad=np.full(n, float("nan")),
                row_names=self._row_names,
                values=np.full(m, float("nan")),
                grads=np.full((m, n), float("nan")),
                hard_values=np.full(m, float("nan")),
                dual_update_values=np.full(m, float("nan")),
                thresholds=thresholds,
                rejected=True,
                diagnostics={
                    "rejected_reason": (
                        rejection_reason
                        if rejection_reason is not None
                        else "surface_solve_failed"
                    )
                },
            )
            self._record_last_evaluation(
                value=float("nan"),
                grad=np.full(n, float("nan")),
                rejection_reason=rejection_reason,
            )
            return raw
        values, grads, hard, dual = evaluation.rows
        thresholds_finite = all(
            math.isfinite(float(val)) for val in thresholds.values()
        )
        threshold_grads_finite = all(
            np.all(np.isfinite(arr)) for arr in evaluation.threshold_grads.values()
        )
        if (
            not math.isfinite(evaluation.value)
            or not math.isfinite(evaluation.base_value)
            or not thresholds_finite
            or not threshold_grads_finite
            or not all(
                np.all(np.isfinite(array))
                for array in (
                    evaluation.grad,
                    evaluation.base_grad,
                    values,
                    grads,
                    hard,
                    dual,
                )
            )
        ):
            self.restore(entry)
            raw = alm_adapter.RawEvaluation(
                base_value=float("nan"),
                base_grad=np.full(n, float("nan")),
                row_names=self._row_names,
                values=np.full(m, float("nan")),
                grads=np.full((m, n), float("nan")),
                hard_values=np.full(m, float("nan")),
                dual_update_values=np.full(m, float("nan")),
                thresholds=thresholds,
                rejected=True,
                diagnostics={"rejected_reason": "nonfinite_evaluation"},
            )
            self._record_last_evaluation(
                value=float("nan"),
                grad=np.full(n, float("nan")),
                rejection_reason=None,
            )
            return raw
        raw = alm_adapter.RawEvaluation(
            base_value=float(evaluation.base_value),
            base_grad=np.array(evaluation.base_grad, copy=True),
            row_names=self._row_names,
            values=np.array(values, copy=True),
            grads=np.array(grads, copy=True),
            hard_values=np.array(hard, copy=True),
            dual_update_values=np.array(dual, copy=True),
            thresholds=thresholds,
            rejected=False,
            diagnostics=self._diagnostics(),
            threshold_grads={
                key: np.array(grad, dtype=float, copy=True)
                for key, grad in evaluation.threshold_grads.items()
            },
        )
        self._record_last_evaluation(
            value=evaluation.value,
            grad=evaluation.grad,
            rejection_reason=None,
        )
        return raw

    def _record_last_evaluation(
        self,
        *,
        value: float,
        grad: np.ndarray,
        rejection_reason: str | None,
    ) -> None:
        grad_copy = np.array(grad, dtype=float, copy=True)
        grad_copy.setflags(write=False)
        report = dataclasses.replace(
            self._last_report,
            abort_reasons=MappingProxyType(dict(self._last_report.abort_reasons)),
        )
        hard_values = self._last_hard_row_values
        self._last_evaluation = LastEvaluation(
            value=float(value),
            grad=grad_copy,
            thresholds=MappingProxyType(dict(self._last_thresholds)),
            term_values=MappingProxyType(dict(self._last_term_values)),
            report=report,
            rejection_reason=rejection_reason,
            hard_row_values=(
                None
                if hard_values is None
                else MappingProxyType(dict(hard_values))
            ),
        )

    def winding_geometry_radii(self) -> tuple[float, float, float] | None:
        """Live winding-surface (major_radius, minor_radius, rc(0,0)), metres."""
        major, minor, surface = _live_winding_radii(
            self._banana_curves,
            self._settings.banana_surf_major_radius_m,
            self._settings.banana_surf_radius_m,
        )
        if surface is None:
            return None
        major_radius = float(surface.major_radius()) if hasattr(surface, "major_radius") else major
        minor_radius = float(surface.minor_radius()) if hasattr(surface, "minor_radius") else minor
        return (major_radius, minor_radius, major)

    def snapshot(self):
        """Opaque copy of the free DOFs and Boozer solve state."""
        return _SingleStageSnapshot(
            x=np.array(self._biot_savart.x, dtype=float, copy=True),
            solve=self._snapshot_solve_state(),
        )

    def restore(self, snapshot) -> None:
        """Restore a snapshot's DOFs and Boozer solve state (copied arrays)."""
        if not isinstance(snapshot, _SingleStageSnapshot):
            raise ValueError("snapshot must come from SingleStageProblem.snapshot")
        self._biot_savart.x = self._checked_x(snapshot.x)
        self._restore_solve_state(snapshot.solve)

    # -- evaluation ---------------------------------------------------------

    def _checked_x(self, x: object) -> np.ndarray:
        raw = np.asarray(x)
        if raw.dtype.kind not in "fiu" or raw.ndim != 1:
            raise ValueError(f"x must be a 1-D real array; got dtype {raw.dtype}")
        array = np.array(raw, dtype=float)
        if array.size != len(self.dof_names):
            raise ValueError(
                f"x must have length {len(self.dof_names)}; got {array.size}"
            )
        if not np.all(np.isfinite(array)):
            raise ValueError("x must be finite")
        valid = (self._lower_bounds <= array) & (array <= self._upper_bounds)
        if not np.all(valid):
            index = int(np.flatnonzero(~valid)[0])
            raise ValueError(
                f"{self.dof_names[index]}={array[index]} is outside the DOF bounds "
                f"[{self._lower_bounds[index]}, {self._upper_bounds[index]}]"
            )
        return array

    def _snapshot_solve_state(self) -> _SolveState:
        res = self._boozer_surface.res
        return _SolveState(
            surface_dofs=np.array(self._boozer_surface.surface.get_dofs(), copy=True),
            res=None if res is None else copy.deepcopy(dict(res)),
            need_to_run_code=bool(self._boozer_surface.need_to_run_code),
            chord_cache=copy.deepcopy(tuple(self._boozer_surface._chord_cache)),
        )

    def _restore_solve_state(self, state: _SolveState) -> None:
        self._boozer_surface.surface.set_dofs(np.array(state.surface_dofs, copy=True))
        self._boozer_surface.res = (
            None if state.res is None else copy.deepcopy(dict(state.res))
        )
        self._boozer_surface.need_to_run_code = state.need_to_run_code
        self._boozer_surface._chord_cache = copy.deepcopy(list(state.chord_cache))

    def _solve(self) -> SurfaceSolveReport:
        stats_before = self._boozer_surface.chord_newton_stats
        res = self._boozer_surface.res or {}
        iota_guess = res.get("iota", self._packet.iota)
        G_guess = res.get("G", self._packet.G)
        self._boozer_surface.need_to_run_code = True
        result = self._boozer_surface.run_code(float(iota_guess), G=float(G_guess))
        res = self._boozer_surface.res or {}
        success = bool(result is not None and result.get("success", False))
        iota = res.get("iota")
        G = res.get("G")
        finite = (
            iota is not None
            and G is not None
            and math.isfinite(float(iota))
            and math.isfinite(float(G))
        )
        residual = res.get("residual")
        residual_norm = (
            float(np.linalg.norm(np.asarray(residual, dtype=float)))
            if residual is not None
            else float("nan")
        )
        iterations = int(res.get("iter", 0) or 0)
        self_intersecting = None
        if success and finite:
            self_intersecting = handoff.surface_self_intersecting(
                self._boozer_surface.surface
            )
            success = not self_intersecting
        stats_after = self._boozer_surface.chord_newton_stats
        if not self._settings.chord_newton_warmstart:
            chord_hits = 0
            fallbacks = 0
            abort = {key: 0 for key in self._boozer_surface.chord_newton_stats.abort_reasons}
        else:
            chord_hits = int(stats_after.chord_hits - stats_before.chord_hits)
            fallbacks = int(stats_after.lbfgs_fallbacks - stats_before.lbfgs_fallbacks)
            abort = {
                key: int(stats_after.abort_reasons[key] - stats_before.abort_reasons[key])
                for key in stats_after.abort_reasons
            }
        return SurfaceSolveReport(
            success=success,
            iterations=iterations,
            residual_norm=residual_norm,
            self_intersecting=self_intersecting,
            chord_hits=chord_hits,
            lbfgs_fallbacks=fallbacks,
            abort_reasons=abort,
        )

    def _evaluate(
        self,
        x: np.ndarray,
        *,
        with_rows: bool,
        reject_solved=None,
        with_hard_rows: bool = False,
    ) -> _Evaluation | None:
        entry = self.snapshot()
        try:
            self._biot_savart.x = x
            thresholds = self._thresholds()
            self._last_thresholds = dict(thresholds)
            report = self._solve()
            if not report.success:
                self.restore(entry)
                self._last_report = report
                self._last_term_values = {name: 0.0 for name in _TERM_NAMES}
                self._last_value = float("nan")
                self._last_grad = np.full(len(self.dof_names), float("nan"))
                self._last_rows = None
                self._last_rejection_reason = None
                self._last_hard_row_values = None
                return None
            if reject_solved is not None:
                reason = reject_solved(np.array(x, dtype=float, copy=True))
                if reason is not None and (not isinstance(reason, str) or not reason):
                    raise ValueError(
                        "reject_solved must return None or a non-empty reason string"
                    )
                if reason is not None:
                    self.restore(entry)
                    self._last_report = report
                    self._last_term_values = {name: 0.0 for name in _TERM_NAMES}
                    self._last_value = float("nan")
                    self._last_grad = np.full(len(self.dof_names), float("nan"))
                    self._last_rows = None
                    self._last_rejection_reason = reason
                    self._last_hard_row_values = None
                    return None
            value = 0.0
            grad = np.zeros(len(self.dof_names))
            base_value = 0.0
            base_grad = np.zeros(len(self.dof_names))
            term_values: dict[str, float] = {}
            for name in _TERM_NAMES:
                term = self._terms[name]
                raw_value = term.value()
                weighted = term.weight * raw_value
                term_values[name] = weighted
                value += weighted
                gradient = None
                if term.objective is not None and term.weight != 0.0:
                    gradient = term.weight * term.gradient(self._biot_savart)
                    grad = grad + gradient
                if name in _BASE_TERM_NAMES:
                    base_value += weighted
                    if gradient is not None:
                        base_grad = base_grad + gradient
            rows = None
            hard_row_values = None
            threshold_grads: dict[str, np.ndarray] = {}
            if with_rows:
                rows = self._row_values(report, thresholds)
                threshold_grads = self._threshold_grads()
                hard_row_values = {
                    name: float(hard_value)
                    for name, hard_value in zip(self._row_names, rows[2])
                }
            elif with_hard_rows:
                hard_rows = self._hard_row_values(thresholds)
                hard_row_values = {
                    name: float(hard_value)
                    for name, hard_value in zip(self._row_names, hard_rows)
                }
            self._last_report = report
            self._last_term_values = term_values
            self._last_value = float(value)
            self._last_grad = np.array(grad, copy=True)
            self._last_rows = rows
            self._last_rejection_reason = None
            self._last_hard_row_values = hard_row_values
            return _Evaluation(
                float(value),
                np.array(grad, copy=True),
                float(base_value),
                np.array(base_grad, copy=True),
                term_values,
                report,
                rows,
                thresholds,
                threshold_grads,
            )
        except BaseException:
            self.restore(entry)
            raise

    def _thresholds(self) -> dict[str, float]:
        thresholds = dict(self._settings.thresholds)
        major, minor, _surface = _live_winding_radii(
            self._banana_curves,
            self._settings.banana_surf_major_radius_m,
            self._settings.banana_surf_radius_m,
        )
        gap = self._settings.device.coil_plasma_min_dist_m
        thresholds["lcfs_minor_radius"] = _positive_value(
            "lcfs_minor_radius", minor - gap
        )
        if self._settings.lcfs_constraint_mode == "centered":
            thresholds["lcfs_major_radius"] = _positive_value(
                "lcfs_major_radius", major
            )
        else:
            thresholds["lcfs_outboard_edge"] = _positive_value(
                "lcfs_outboard_edge",
                self._settings.device.lcfs_outboard_edge_cap_m(major, minor),
            )
            thresholds["lcfs_inboard_edge"] = _positive_value(
                "lcfs_inboard_edge",
                self._settings.device.lcfs_inboard_edge_cap_m(major, minor),
            )
        return {name: thresholds[name] for name in self._row_names}

    def _threshold_grads(self) -> dict[str, np.ndarray]:
        _major, _minor, surface = _live_winding_radii(
            self._banana_curves,
            self._settings.banana_surf_major_radius_m,
            self._settings.banana_surf_radius_m,
        )
        if surface is None:
            return {}
        grads: dict[str, np.ndarray] = {}
        if "lcfs_minor_radius" in self._row_names:
            grads["lcfs_minor_radius"] = _surface_coefficient_gradient(
                surface, (("rc(1,0)", 1.0),), self._biot_savart
            )
        if "lcfs_major_radius" in self._row_names:
            grads["lcfs_major_radius"] = _surface_coefficient_gradient(
                surface, (("rc(0,0)", 1.0),), self._biot_savart
            )
        if "lcfs_outboard_edge" in self._row_names:
            grads["lcfs_outboard_edge"] = _surface_coefficient_gradient(
                surface, (("rc(0,0)", 1.0), ("rc(1,0)", 1.0)), self._biot_savart
            )
        if "lcfs_inboard_edge" in self._row_names:
            grads["lcfs_inboard_edge"] = _surface_coefficient_gradient(
                surface, (("rc(0,0)", 1.0), ("rc(1,0)", -1.0)), self._biot_savart
            )
        return grads

    def _lcfs_signed_values(self, thresholds) -> dict[str, float]:
        self._lcfs_major.recompute_bell()
        self._lcfs_minor.recompute_bell()
        major = float(self._lcfs_major.J())
        minor = float(self._lcfs_minor.J())
        signed: dict[str, float] = {}
        if "lcfs_major_radius" in self._row_names:
            signed["lcfs_major_radius"] = major - thresholds["lcfs_major_radius"]
        if "lcfs_outboard_edge" in self._row_names:
            signed["lcfs_outboard_edge"] = (
                major + minor - thresholds["lcfs_outboard_edge"]
            )
        if "lcfs_inboard_edge" in self._row_names:
            signed["lcfs_inboard_edge"] = thresholds["lcfs_inboard_edge"] - (
                major - minor
            )
        if "lcfs_minor_radius" in self._row_names:
            signed["lcfs_minor_radius"] = minor - thresholds["lcfs_minor_radius"]
        return signed

    def _hard_row_values(self, thresholds) -> np.ndarray:
        settings = self._settings
        distance_smoothing = settings.smoothing["distance"]
        curvature_smoothing = settings.smoothing["curvature"]
        hard: dict[str, float] = {}

        hard["coil_coil_spacing"] = _hard_curve_curve_signed(
            self._curves, thresholds["coil_coil_spacing"]
        )
        hard["coil_surface_spacing"] = _hard_curve_surface_signed(
            self._curves,
            self._boozer_surface.surface,
            thresholds["coil_surface_spacing"],
        )
        hard["max_curvature"] = max(
            _hard_max_curvature_signed(curve, thresholds["max_curvature"])
            for curve in self._banana_curves
        )

        length_rows = [
            (CurveLength(curve), curve) for curve in self._banana_curves
        ]
        hard["coil_length_upper_bound"] = max(
            float(objective.J()) - thresholds["coil_length_upper_bound"]
            for objective, _curve in length_rows
        )
        hard["coil_length_min"] = max(
            thresholds["coil_length_min"] - float(objective.J())
            for objective, _curve in length_rows
        )

        live_r0, _live_minor, _live_surf = _live_winding_radii(
            self._banana_curves,
            settings.banana_surf_major_radius_m,
            settings.banana_surf_radius_m,
        )
        poloidal_rows = [
            coil_terms.smooth_max_poloidal_extent_signed_constraint(
                curve,
                live_r0,
                thresholds["poloidal_extent"],
                curvature_smoothing,
                self._biot_savart,
                live_winding_frame=True,
            )
            for curve in self._banana_curves
        ]
        hard["poloidal_extent"] = max(row[2] for row in poloidal_rows)

        width_values = [
            float(coil_terms.EllipseWidth(curve).J())
            for curve in self._banana_curves
        ]
        hard["width_min"] = thresholds["width_min"] - min(width_values)
        hard["width_max"] = max(width_values) - thresholds["width_max"]

        self_rows = [
            _self_intersect_signed_row(
                curve,
                thresholds["self_intersect"],
                distance_smoothing,
                self._biot_savart,
            )
            for curve in self._banana_curves
        ]
        hard["self_intersect"] = max(row[2] for row in self_rows)

        hard["banana_current_upper_bound"] = max(
            abs(float(coil.current.get_value()))
            - thresholds["banana_current_upper_bound"]
            for coil in self._banana_coils
        )

        for name, term_name in (
            ("hardware_keepout", "hardware_keepout"),
            ("vessel_wall_band", "vessel_keepout"),
        ):
            term = self._terms[term_name]
            if term.objective is None:
                continue
            hard[name] = float(term.objective.hard_row_value())

        hard.update(self._lcfs_signed_values(thresholds))
        return np.array([hard[name] for name in self._row_names], dtype=float)

    def _row_values(self, report: SurfaceSolveReport, thresholds):
        settings = self._settings
        distance_smoothing = settings.smoothing["distance"]
        curvature_smoothing = settings.smoothing["curvature"]
        values: dict[str, float] = {}
        grads: dict[str, np.ndarray] = {}
        hard: dict[str, float] = {}
        dual: dict[str, float] = {}

        hard_cc = _hard_curve_curve_signed(
            self._curves, thresholds["coil_coil_spacing"]
        )
        value, gradient, _ = smooth_min_curve_curve_signed_constraint(
            self._curves,
            thresholds["coil_coil_spacing"],
            distance_smoothing,
            self._biot_savart,
        )
        values["coil_coil_spacing"] = value
        grads["coil_coil_spacing"] = gradient
        hard["coil_coil_spacing"] = hard_cc
        dual["coil_coil_spacing"] = hard_cc

        hard_cs = _hard_curve_surface_signed(
            self._curves,
            self._boozer_surface.surface,
            thresholds["coil_surface_spacing"],
        )
        value, gradient, _ = _curve_surface_signed_row(
            self._curves,
            self._boozer_surface.surface,
            thresholds["coil_surface_spacing"],
            distance_smoothing,
            self._boozer_surface,
            self._biot_savart,
        )
        values["coil_surface_spacing"] = value
        grads["coil_surface_spacing"] = gradient
        hard["coil_surface_spacing"] = hard_cs
        dual["coil_surface_spacing"] = hard_cs

        curvature_rows = [
            smooth_max_curvature_signed_constraint(
                curve,
                thresholds["max_curvature"],
                curvature_smoothing,
                self._biot_savart,
            )
            for curve in self._banana_curves
        ]
        worst = max(curvature_rows, key=lambda row: row[0])
        values["max_curvature"] = worst[0]
        grads["max_curvature"] = worst[1]
        hard_max = max(
            _hard_max_curvature_signed(curve, thresholds["max_curvature"])
            for curve in self._banana_curves
        )
        hard["max_curvature"] = hard_max
        dual["max_curvature"] = hard_max

        length_rows = [
            (CurveLength(curve), curve) for curve in self._banana_curves
        ]
        upper = max(
            (
                (float(objective.J()) - thresholds["coil_length_upper_bound"], objective)
                for objective, _curve in length_rows
            ),
            key=lambda pair: pair[0],
        )
        values["coil_length_upper_bound"] = upper[0]
        grads["coil_length_upper_bound"] = _objective_gradient(
            upper[1], self._biot_savart
        )
        lower = max(
            (
                (thresholds["coil_length_min"] - float(objective.J()), objective)
                for objective, _curve in length_rows
            ),
            key=lambda pair: pair[0],
        )
        values["coil_length_min"] = lower[0]
        grads["coil_length_min"] = -_objective_gradient(lower[1], self._biot_savart)
        hard["coil_length_upper_bound"] = upper[0]
        hard["coil_length_min"] = lower[0]
        dual["coil_length_upper_bound"] = upper[0]
        dual["coil_length_min"] = lower[0]

        live_r0, _live_minor, _live_surf = _live_winding_radii(
            self._banana_curves,
            settings.banana_surf_major_radius_m,
            settings.banana_surf_radius_m,
        )
        poloidal_rows = [
            coil_terms.smooth_max_poloidal_extent_signed_constraint(
                curve,
                live_r0,
                thresholds["poloidal_extent"],
                curvature_smoothing,
                self._biot_savart,
                live_winding_frame=True,
            )
            for curve in self._banana_curves
        ]
        worst = max(poloidal_rows, key=lambda row: row[0])
        values["poloidal_extent"] = worst[0]
        grads["poloidal_extent"] = worst[1]
        hard_poloidal = max(row[2] for row in poloidal_rows)
        hard["poloidal_extent"] = hard_poloidal
        dual["poloidal_extent"] = hard_poloidal

        width_terms = [
            (coil_terms.EllipseWidth(curve), curve) for curve in self._banana_curves
        ]
        width_values = [
            (float(objective.J()), objective) for objective, _curve in width_terms
        ]
        narrowest = min(width_values, key=lambda pair: pair[0])
        widest = max(width_values, key=lambda pair: pair[0])
        values["width_min"] = thresholds["width_min"] - narrowest[0]
        grads["width_min"] = -_objective_gradient(narrowest[1], self._biot_savart)
        values["width_max"] = widest[0] - thresholds["width_max"]
        grads["width_max"] = _objective_gradient(widest[1], self._biot_savart)
        hard["width_min"] = values["width_min"]
        hard["width_max"] = values["width_max"]
        dual["width_min"] = values["width_min"]
        dual["width_max"] = values["width_max"]

        self_rows = [
            _self_intersect_signed_row(
                curve,
                thresholds["self_intersect"],
                distance_smoothing,
                self._biot_savart,
            )
            for curve in self._banana_curves
        ]
        worst = max(self_rows, key=lambda row: row[0])
        values["self_intersect"] = worst[0]
        grads["self_intersect"] = worst[1]
        hard_self = max(row[2] for row in self_rows)
        hard["self_intersect"] = hard_self
        dual["self_intersect"] = hard_self

        current_rows = []
        for coil in self._banana_coils:
            current = coil.current
            magnitude = abs(float(current.get_value()))
            signed = magnitude - thresholds["banana_current_upper_bound"]
            sign = (
                0.0
                if magnitude == 0.0
                else math.copysign(1.0, float(current.get_value()))
            )
            gradient = (
                np.zeros(len(self.dof_names))
                if settings.hold_banana_current
                else np.asarray(
                    current.vjp(np.array([sign]))(self._biot_savart), dtype=float
                )
            )
            current_rows.append((signed, gradient))
        worst = max(current_rows, key=lambda row: row[0])
        values["banana_current_upper_bound"] = worst[0]
        grads["banana_current_upper_bound"] = worst[1]
        hard["banana_current_upper_bound"] = worst[0]
        dual["banana_current_upper_bound"] = worst[0]

        for name, term_name in (
            ("hardware_keepout", "hardware_keepout"),
            ("vessel_wall_band", "vessel_keepout"),
        ):
            term = self._terms[term_name]
            if term.objective is None:
                continue
            signed, gradient, hard_value, dual_value = term.objective.alm_row()
            values[name] = float(signed)
            grads[name] = _map_term_gradient(
                term.objective, np.asarray(gradient, dtype=float), self._biot_savart
            )
            hard[name] = float(hard_value)
            dual[name] = float(dual_value)

        self._add_lcfs_rows(values, grads, hard, dual, thresholds)
        rows = tuple(self._row_names)
        values_array = np.array([values[name] for name in rows], dtype=float)
        grads_array = np.array([grads[name] for name in rows], dtype=float)
        hard_array = np.array([hard[name] for name in rows], dtype=float)
        dual_array = np.array([dual[name] for name in rows], dtype=float)
        return values_array, grads_array, hard_array, dual_array

    def _add_lcfs_rows(self, values, grads, hard, dual, thresholds) -> None:
        signed = self._lcfs_signed_values(thresholds)
        major_grad = _objective_gradient(self._lcfs_major, self._biot_savart)
        minor_grad = _objective_gradient(self._lcfs_minor, self._biot_savart)
        _major, _minor, surface = _live_winding_radii(
            self._banana_curves,
            self._settings.banana_surf_major_radius_m,
            self._settings.banana_surf_radius_m,
        )
        for name, value in signed.items():
            values[name] = value
            hard[name] = value
            dual[name] = value
        if "lcfs_major_radius" in self._row_names:
            grads["lcfs_major_radius"] = major_grad + _surface_coefficient_gradient(
                surface, (("rc(0,0)", -1.0),), self._biot_savart
            )
        if "lcfs_outboard_edge" in self._row_names:
            gradient = major_grad + minor_grad
            gradient = gradient + _surface_coefficient_gradient(
                surface, (("rc(0,0)", -1.0), ("rc(1,0)", -1.0)), self._biot_savart
            )
            grads["lcfs_outboard_edge"] = gradient
        if "lcfs_inboard_edge" in self._row_names:
            gradient = -major_grad + minor_grad
            gradient = gradient + _surface_coefficient_gradient(
                surface, (("rc(0,0)", 1.0), ("rc(1,0)", -1.0)), self._biot_savart
            )
            grads["lcfs_inboard_edge"] = gradient
        if "lcfs_minor_radius" in self._row_names:
            gradient = minor_grad + _surface_coefficient_gradient(
                surface, (("rc(1,0)", -1.0),), self._biot_savart
            )
            grads["lcfs_minor_radius"] = gradient

    def _diagnostics(self) -> dict[str, object]:
        by_name = {}
        if self._last_rows is not None:
            _values, _grads, hard, _dual = self._last_rows
            by_name = {name: float(value) for name, value in zip(self._row_names, hard)}
        diagnostics: dict[str, object] = {
            "coil_coil_spacing_hard_signed_m": by_name.get("coil_coil_spacing", float("nan")),
            "coil_surface_spacing_hard_signed_m": by_name.get("coil_surface_spacing", float("nan")),
            "max_curvature_hard_signed_inv_m": by_name.get("max_curvature", float("nan")),
            "surface_solve_iterations": int(self._last_report.iterations),
            "surface_solve_residual_norm": float(self._last_report.residual_norm),
            "surface_solve_self_intersecting": self._last_report.self_intersecting,
            "chord_hits": int(self._last_report.chord_hits),
            "lbfgs_fallbacks": int(self._last_report.lbfgs_fallbacks),
        }
        if "hardware_keepout" in self._row_names:
            term = self._terms["hardware_keepout"]
            by_group = term.objective.per_group_proxy_min_clearance_m()
            diagnostics["hardware_keepout_proxy_min_clearance_by_group_m"] = {
                label: float(value) for label, value in by_group.items()
            }
            diagnostics["hardware_keepout_proxy_min_clearance_m"] = float(
                min(by_group.values())
            )
        return diagnostics


def _map_term_gradient(term, flat_gradient: np.ndarray, optimizable) -> np.ndarray:
    local_names = list(term.dof_names)
    target_names = list(optimizable.dof_names)
    if flat_gradient.size != len(local_names):
        raise ValueError("term gradient length does not match its free DOFs")
    index = {name: position for position, name in enumerate(target_names)}
    out = np.zeros(len(target_names))
    for position, name in enumerate(local_names):
        if name not in index:
            raise ValueError(f"term DOF {name!r} is not a free DOF of the problem")
        out[index[name]] += flat_gradient[position]
    return out


def build_single_stage_problem(
    packet: handoff.ResumePacket,
    equilibrium_path,
    settings: SingleStageSettings,
) -> SingleStageProblem:
    """Load a packet and build its single-stage problem at the packet state.

    The coils and their free DOFs come from ``packet.bs_path``; the Boozer
    surface is a fresh least-squares vacuum surface carrying the packet
    surface's discretisation and volume label. The coil-surface spacing penalty
    and row use that live Boozer surface, as the donor does. ``equilibrium_path``
    is validated here to name an existing regular file; the driver owns loading
    and classifying the run equilibrium. No optimizer step is taken.
    """
    if not isinstance(packet, handoff.ResumePacket):
        raise ValueError("packet must be a handoff.ResumePacket")
    if not isinstance(settings, SingleStageSettings):
        raise ValueError("settings must be a SingleStageSettings")
    equilibrium = Path(equilibrium_path)
    if not equilibrium.is_file():
        raise ValueError(
            f"equilibrium_path must name an existing regular file; got {str(equilibrium_path)!r}"
        )
    biot_savart = load(str(packet.bs_path))
    if not isinstance(biot_savart, BiotSavart):
        raise ValueError("packet.bs_path must hold a BiotSavart")
    loaded_surface = load(str(packet.surface_path))
    if not isinstance(loaded_surface, BoozerSurface):
        raise ValueError("packet.surface_path must hold a BoozerSurface")
    if not isinstance(loaded_surface.surface, SurfaceXYZTensorFourier):
        raise ValueError("packet Boozer surface must use SurfaceXYZTensorFourier")
    created = _fix_and_unfix_coils(biot_savart, packet, settings)
    surface = _clone_surface(loaded_surface.surface, settings)
    volume = Volume(surface)
    boozer_surface = BoozerSurface(
        biot_savart,
        surface,
        volume,
        float(settings.vol_target),
        float(settings.constraint_weight),
        options={
            "verbose": False,
            "chord_newton_warmstart": settings.chord_newton_warmstart,
        },
    )
    boozer_surface.res = {
        "iota": packet.iota,
        "G": packet.G,
        "success": True,
        "type": "ls",
        "weight_inv_modB": True,
    }
    boozer_surface.need_to_run_code = True
    _apply_winding_freedom(
        created["winding_surface"], settings.winding_surface_free, settings.device
    )
    stage2_objectives.validate_winding_frame(created["banana"])
    return SingleStageProblem(
        packet=packet,
        settings=settings,
        biot_savart=biot_savart,
        boozer_surface=boozer_surface,
    )


def _resampled_quadpoints(existing: np.ndarray, count: int, default_span: float) -> np.ndarray:
    points = np.asarray(existing, dtype=float)
    if points.size == count:
        return points.copy()
    if points.size >= 2:
        old_step = float(points[1] - points[0])
        span = float(points[-1] - points[0]) + old_step
        frac = float(points[0]) / old_step if old_step != 0.0 else 0.0
    else:
        span = float(default_span)
        frac = 0.0
    new_step = span / float(count)
    return (np.arange(int(count), dtype=float) + frac) * new_step


def _clone_surface(
    surface: SurfaceXYZTensorFourier,
    settings: SingleStageSettings | None = None,
) -> SurfaceXYZTensorFourier:
    target_mpol = int(surface.mpol) if settings is None else int(settings.mpol)
    target_ntor = int(surface.ntor) if settings is None else int(settings.ntor)
    existing_phi = np.asarray(surface.quadpoints_phi, dtype=float)
    existing_theta = np.asarray(surface.quadpoints_theta, dtype=float)
    target_nphi = existing_phi.size if settings is None else int(settings.nphi)
    target_ntheta = existing_theta.size if settings is None else int(settings.ntheta)
    if (
        target_mpol == int(surface.mpol)
        and target_ntor == int(surface.ntor)
        and target_nphi == existing_phi.size
        and target_ntheta == existing_theta.size
    ):
        copied = SurfaceXYZTensorFourier(
            mpol=target_mpol,
            ntor=target_ntor,
            stellsym=bool(surface.stellsym),
            nfp=int(surface.nfp),
            quadpoints_phi=existing_phi.copy(),
            quadpoints_theta=existing_theta.copy(),
        )
        copied.set_dofs(np.asarray(surface.get_dofs(), dtype=float).copy())
        return copied
    default_phi_span = (
        1.0 / (2.0 * int(surface.nfp)) if surface.stellsym else 1.0 / int(surface.nfp)
    )
    target_phis = _resampled_quadpoints(existing_phi, target_nphi, default_phi_span)
    target_thetas = _resampled_quadpoints(existing_theta, target_ntheta, 1.0)
    copied = SurfaceXYZTensorFourier(
        mpol=target_mpol,
        ntor=target_ntor,
        stellsym=bool(surface.stellsym),
        nfp=int(surface.nfp),
        quadpoints_phi=target_phis,
        quadpoints_theta=target_thetas,
    )
    if target_mpol == int(surface.mpol) and target_ntor == int(surface.ntor):
        copied.set_dofs(np.asarray(surface.get_dofs(), dtype=float).copy())
    else:
        resampled_source = SurfaceXYZTensorFourier(
            mpol=int(surface.mpol),
            ntor=int(surface.ntor),
            stellsym=bool(surface.stellsym),
            nfp=int(surface.nfp),
            quadpoints_phi=target_phis,
            quadpoints_theta=target_thetas,
        )
        resampled_source.set_dofs(np.asarray(surface.get_dofs(), dtype=float).copy())
        copied.least_squares_fit(np.array(resampled_source.gamma(), dtype=float, copy=True))
    return copied


def _collect_current_graph(current) -> tuple[list[object], set[int], set[int]]:
    """Collect every Optimizable node, node ID, and DOFs object ID reachable from ``current``."""
    nodes: list[object] = []
    node_ids: set[int] = set()
    dof_ids: set[int] = set()
    stack: list[object] = [current]
    while stack:
        node = stack.pop()
        if node is None or id(node) in node_ids:
            continue
        node_ids.add(id(node))
        nodes.append(node)
        dofs_obj = getattr(node, "dofs", None)
        if dofs_obj is not None:
            dof_ids.add(id(dofs_obj))
        parents = getattr(node, "parents", None)
        if parents:
            for parent in parents:
                if parent is not None and id(parent) not in node_ids:
                    stack.append(parent)
        scaled = getattr(node, "current_to_scale", None)
        if scaled is not None and id(scaled) not in node_ids:
            stack.append(scaled)
    return nodes, node_ids, dof_ids


def _fix_and_unfix_coils(biot_savart: BiotSavart, packet: handoff.ResumePacket, settings):
    biot_savart.fix_all()
    groups = packet.coil_groups
    tf_coils = biot_savart.coils[groups.tf[0] : groups.tf[0] + groups.tf[1]]
    tf_node_ids: set[int] = set()
    tf_dof_ids: set[int] = set()
    for coil in tf_coils:
        _nodes, n_ids, d_ids = _collect_current_graph(coil.current)
        tf_node_ids.update(n_ids)
        tf_dof_ids.update(d_ids)
    banana = biot_savart.coils[groups.banana[0] : groups.banana[0] + groups.banana[1]]
    unfixed_currents: set[int] = set()
    for coil in banana:
        _unfix_curve_chain(coil.curve)
        if not settings.hold_banana_current:
            _unfix_current_chain(
                coil.current, unfixed_currents, tf_node_ids, tf_dof_ids
            )
    if any(len(coil.current.dof_names) > 0 for coil in tf_coils):
        raise ValueError(
            "unfixing banana coil currents unexpectedly freed a TF coil current"
        )
    surface = _first_winding_surface(banana)
    return {"banana": banana, "winding_surface": surface}


def _unfix_current_chain(
    current,
    unfixed_ids: set[int],
    tf_node_ids: set[int],
    tf_dof_ids: set[int],
) -> None:
    nodes, node_ids, dof_ids = _collect_current_graph(current)
    if (node_ids & tf_node_ids) or (dof_ids & tf_dof_ids):
        raise ValueError(
            "banana coil current shares an underlying Current or DOFs object with a TF coil"
        )
    for node in nodes:
        if (
            id(node) not in unfixed_ids
            and hasattr(node, "local_unfix_all")
            and len(node.local_full_dof_names) > 0
        ):
            node.local_unfix_all()
            unfixed_ids.add(id(node))


def _unfix_curve_chain(curve) -> None:
    source = curve
    seen = set()
    while source is not None and id(source) not in seen:
        seen.add(id(source))
        if hasattr(source, "local_unfix_all") and len(source.local_full_dof_names) > 0:
            source.local_unfix_all()
        source = getattr(source, "curve", None)


def _first_winding_surface(curves):
    for curve in curves:
        source = curve
        seen = set()
        while source is not None and id(source) not in seen:
            seen.add(id(source))
            surface = getattr(source, "surf", None)
            if surface is not None:
                return surface
            source = getattr(source, "curve", None)
    return None


def _apply_winding_freedom(
    surface, freedom: WindingSurfaceFreedom, device: constraint_table.DeviceSpec
) -> None:
    if surface is None:
        if any((freedom.mpol, freedom.ntor, freedom.r0, freedom.minor)):
            raise ValueError(
                "winding-surface freedom requires a CurveCWSFourierCPP winding surface"
            )
        return
    names = list(surface.local_full_dof_names)
    if freedom.mpol > int(surface.mpol) or freedom.ntor > int(surface.ntor):
        raise ValueError(
            "winding-surface freedom exceeds the loaded winding surface modes "
            f"(mpol={surface.mpol}, ntor={surface.ntor}); got "
            f"mpol={freedom.mpol}, ntor={freedom.ntor}"
        )
    if freedom.r0 and "rc(0,0)" not in names:
        raise ValueError("winding surface has no rc(0,0) DOF for --winding-surface-free-r0")
    if freedom.minor:
        for name in ("rc(1,0)", "zs(1,0)"):
            if name not in names:
                raise ValueError(
                    f"winding surface has no {name} DOF for --winding-surface-free-minor"
                )
    stage2_objectives._configure_winding_surface_shape_dofs(
        surface, free_r0=freedom.r0, free_minor=freedom.minor, device=device
    )
    size_modes = {"rc(0,0)", "rc(1,0)", "zs(1,0)"}
    for name in names:
        if name in size_modes:
            continue
        match = _mode_of(name)
        if match is None:
            continue
        m, n = match
        if m <= freedom.mpol and abs(n) <= freedom.ntor:
            surface.unfix(name)


def _mode_of(name: str):
    if "(" not in name or ")" not in name:
        return None
    body = name[name.index("(") + 1 : name.index(")")]
    parts = body.split(",")
    if len(parts) != 2:
        return None
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return None


def offgrid_flux_surface_gate(
    problem: SingleStageProblem, max_bn_over_b: float
) -> OffgridGateResult:
    """Measure ``max |B.n| / |B|`` on a fresh 4x grid of the outer surface.

    The gate passes only when the maximum is finite and at or below
    ``max_bn_over_b`` (dimensionless, in [1e-12, 1e6]).
    """
    if not isinstance(problem, SingleStageProblem):
        raise ValueError("problem must be a SingleStageProblem")
    threshold = _positive_value("max_bn_over_b", max_bn_over_b)
    surface = _copy_surface_to_grid(problem.boozer_surface.surface, 4)
    gamma = np.asarray(surface.gamma(), dtype=float)
    unit_normal = np.asarray(surface.normal(), dtype=float)
    magnitude = np.linalg.norm(unit_normal, axis=2)
    if np.any(~np.isfinite(magnitude)) or np.any(magnitude <= 0.0):
        return OffgridGateResult(False, float("nan"))
    unit_normal = unit_normal / magnitude[:, :, None]
    problem.biot_savart.set_points(gamma.reshape((-1, 3)))
    field = np.asarray(problem.biot_savart.B(), dtype=float).reshape(gamma.shape)
    mod_b = np.linalg.norm(field, axis=2)
    if np.any(~np.isfinite(mod_b)) or np.any(mod_b <= 0.0):
        return OffgridGateResult(False, float("nan"))
    maximum = float(np.max(np.abs(np.sum(field * unit_normal, axis=2) / mod_b)))
    return OffgridGateResult(bool(math.isfinite(maximum) and maximum <= threshold), maximum)
