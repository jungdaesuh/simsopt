"""Single owner of the coil-clearance ALM constraint rows and the device limits.

Every ALM row has one name, unit, block, scale rule and activity tolerance, and
both stages (Stage 2 and single stage) share one row order. A row's ALM scale
turns its signed physical residual ``g`` (feasible when ``g <= 0``) into the
dimensionless ``g / s`` that the augmented Lagrangian penalizes, so equal
relative breaches of different rows cost the same. The device limits come from
a JSON file at run time (:func:`load_device_spec`); no device number lives in
code.

This module imports numpy and the standard library only.
"""

from __future__ import annotations

import argparse
import dataclasses
import enum
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal

import numpy as np

Stage = Literal["stage2", "single_stage"]

_STAGES: Final[tuple[str, ...]] = ("stage2", "single_stage")
# Inputs that act as scales, thresholds or smoothing widths lie in this range.
_POSITIVE_MIN: Final[float] = 1e-12
_POSITIVE_MAX: Final[float] = 1e6
# Equal to alm_adapter.ALM_SCHEMA_VERSION; a test keeps the two in step.
_SCALE_RULES_SCHEMA: Final[str] = "alm_normalized_constraints_v2"


class ScaleRule(enum.Enum):
    THRESHOLD = "threshold"  # s = |resolved threshold| (in the row's unit)
    FIXED = "fixed"  # s = row.fixed_scale


class Block(enum.Enum):
    GEOMETRY = "geometry"
    CURRENT = "current"
    SURFACE = "surface"


@dataclasses.dataclass(frozen=True)
class ConstraintRow:
    name: str
    unit: str  # "m", "1/m", "rad", "A", or "1" for a dimensionless row
    block: Block
    rule: ScaleRule
    fixed_scale: float | None  # set only for FIXED rows
    live_threshold: bool  # threshold recomputed at every evaluation


def _row(
    name: str, unit: str, block: Block, *, fixed_scale: float | None = None, live: bool = False
) -> ConstraintRow:
    rule = ScaleRule.THRESHOLD if fixed_scale is None else ScaleRule.FIXED
    return ConstraintRow(name, unit, block, rule, fixed_scale, live)


# Keep-out and vessel-band terms already normalize their shortfalls.
# Their dimensionless rows need no further scaling.
_ROWS: Final[tuple[ConstraintRow, ...]] = (
    _row("coil_coil_spacing", "m", Block.GEOMETRY),
    _row("coil_surface_spacing", "m", Block.GEOMETRY),
    _row("max_curvature", "1/m", Block.GEOMETRY),
    _row("coil_length_upper_bound", "m", Block.GEOMETRY),
    _row("coil_length_min", "m", Block.GEOMETRY),
    _row("poloidal_extent", "rad", Block.GEOMETRY),
    _row("width_min", "m", Block.GEOMETRY),
    _row("width_max", "m", Block.GEOMETRY),
    _row("self_intersect", "m", Block.GEOMETRY),
    _row("self_distance", "m", Block.GEOMETRY),
    _row("hardware_keepout", "1", Block.GEOMETRY, fixed_scale=1.0),
    _row("vessel_wall_band", "1", Block.GEOMETRY, fixed_scale=1.0),
    _row("banana_current_upper_bound", "A", Block.CURRENT),
    _row("lcfs_major_radius", "m", Block.SURFACE, live=True),
    _row("lcfs_outboard_edge", "m", Block.SURFACE, live=True),
    _row("lcfs_inboard_edge", "m", Block.SURFACE, live=True),
    _row("lcfs_minor_radius", "m", Block.SURFACE, live=True),
)

CONSTRAINT_ROWS: Mapping[str, ConstraintRow] = MappingProxyType({row.name: row for row in _ROWS})
ROW_ORDER: tuple[str, ...] = tuple(CONSTRAINT_ROWS)
_STAGE2_ROWS: Final[frozenset[str]] = frozenset(
    {
        "coil_coil_spacing",
        "coil_surface_spacing",
        "max_curvature",
        "coil_length_upper_bound",
        "coil_length_min",
        "poloidal_extent",
        "width_min",
        "width_max",
        "self_distance",
        "hardware_keepout",
        "banana_current_upper_bound",
    }
)
STAGE_ROWS: Mapping[Stage, tuple[str, ...]] = MappingProxyType(
    {
        "stage2": tuple(name for name in ROW_ORDER if name in _STAGE2_ROWS),
        "single_stage": tuple(name for name in ROW_ORDER if name != "self_distance"),
    }
)
ACTIVITY_TOLERANCE_FRACTION: Final[float] = 1e-3


@dataclasses.dataclass(frozen=True)
class ResolvedRows:
    stage: Stage
    names: tuple[str, ...]
    blocks: tuple[str, ...]
    thresholds: np.ndarray  # float64, read-only, same order as names
    scales: np.ndarray  # float64, read-only
    activity_tolerances: np.ndarray  # float64, read-only, physical units
    sources: tuple[str, ...]  # "threshold:<row>" or "fixed:<row>"


def _checked_stage(stage: object) -> Stage:
    if not isinstance(stage, str) or stage not in _STAGES:
        raise ValueError(f"stage must be 'stage2' or 'single_stage'; got {stage!r}")
    return "stage2" if stage == "stage2" else "single_stage"


def _real_value(name: str, value: object) -> float:
    """``value`` as a finite float; bools, complex numbers and strings are rejected."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number; got {value!r}")
    value_f = float(value)
    if not math.isfinite(value_f):
        raise ValueError(f"{name} must be finite; got {value!r}")
    return value_f


def _in_positive_range(name: str, value: object) -> float:
    value_f = _real_value(name, value)
    if not _POSITIVE_MIN <= value_f <= _POSITIVE_MAX:
        raise ValueError(f"{name} must lie in [1e-12, 1e6]; got {value!r}")
    return value_f


def _checked_names(stage: Stage, names: object) -> tuple[str, ...]:
    """``names`` materialized once; a duplicate-free subsequence of the stage's rows."""
    if isinstance(names, (str, bytes, Mapping)) or not isinstance(names, Sequence):
        raise ValueError(f"names must be a sequence of row names; got {names!r}")
    names_tuple = tuple(names)
    allowed = STAGE_ROWS[stage]
    previous = -1
    for name in names_tuple:
        if not isinstance(name, str) or name not in allowed:
            raise ValueError(f"names: {name!r} is not a {stage} row")
        position = allowed.index(name)
        if position <= previous:
            raise ValueError(f"names must be duplicate-free and in ROW_ORDER; {name!r} is out of place")
        previous = position
    return names_tuple


def _checked_keys(label: str, mapping: object) -> Mapping[str, object]:
    if not isinstance(mapping, Mapping):
        raise ValueError(f"{label} must be a mapping from row name to value; got {mapping!r}")
    for key in mapping:
        if key not in CONSTRAINT_ROWS:
            raise ValueError(f"{label}: {key!r} is not a constraint row")
    return mapping


def _read_only(values: list[float]) -> np.ndarray:
    array = np.array(values, dtype=np.float64)
    array.setflags(write=False)
    return array


def resolve_rows(
    stage: Stage,
    names: Sequence[str],
    thresholds: Mapping[str, float],
    *,
    activity_tolerances: Mapping[str, float] | None = None,
) -> ResolvedRows:
    """Scale, block, activity tolerance and provenance of each requested row.

    ``thresholds`` holds the limit in force for every requested row (FIXED rows
    included, for reporting). ``activity_tolerances`` (physical units) holds
    finite positive values keyed by requested rows. Without it, every row's
    tolerance is ``ACTIVITY_TOLERANCE_FRACTION * scale``. With it:

    - ``stage2``: every requested row needs a key (Stage 2 derives one
      tolerance per row from its smoothing widths); a missing row raises.
    - ``single_stage``: a row without a key gets
      ``ACTIVITY_TOLERANCE_FRACTION * scale``.
    """
    stage = _checked_stage(stage)
    names_tuple = _checked_names(stage, names)
    threshold_map = _checked_keys("thresholds", thresholds)
    tolerance_map = (
        MappingProxyType({})
        if activity_tolerances is None
        else _checked_keys("activity_tolerances", activity_tolerances)
    )
    for key in tolerance_map:
        if key not in names_tuple:
            raise ValueError(f"activity_tolerances: {key!r} is not a requested row")
    if activity_tolerances is not None and stage == "stage2":
        for name in names_tuple:
            if name not in tolerance_map:
                raise ValueError(f"activity_tolerances is missing row {name!r} (stage2 needs every row)")
    threshold_values: list[float] = []
    scales: list[float] = []
    tolerances: list[float] = []
    sources: list[str] = []
    for name in names_tuple:
        if name not in threshold_map:
            raise ValueError(f"thresholds is missing row {name!r}")
        threshold = _in_positive_range(f"thresholds[{name!r}]", threshold_map[name])
        row = CONSTRAINT_ROWS[name]
        if row.rule is ScaleRule.THRESHOLD:
            scale, source = abs(threshold), f"threshold:{name}"
        else:
            scale, source = _real_value(f"{name}.fixed_scale", row.fixed_scale), f"fixed:{name}"
        scale = _in_positive_range(f"scale of {name!r}", scale)
        if name in tolerance_map:
            tolerance = _real_value(f"activity_tolerances[{name!r}]", tolerance_map[name])
            if tolerance <= 0.0:
                raise ValueError(f"activity_tolerances[{name!r}] must be > 0; got {tolerance!r}")
        else:
            tolerance = ACTIVITY_TOLERANCE_FRACTION * scale
        threshold_values.append(threshold)
        scales.append(scale)
        tolerances.append(tolerance)
        sources.append(source)
    return ResolvedRows(
        stage=stage,
        names=names_tuple,
        blocks=tuple(CONSTRAINT_ROWS[name].block.value for name in names_tuple),
        thresholds=_read_only(threshold_values),
        scales=_read_only(scales),
        activity_tolerances=_read_only(tolerances),
        sources=tuple(sources),
    )


def checkpoint_row_revision(names: Sequence[str]) -> str:
    """Identify changed ALM row formulas in a transition checkpoint.

    Saved evaluations and multipliers depend on the hardware objective even
    when the units and scales are unchanged. Other rows retain their tag.
    """
    return "_keepout_2" if "hardware_keepout" in names else ""


def scale_rules_digest(stage: Stage) -> str:
    """sha256 of the stage's row set, each row's scale attributes, the activity
    fraction and the normalization schema, over canonical JSON."""
    stage = _checked_stage(stage)
    rows = STAGE_ROWS[stage]
    content = {
        "activity_tolerance_fraction": ACTIVITY_TOLERANCE_FRACTION,
        "rows": [
            {
                "block": CONSTRAINT_ROWS[name].block.value,
                "fixed_scale": CONSTRAINT_ROWS[name].fixed_scale,
                "live_threshold": CONSTRAINT_ROWS[name].live_threshold,
                "name": CONSTRAINT_ROWS[name].name,
                "rule": CONSTRAINT_ROWS[name].rule.value,
                "unit": CONSTRAINT_ROWS[name].unit,
            }
            for name in rows
        ],
        "schema": _SCALE_RULES_SCHEMA,
        "stage_rows": list(rows),
    }
    canonical = json.dumps(content, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


@dataclasses.dataclass(frozen=True)
class DeviceSpec:
    """Device and design limits, read from a JSON object with exactly these keys.

    Units are in the suffix: ``_a`` amperes, ``_m`` metres, ``_m3`` cubic
    metres, ``_rad`` radians; ``_n`` and ``_b`` filament counts and
    ``tf_coil_count`` are integers, and ``toroidal_flux_s`` is the dimensionless
    VMEC normalized toroidal-flux label s in [0, 1]. Every length, radius, volume
    and angle, both hard current limits, ``coil_length_min_fraction`` and both
    winding-radius corridor bounds are positive; ``channel_inner_radius_margin_m``
    accepts zero. The two default currents carry a sign and only need to be
    finite.

    - ``tf_current_hard_limit_a``, ``banana_current_hard_limit_a``: current limits.
    - ``coil_length_target_m``, ``coil_length_hard_limit_m``: coil length target and cap.
    - ``coil_length_min_fraction``: the length floor as a fraction of the target.
    - ``coil_coil_min_dist_m``, ``coil_plasma_min_dist_m``: minimum clearances.
    - ``channel_width_binormal_m``, ``channel_depth_normal_m``: winding channel size.
    - ``channel_inner_radius_margin_m``: inner-radius margin of the winding channel
      (>= 0, metres).
    - ``single_filament_min_bend_radius_m``: smallest bend radius of one filament.
    - ``finite_build_numfilaments_n``, ``finite_build_numfilaments_b``: filament
      counts of the finite-build pack (normal, binormal).
    - ``finite_build_gapsize_n_m``, ``finite_build_gapsize_b_m``: centre-to-centre
      filament spacing of the pack (normal, binormal).
    - ``width_min_m``, ``width_max_m``: coil width limits (min < max).
    - ``poloidal_extent_half_width_rad``: poloidal half-width limit.
    - ``hardware_keepout_safety_margin_m``: margin added to hardware keep-out.
    - ``vacuum_vessel_major_radius_m``, ``vacuum_vessel_minor_radius_m``: vessel.
    - ``tf_coil_count``, ``tf_coil_major_radius_m``, ``tf_coil_minor_radius_m``:
      TF coil count and the major and minor radii of each equally spaced TF circle.
    - ``winding_surface_major_radius_m``, ``winding_minor_radius_m``: winding surface.
    - ``winding_surface_major_radius_min_m``,
      ``winding_surface_major_radius_max_m``: corridor for a freed winding-surface
      major radius (min < max).
    - ``winding_minor_radius_min_m``, ``winding_minor_radius_max_m``: corridor for
      a freed winding-surface minor radius (min < max).
    - ``target_lcfs_search_min_major_radius_m``: smallest target LCFS major
      radius the geometry preflight considers, metres.
    - ``target_lcfs_search_step_m``: step between target LCFS major-radius
      preflight candidates, metres.
    - ``tf_current_default_a``, ``banana_current_default_a``: default currents.
    - ``volume_target_m3``: plasma volume target.
    - ``toroidal_flux_s``: VMEC normalized toroidal-flux label s of the target
      equilibrium, dimensionless in [0, 1].
    - ``pack_width_binormal_m``, ``pack_depth_normal_m``: conductor pack envelope.
    """

    tf_current_hard_limit_a: float
    banana_current_hard_limit_a: float
    coil_length_target_m: float
    coil_length_hard_limit_m: float
    coil_length_min_fraction: float
    coil_coil_min_dist_m: float
    coil_plasma_min_dist_m: float
    channel_width_binormal_m: float
    channel_depth_normal_m: float
    channel_inner_radius_margin_m: float
    single_filament_min_bend_radius_m: float
    finite_build_numfilaments_n: int
    finite_build_numfilaments_b: int
    finite_build_gapsize_n_m: float
    finite_build_gapsize_b_m: float
    width_min_m: float
    width_max_m: float
    poloidal_extent_half_width_rad: float
    hardware_keepout_safety_margin_m: float
    vacuum_vessel_major_radius_m: float
    vacuum_vessel_minor_radius_m: float
    tf_coil_count: int
    tf_coil_major_radius_m: float
    tf_coil_minor_radius_m: float
    winding_surface_major_radius_m: float
    winding_minor_radius_m: float
    winding_surface_major_radius_min_m: float
    winding_surface_major_radius_max_m: float
    winding_minor_radius_min_m: float
    winding_minor_radius_max_m: float
    target_lcfs_search_min_major_radius_m: float
    target_lcfs_search_step_m: float
    tf_current_default_a: float
    banana_current_default_a: float
    volume_target_m3: float
    toroidal_flux_s: float
    pack_width_binormal_m: float
    pack_depth_normal_m: float

    def __post_init__(self) -> None:
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            if field.name in _DEVICE_COUNT_FIELDS:
                if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                    raise ValueError(f"{field.name} must be a positive int; got {value!r}")
                continue
            value_f = _real_value(field.name, value)
            if field.name == "toroidal_flux_s":
                if not 0.0 <= value_f <= 1.0:
                    raise ValueError(f"{field.name} must lie in [0, 1]; got {value!r}")
            elif field.name in _DEVICE_NONNEGATIVE_FIELDS:
                if value_f < 0.0:
                    raise ValueError(f"{field.name} must be >= 0; got {value!r}")
            elif field.name not in _DEVICE_SIGNED_FIELDS and value_f <= 0.0:
                raise ValueError(f"{field.name} must be positive; got {value!r}")
            object.__setattr__(self, field.name, value_f)
        if self.width_min_m >= self.width_max_m:
            raise ValueError(
                f"width_min_m must be < width_max_m; got {self.width_min_m!r} >= {self.width_max_m!r}"
            )
        for low_name, high_name in (
            ("winding_surface_major_radius_min_m", "winding_surface_major_radius_max_m"),
            ("winding_minor_radius_min_m", "winding_minor_radius_max_m"),
        ):
            low = getattr(self, low_name)
            high = getattr(self, high_name)
            if low >= high:
                raise ValueError(
                    f"{low_name} must be < {high_name}; got {low!r} >= {high!r}"
                )
        if self.target_lcfs_max_minor_radius_m <= 0.0:
            raise ValueError(
                "winding_minor_radius_m must exceed coil_plasma_min_dist_m so "
                "target_lcfs_max_minor_radius_m > 0; got "
                f"winding_minor_radius_m={self.winding_minor_radius_m!r}, "
                f"coil_plasma_min_dist_m={self.coil_plasma_min_dist_m!r}"
            )

    @property
    def max_curvature_inv_m(self) -> float:
        # A bend tighter than half the channel width does not fit the channel.
        return 1.0 / (self.channel_width_binormal_m / 2.0)

    @property
    def coil_length_min_m(self) -> float:
        return self.coil_length_target_m * self.coil_length_min_fraction

    @property
    def target_lcfs_max_major_radius_m(self) -> float:
        """Target LCFS major-radius cap, metres."""
        return self.winding_surface_major_radius_m

    @property
    def target_lcfs_max_minor_radius_m(self) -> float:
        """Target LCFS minor-radius cap, metres (winding minor minus coil-plasma gap)."""
        return self.winding_minor_radius_m - self.coil_plasma_min_dist_m

    def lcfs_outboard_edge_cap_m(self, winding_r0_m: float, winding_minor_m: float) -> float:
        """Largest outboard LCFS edge R + a that keeps the coil-plasma gap to a
        winding surface of major radius ``winding_r0_m`` and minor ``winding_minor_m``."""
        return float(winding_r0_m) + float(winding_minor_m) - self.coil_plasma_min_dist_m

    def lcfs_inboard_edge_cap_m(self, winding_r0_m: float, winding_minor_m: float) -> float:
        """Smallest inboard LCFS edge R - a that keeps the coil-plasma gap."""
        return float(winding_r0_m) - float(winding_minor_m) + self.coil_plasma_min_dist_m


_DEVICE_COUNT_FIELDS: Final[frozenset[str]] = frozenset(
    {"finite_build_numfilaments_n", "finite_build_numfilaments_b", "tf_coil_count"}
)
_DEVICE_SIGNED_FIELDS: Final[frozenset[str]] = frozenset(
    {"tf_current_default_a", "banana_current_default_a"}
)
_DEVICE_NONNEGATIVE_FIELDS: Final[frozenset[str]] = frozenset(
    {"channel_inner_radius_margin_m"}
)
DEVICE_SPEC_FIELDS: Final[tuple[str, ...]] = tuple(field.name for field in dataclasses.fields(DeviceSpec))


def load_device_spec(path: str | Path) -> DeviceSpec:
    """The :class:`DeviceSpec` in the JSON file ``path`` (an existing regular file)."""
    spec_path = Path(path)
    if not spec_path.is_file():
        raise ValueError(f"device spec path must name an existing regular file; got {str(path)!r}")
    with spec_path.open("r", encoding="utf-8") as handle:
        content = json.load(handle)
    if not isinstance(content, dict):
        raise ValueError(f"device spec {str(path)!r} must hold a JSON object")
    for key in content:
        if key not in DEVICE_SPEC_FIELDS:
            raise ValueError(f"device spec field {key!r} is unknown")
    for name in DEVICE_SPEC_FIELDS:
        if name not in content:
            raise ValueError(f"device spec field {name!r} is missing")
    return DeviceSpec(**{name: content[name] for name in DEVICE_SPEC_FIELDS})


def add_device_spec_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--device-spec",
        type=Path,
        default=None,
        metavar="PATH",
        help="JSON file holding the device limits (fields: constraint_table.DeviceSpec)",
    )


def device_spec_from_args(args: argparse.Namespace, *, required_for: str | None = None) -> DeviceSpec | None:
    """The spec named by ``--device-spec``; None without one, unless
    ``required_for`` names the feature that needs it (then ``ValueError``)."""
    path = getattr(args, "device_spec", None)
    if path is None:
        if required_for is not None:
            raise ValueError(f"--device-spec is required for {required_for}")
        return None
    return load_device_spec(path)


def device_default(value: float | None, spec: DeviceSpec | None, field: str, *, feature: str) -> float | int:
    """An explicit flag ``value``, else the spec's ``field``; a missing spec
    raises ``ValueError`` naming ``feature``."""
    if value is not None:
        return value
    if spec is None:
        raise ValueError(f"--device-spec is required for {feature}")
    if field not in DEVICE_SPEC_FIELDS:
        raise ValueError(f"{field!r} is not a DeviceSpec field")
    return getattr(spec, field)
