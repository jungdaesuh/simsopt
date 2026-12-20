"""Stage-2 coil optimization problem: flux, buildability and ALM rows.

The problem owns the TF/banana coil field, the fixed plasma surface, the
reference winding geometry and the weighted terms of the Stage-2 penalty
objective. It also returns raw signed ALM rows in physical units; the adapter
scales them once through :mod:`constraint_table`. Lengths are metres,
curvatures inverse metres, currents amperes and angles radians. The problem is
not thread-safe.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

import alm_adapter
import coil_terms
import constraint_table
import keepout
from simsopt._core import Optimizable
from simsopt._core.json import SIMSON, GSONEncoder
from simsopt._core.optimizable import load as simsopt_load
from simsopt.field.biotsavart import BiotSavart
from simsopt.field.coil import (
    Coil,
    Current,
    ScaledCurrent,
    apply_symmetries_to_curves,
    coils_via_symmetries,
)
from simsopt.field.magneticfield import MagneticField, MagneticFieldSum
from simsopt.geo.curve import create_equally_spaced_curves
from simsopt.geo.curvecwsfourier import CurveCWSFourierCPP
from simsopt.geo.curveobjectives import CurveLength, LpCurveCurvature
from simsopt.geo.finitebuild import CurveFilament, create_multifilament_grid
from simsopt.geo.framedcurve import (
    FramedCurveCentroid,
    FramedCurveFrenet,
    FramedCurveSurfaceTangent,
)
from simsopt.geo.signed_constraints import (
    smooth_max_curvature_signed_constraint,
    smooth_min_curve_curve_signed_constraint,
    smooth_min_curve_self_signed_constraint,
    smooth_min_curve_surface_signed_constraint,
)
from simsopt.geo.surfacerzfourier import SurfaceRZFourier
from simsopt.objectives.fluxobjective import SquaredFlux
from simsopt.objectives.utilities import QuadraticPenalty

_POSITIVE_MIN = 1e-12
_POSITIVE_MAX = 1e6
_SMOOTHING_EPS = float(np.finfo(float).eps)
# Term names exposed by Stage-2Problem.term_values().  ``cs`` carries the
# coil-surface penalty (the donor shares ``cc_weight`` between both distances).
_TERM_NAMES = (
    "squared_flux",
    "length",
    "length_min",
    "cc",
    "cs",
    "curvature",
    "poloidal",
    "width",
    "selfint",
    "self_envelope",
    "fold",
    "hardware_keepout",
    "vessel_keepout",
)
# The donor's ALM base terms; cc joins it only when its objective margin is
# positive, and every other term belongs to the penalty route only.
_BASE_TERM_NAMES = ("squared_flux", "cc", "self_envelope", "fold", "vessel_keepout")
# Donor adaptive-smoothing policy constants (campaign continuation policy).
_ALM_DISTANCE_GAP_NAMES = frozenset(
    {"coil_coil_spacing", "coil_surface_spacing", "surface_surface_spacing"}
)
_ALM_CURVATURE_GAP_NAMES = frozenset({"max_curvature", "poloidal_extent"})
_ALM_GAP_SHRINK_RATE = 0.25
ALM_SMOOTHING_FLOOR_FRACTION = 1.0 / 8.0
_ALM_SMOOTHING_FLOOR_FRACTION = ALM_SMOOTHING_FLOOR_FRACTION
# Geometry preflight target-radius search numerical method constants.
_GEOMETRY_PREFLIGHT_RADIUS_ROUND_DIGITS = 12
_GEOMETRY_PREFLIGHT_RADIUS_TOLERANCE_M = 1.0e-12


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


def _int_value(name: str, value: object, low: int, high: int | None = None) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, np.integer)
    ):
        raise ValueError(f"{name} must be an int; got {value!r}")
    number = int(value)
    if number < low or (high is not None and number > high):
        upper = "inf" if high is None else str(high)
        raise ValueError(f"{name} must lie in [{low}, {upper}]; got {value!r}")
    return number


def _bool_value(name: str, value: object) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a bool; got {value!r}")
    return value


def _checked_x(name: str, x: object, size: int) -> np.ndarray:
    raw = np.asarray(x)
    if raw.dtype.kind not in "fiu" or raw.ndim != 1:
        raise ValueError(
            f"{name} must be a 1-D real array; got dtype {raw.dtype}, shape {raw.shape}"
        )
    array = np.array(raw, dtype=np.float64)
    if array.size != size:
        raise ValueError(f"{name} must have length {size}; got {array.size}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite; got {array!r}")
    return array


@dataclasses.dataclass(frozen=True)
class _FiniteBuildSettings:
    """Conductor winding-pack grid and frame settings."""

    numfilaments_n: int
    numfilaments_b: int
    gapsize_n: float
    gapsize_b: float
    rotation_order: int
    frame: str

    def __post_init__(self) -> None:
        _int_value("numfilaments_n", self.numfilaments_n, 1, 16)
        _int_value("numfilaments_b", self.numfilaments_b, 1, 16)
        _positive_value("gapsize_n", self.gapsize_n)
        _positive_value("gapsize_b", self.gapsize_b)
        _int_value("rotation_order", self.rotation_order, 0, 16)
        if self.frame not in ("centroid", "frenet", "surface_tangent"):
            raise ValueError(
                "frame must be centroid, frenet or surface_tangent; "
                f"got {self.frame!r}"
            )

    @property
    def nfilaments(self) -> int:
        """Number of filaments in one banana winding pack."""
        return int(self.numfilaments_n) * int(self.numfilaments_b)

    @property
    def pack_half_extent_n_m(self) -> float:
        """Half the pack span along the normal direction, metres."""
        return 0.5 * (int(self.numfilaments_n) - 1) * float(self.gapsize_n)

    @property
    def pack_half_extent_b_m(self) -> float:
        """Half the pack span along the binormal direction, metres."""
        return 0.5 * (int(self.numfilaments_b) - 1) * float(self.gapsize_b)

    @property
    def pack_reach_m(self) -> float:
        """Worst-case corner radius of one pack cross-section, metres."""
        return float(
            np.hypot(self.pack_half_extent_n_m, self.pack_half_extent_b_m)
        )


class _FixedCoilField(MagneticField):
    """Biot-Savart field of fixed coils cached by kernel input values."""

    def __init__(self, coils) -> None:
        self._biot_savart = BiotSavart(list(coils))
        self._kernel_inputs_of_cache = None
        MagneticField.__init__(self, depends_on=list(coils))

    @property
    def coils(self):
        """The fixed coils whose field is cached."""
        return self._biot_savart.coils

    def _kernel_inputs_changed(self) -> bool:
        cached = self._kernel_inputs_of_cache
        if cached is None:
            return True
        return not (
            np.array_equal(self.get_points_cart_ref(), cached[0])
            and np.array_equal(
                [coil.current.get_value() for coil in self.coils], cached[1]
            )
            and all(
                np.array_equal(coil.curve.gamma(), gamma)
                for coil, gamma in zip(self.coils, cached[2])
            )
            and all(
                np.array_equal(coil.curve.gammadash(), gammadash)
                for coil, gammadash in zip(self.coils, cached[3])
            )
        )

    def _B_impl(self, B) -> None:
        if self._kernel_inputs_changed():
            points = self.get_points_cart()
            self._biot_savart.set_points_cart(points)
            self._kernel_inputs_of_cache = (
                points,
                np.array([coil.current.get_value() for coil in self.coils]),
                [np.array(coil.curve.gamma()) for coil in self.coils],
                [np.array(coil.curve.gammadash()) for coil in self.coils],
            )
        B[:] = self._biot_savart.B()

    def B_vjp(self, v):
        self.B()
        return self._biot_savart.B_vjp(v)

    def recompute_bell(self, parent=None) -> None:
        MagneticField.clear_cached_properties(self)

    def clear_cached_properties(self) -> None:
        MagneticField.clear_cached_properties(self)
        self._kernel_inputs_of_cache = None


class _FreeAndFixedCoilField(MagneticFieldSum):
    """Free-coil Biot-Savart plus cached fixed-coil Biot-Savart field."""

    def recompute_bell(self, parent=None) -> None:
        MagneticField.clear_cached_properties(self)

    def clear_cached_properties(self) -> None:
        super().clear_cached_properties()
        for field in self.Bfields:
            field.clear_cached_properties()


def _flux_field_with_cached_fixed_coils(coils):
    """The Biot-Savart field of ``coils`` with fixed coils cached."""
    # vacuum only (decision A5): TF plus banana coils, I = 0 plasma current.
    free_coils = [coil for coil in coils if np.any(coil.dofs_free_status)]
    fixed_coils = [coil for coil in coils if not np.any(coil.dofs_free_status)]
    if not fixed_coils:
        return BiotSavart(free_coils)
    if not free_coils:
        return _FixedCoilField(fixed_coils)
    return _FreeAndFixedCoilField(
        [BiotSavart(free_coils), _FixedCoilField(fixed_coils)]
    )


@dataclasses.dataclass(frozen=True)
class _PlasmaGeometry:
    """Working and LCFS surfaces scaled from the LCFS target major radius."""

    working_surface: SurfaceRZFourier
    lcfs_surface: SurfaceRZFourier
    working_major_radius_m: float
    working_minor_radius_m: float
    lcfs_major_radius_m: float
    lcfs_minor_radius_m: float
    scale_factor: float


@dataclasses.dataclass(frozen=True)
class _PlasmaGeometryPreflightCandidate:
    """One (s, target LCFS major radius) preflight candidate."""

    s_working: float
    target_lcfs_major_radius_m: float
    scale_factor: float
    lcfs_major_radius_m: float
    lcfs_minor_radius_m: float
    plasma_vessel_min_dist_m: float
    violations: tuple[str, ...]

    @property
    def success(self) -> bool:
        return not self.violations


@dataclasses.dataclass(frozen=True)
class _PlasmaGeometryPreflightResult:
    """The selected candidate and every candidate evaluated."""

    selected: _PlasmaGeometryPreflightCandidate
    candidates: tuple[_PlasmaGeometryPreflightCandidate, ...]


def _normalized_toroidal_flux(name: str, value: object) -> float:
    flux = _real_value(name, value)
    if not 0.0 <= flux <= 1.0:
        raise ValueError(f"{name} must lie in [0, 1]; got {value!r}")
    return flux


def _validate_target_lcfs_major_radius(value: object) -> float:
    radius = _positive_value("target LCFS major radius", value)
    return radius


def _validate_target_lcfs_minor_radius(value: object) -> float:
    radius = _positive_value("target LCFS minor radius", value)
    return radius


def _scale_surface(surface: SurfaceRZFourier, scale_factor: float):
    surface.set_dofs(np.asarray(surface.get_dofs(), dtype=float) * float(scale_factor))
    return surface


def _load_vmec_surface(
    file_loc, s: float, nphi: int, ntheta: int
) -> SurfaceRZFourier:
    surface_label = _normalized_toroidal_flux("VMEC surface label s", s)
    return SurfaceRZFourier.from_wout(
        str(file_loc),
        range="full torus",
        nphi=int(nphi),
        ntheta=int(ntheta),
        s=surface_label,
    )


def _unique_float_candidates(values) -> tuple[float, ...]:
    candidates = []
    for value in values:
        candidate = float(value)
        if not any(
            abs(candidate - existing) < _GEOMETRY_PREFLIGHT_RADIUS_TOLERANCE_M
            for existing in candidates
        ):
            candidates.append(candidate)
    return tuple(candidates)


def _default_geometry_preflight_target_lcfs_major_radius_candidates(
    target_lcfs_major_radius_m: float,
    *,
    search_min_major_radius_m: float,
    search_step_m: float,
) -> tuple[float, ...]:
    target = _validate_target_lcfs_major_radius(target_lcfs_major_radius_m)
    minimum = _positive_value(
        "target LCFS search minimum major radius", search_min_major_radius_m
    )
    step = _positive_value("target LCFS search step", search_step_m)
    values = [target]
    radius = target - step
    while radius >= minimum - _GEOMETRY_PREFLIGHT_RADIUS_TOLERANCE_M:
        values.append(round(radius, _GEOMETRY_PREFLIGHT_RADIUS_ROUND_DIGITS))
        radius -= step
    return _unique_float_candidates(values)


def _scaled_surface_surface_min_distance(surface_a, scale_factor, surface_b):
    return float(
        np.min(
            np.linalg.norm(
                surface_a.gamma().reshape((-1, 1, 3)) * float(scale_factor)
                - surface_b.gamma().reshape((1, -1, 3)),
                axis=2,
            )
        )
    )


def _select_plasma_geometry_preflight_candidate(
    *,
    lcfs_surface,
    requested_s,
    target_lcfs_major_radius_m,
    target_lcfs_minor_radius_m,
    vessel_surface,
    target_lcfs_search_min_major_radius_m,
    target_lcfs_search_step_m,
    target_lcfs_major_radius_candidates_m=None,
    distance_fn=_scaled_surface_surface_min_distance,
) -> _PlasmaGeometryPreflightResult:
    requested_surface_label = _normalized_toroidal_flux(
        "requested VMEC surface label s", requested_s
    )
    max_target_major = _validate_target_lcfs_major_radius(
        target_lcfs_major_radius_m
    )
    max_target_minor = _validate_target_lcfs_minor_radius(
        target_lcfs_minor_radius_m
    )
    resolved_s_candidates = (requested_surface_label,)
    resolved_target_candidates = (
        _default_geometry_preflight_target_lcfs_major_radius_candidates(
            max_target_major,
            search_min_major_radius_m=target_lcfs_search_min_major_radius_m,
            search_step_m=target_lcfs_search_step_m,
        )
        if target_lcfs_major_radius_candidates_m is None
        else _unique_float_candidates(
            _validate_target_lcfs_major_radius(candidate)
            for candidate in target_lcfs_major_radius_candidates_m
        )
    )
    base_lcfs_major_radius = float(lcfs_surface.major_radius())
    base_lcfs_minor_radius = float(lcfs_surface.minor_radius())
    if distance_fn is _scaled_surface_surface_min_distance:
        lcfs_points = np.asarray(
            lcfs_surface.gamma(), dtype=float
        ).reshape((-1, 3))
        vessel_points = np.asarray(
            vessel_surface.gamma(), dtype=float
        ).reshape((-1, 3))
        vessel_tree = coil_terms.point_tree(vessel_points)

        def distance(surface_a, scale_factor, surface_b):
            distances, _indices = vessel_tree.query(
                lcfs_points * float(scale_factor), k=1
            )
            return float(np.min(distances))
    else:
        distance = distance_fn
    gaps_by_target = {}
    candidates = []
    for s_candidate in resolved_s_candidates:
        for target_candidate in resolved_target_candidates:
            scale_factor = float(target_candidate) / base_lcfs_major_radius
            lcfs_minor_radius = base_lcfs_minor_radius * scale_factor
            if target_candidate not in gaps_by_target:
                gaps_by_target[target_candidate] = float(
                    distance(lcfs_surface, scale_factor, vessel_surface)
                )
            vessel_gap = gaps_by_target[target_candidate]
            violations = []
            if target_candidate > max_target_major + 1.0e-12:
                violations.append(f"lcfs_major_radius>{max_target_major:.6f}")
            if lcfs_minor_radius > max_target_minor + 1.0e-12:
                violations.append(f"lcfs_minor_radius>{max_target_minor:.6f}")
            candidates.append(
                _PlasmaGeometryPreflightCandidate(
                    s_working=float(s_candidate),
                    target_lcfs_major_radius_m=float(target_candidate),
                    scale_factor=float(scale_factor),
                    lcfs_major_radius_m=float(target_candidate),
                    lcfs_minor_radius_m=float(lcfs_minor_radius),
                    plasma_vessel_min_dist_m=float(vessel_gap),
                    violations=tuple(violations),
                )
            )
    successful = [candidate for candidate in candidates if candidate.success]
    if not successful:
        best = max(
            candidates,
            key=lambda candidate: (
                candidate.plasma_vessel_min_dist_m,
                -candidate.lcfs_minor_radius_m,
                candidate.target_lcfs_major_radius_m,
            ),
        )
        raise ValueError(
            "No Stage 2 plasma geometry preflight candidate satisfies the "
            "LCFS radius caps. Best candidate was "
            f"s={best.s_working:.6f}, "
            "target_lcfs_major_radius_m="
            f"{best.target_lcfs_major_radius_m:.6f}, "
            f"lcfs_minor_radius_m={best.lcfs_minor_radius_m:.6f}, "
            f"plasma_vessel_min_dist_m={best.plasma_vessel_min_dist_m:.6f}, "
            f"violations={list(best.violations)}."
        )
    selected = min(
        successful,
        key=lambda candidate: (
            -candidate.target_lcfs_major_radius_m,
            abs(candidate.s_working - requested_surface_label),
            candidate.s_working,
        ),
    )
    return _PlasmaGeometryPreflightResult(
        selected=selected, candidates=tuple(candidates)
    )


def _load_plasma_geometry(
    target_lcfs_major_radius_m: float,
    s_working: float,
    file_loc,
    nphi: int,
    ntheta: int,
) -> _PlasmaGeometry:
    target = _validate_target_lcfs_major_radius(target_lcfs_major_radius_m)
    surface_label = _normalized_toroidal_flux(
        "VMEC surface label s", s_working
    )
    working_surface = _load_vmec_surface(
        file_loc, surface_label, nphi, ntheta
    )
    lcfs_surface = _load_vmec_surface(file_loc, 1.0, nphi, ntheta)
    scale_factor = target / float(lcfs_surface.major_radius())
    lcfs_surface = _scale_surface(lcfs_surface, scale_factor)
    working_surface = _scale_surface(working_surface, scale_factor)
    return _PlasmaGeometry(
        working_surface=working_surface,
        lcfs_surface=lcfs_surface,
        working_major_radius_m=float(working_surface.major_radius()),
        working_minor_radius_m=float(working_surface.minor_radius()),
        lcfs_major_radius_m=float(lcfs_surface.major_radius()),
        lcfs_minor_radius_m=float(lcfs_surface.minor_radius()),
        scale_factor=float(scale_factor),
    )


def _build_reference_surfaces(
    nfp: int,
    banana_surf_radius: float,
    *,
    winding_surface_free_mpol: int,
    winding_surface_free_ntor: int,
    device: constraint_table.DeviceSpec,
):
    """Reference vessel, LCFS clearance reference and coil winding surfaces."""
    return coil_terms.build_reference_surfaces(
        nfp,
        banana_surf_radius,
        float(device.winding_surface_major_radius_m),
        coil_winding_surface_mpol=max(1, int(winding_surface_free_mpol)),
        coil_winding_surface_ntor=max(0, int(winding_surface_free_ntor)),
        device=device,
    )


def _load_plasma_surface(path, *, expected_nfp: int):
    """Load the SquaredFlux target surface, unwrapping a BoozerSurface."""
    loaded = simsopt_load(str(path))
    surface = getattr(loaded, "surface", loaded)
    if not (hasattr(surface, "nfp") and hasattr(surface, "gamma")):
        raise ValueError(
            f"--stage2-plasma-surface-path did not load a Surface (got {type(loaded).__name__})"
        )
    if int(surface.nfp) != int(expected_nfp):
        raise ValueError(
            f"--stage2-plasma-surface-path nfp {int(surface.nfp)} does not match "
            f"the equilibrium nfp {int(expected_nfp)}"
        )
    return surface


_WINDING_SIZE_MODES = ("rc(0,0)", "rc(1,0)", "zs(1,0)")


def _device_winding_size_bounds(
    device: constraint_table.DeviceSpec,
) -> dict[str, tuple[float, float]]:
    major = (
        float(device.winding_surface_major_radius_min_m),
        float(device.winding_surface_major_radius_max_m),
    )
    minor = (
        float(device.winding_minor_radius_min_m),
        float(device.winding_minor_radius_max_m),
    )
    return {
        "rc(0,0)": major,
        "rc(1,0)": minor,
        "zs(1,0)": minor,
    }


def _winding_mode_indices(name: str) -> tuple[int, int] | None:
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


def _actual_winding_free_dof_names(surf_coils: SurfaceRZFourier) -> tuple[str, ...]:
    return tuple(
        name
        for name in surf_coils.local_full_dof_names
        if not surf_coils.is_fixed(name)
    )


def gson_ready(value: object):
    """Preserve SIMSOPT GSON -Infinity/Infinity bounds while refusing NaN."""
    if isinstance(value, np.ndarray):
        return [gson_ready(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return gson_ready(value.item())
    if isinstance(value, Mapping):
        return {str(key): gson_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [gson_ready(item) for item in value]
    if isinstance(value, float):
        if math.isnan(value):
            raise ValueError("GSON payload must not contain NaN values")
        return value
    if value is None or isinstance(value, (bool, int, str)):
        return value
    raise ValueError(f"value of type {type(value).__name__} is not GSON data")


def validate_optimizable_gson(
    optimizable: Optimizable, *, context: str
) -> None:
    """Reject any NaN or non-GSON value anywhere in ``optimizable``'s GSON graph."""
    try:
        payload = json.loads(json.dumps(SIMSON(optimizable), cls=GSONEncoder))
        gson_ready(payload)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{context} {error}") from error


def _checked_bound_pair(name: str, lo: float, hi: float, *, context: str) -> tuple[float, float]:
    lo_f = float(lo)
    hi_f = float(hi)
    if math.isnan(lo_f) or math.isnan(hi_f):
        raise ValueError(f"{context} DOF {name!r} has NaN bounds [{lo_f!r}, {hi_f!r}]")
    if lo_f > hi_f:
        raise ValueError(
            f"{context} DOF {name!r} has inconsistent bounds [{lo_f}, {hi_f}]"
        )
    if lo_f == math.inf or hi_f == -math.inf:
        raise ValueError(
            f"{context} DOF {name!r} has degenerate infinite bounds [{lo_f}, {hi_f}]"
        )
    return lo_f, hi_f


def _validate_winding_size_geometry(
    surf_coils: SurfaceRZFourier,
    device: constraint_table.DeviceSpec,
    *,
    context: str,
    require_free_bounds: bool = True,
) -> None:
    """Ensure all winding-surface size modes satisfy the DeviceSpec corridor."""
    available = tuple(surf_coils.local_full_dof_names)
    lowers = np.asarray(surf_coils.local_full_lower_bounds, dtype=float)
    uppers = np.asarray(surf_coils.local_full_upper_bounds, dtype=float)
    size_bounds = _device_winding_size_bounds(device)
    for name in _WINDING_SIZE_MODES:
        if name not in available:
            continue
        idx = available.index(name)
        value = _real_value(f"{context} winding surface DOF {name!r}", surf_coils.get(name))
        dev_lo, dev_hi = size_bounds[name]
        is_fixed = bool(surf_coils.is_fixed(name))
        if not (dev_lo <= value <= dev_hi):
            kind = "fixed" if is_fixed else "free"
            raise ValueError(
                f"{context} {kind} winding surface DOF {name!r}={value} m is outside "
                f"DeviceSpec bounds [{dev_lo}, {dev_hi}] m"
            )
        if require_free_bounds and not is_fixed:
            lo, hi = _checked_bound_pair(name, lowers[idx], uppers[idx], context=context)
            if not (math.isfinite(lo) and math.isfinite(hi)):
                raise ValueError(
                    f"{context} free winding surface DOF {name!r} must have finite "
                    f"bounds within DeviceSpec [{dev_lo}, {dev_hi}] m; got [{lo}, {hi}]"
                )
            if lo < dev_lo or hi > dev_hi:
                raise ValueError(
                    f"{context} free winding surface DOF {name!r} bounds [{lo}, {hi}] m "
                    f"exceed DeviceSpec bounds [{dev_lo}, {dev_hi}] m"
                )
            if not (lo <= value <= hi):
                raise ValueError(
                    f"{context} free winding surface DOF {name!r}={value} m is outside "
                    f"its bounds [{lo}, {hi}] m"
                )


def _reconcile_inherited_winding_surface_bounds(
    surf_coils: SurfaceRZFourier,
    device: constraint_table.DeviceSpec,
) -> tuple[tuple[str, ...], dict[str, dict[str, object]]]:
    """Apply the DeviceSpec contract to inherited winding DOFs without altering the mask.

    Retains legitimate tighter stored bounds that contain the saved seed value,
    explicitly supersedes stale stored bound sides that exclude a DeviceSpec-valid
    saved seed (avoiding silent projection of the seed), and rejects inverted or
    disjoint intervals, out-of-spec fixed or free geometry, and non-size free DOFs
    outside their stored bounds.
    """
    available = tuple(surf_coils.local_full_dof_names)
    lowers = np.asarray(surf_coils.local_full_lower_bounds, dtype=float)
    uppers = np.asarray(surf_coils.local_full_upper_bounds, dtype=float)
    size_bounds = _device_winding_size_bounds(device)
    superseded: dict[str, dict[str, object]] = {}

    for idx, name in enumerate(available):
        is_fixed = bool(surf_coils.is_fixed(name))
        if not is_fixed:
            value = _real_value(
                f"loaded Stage-2 winding surface DOF {name!r}", surf_coils.get(name)
            )
            old_lo, old_hi = _checked_bound_pair(
                name, lowers[idx], uppers[idx], context="loaded Stage-2 winding surface"
            )
            if name not in size_bounds:
                if not (old_lo <= value <= old_hi):
                    raise ValueError(
                        f"loaded Stage-2 winding surface DOF {name!r}={value} is outside "
                        f"its stored bounds [{old_lo}, {old_hi}]"
                    )
                continue
            dev_lo, dev_hi = size_bounds[name]
            if not (dev_lo <= value <= dev_hi):
                raise ValueError(
                    f"loaded Stage-2 free winding surface DOF {name!r}={value} m is outside "
                    f"DeviceSpec bounds [{dev_lo}, {dev_hi}] m"
                )
            inter_lo = max(old_lo, dev_lo)
            inter_hi = min(old_hi, dev_hi)
            if inter_lo > inter_hi:
                raise ValueError(
                    f"loaded Stage-2 winding surface DOF {name!r} stored bounds "
                    f"[{old_lo}, {old_hi}] m do not intersect DeviceSpec bounds "
                    f"[{dev_lo}, {dev_hi}] m"
                )
            new_lo, new_hi = inter_lo, inter_hi
            if value < old_lo or value > old_hi:
                if value < new_lo:
                    new_lo = dev_lo
                if value > new_hi:
                    new_hi = dev_hi
                superseded[name] = {
                    "value_m": float(value),
                    "stored_bounds_m": [
                        None if not math.isfinite(old_lo) else float(old_lo),
                        None if not math.isfinite(old_hi) else float(old_hi),
                    ],
                    "applied_bounds_m": [float(new_lo), float(new_hi)],
                }
            surf_coils.set_lower_bound(name, float(new_lo))
            surf_coils.set_upper_bound(name, float(new_hi))
        elif name in size_bounds:
            value = _real_value(
                f"loaded Stage-2 fixed winding surface DOF {name!r}", surf_coils.get(name)
            )
            dev_lo, dev_hi = size_bounds[name]
            if not (dev_lo <= value <= dev_hi):
                raise ValueError(
                    f"loaded Stage-2 fixed winding surface DOF {name!r}={value} m is outside "
                    f"DeviceSpec bounds [{dev_lo}, {dev_hi}] m"
                )

    _validate_winding_size_geometry(
        surf_coils, device, context="loaded Stage-2 seed", require_free_bounds=True
    )
    return _actual_winding_free_dof_names(surf_coils), superseded


def _configure_winding_surface_shape_dofs(
    surf_coils: SurfaceRZFourier,
    *,
    free_mpol: int = 0,
    free_ntor: int = 0,
    free_r0: bool = False,
    free_minor: bool = False,
    device: constraint_table.DeviceSpec,
) -> tuple[str, ...]:
    """Fix the winding surface, then free and bound the requested size DOFs."""
    free_mpol = _int_value("free_mpol", free_mpol, 0, 16)
    free_ntor = _int_value("free_ntor", free_ntor, 0, 16)
    free_r0 = _bool_value("free_r0", free_r0)
    free_minor = _bool_value("free_minor", free_minor)
    size_bounds = _device_winding_size_bounds(device)
    requested_size_bounds = []
    if free_r0:
        requested_size_bounds.append(("rc(0,0)", size_bounds["rc(0,0)"]))
    if free_minor:
        requested_size_bounds.append(("rc(1,0)", size_bounds["rc(1,0)"]))
        requested_size_bounds.append(("zs(1,0)", size_bounds["zs(1,0)"]))
    requested_size_names = frozenset(name for name, _ in requested_size_bounds)
    surf_coils.fix_all()
    available_names = tuple(surf_coils.local_full_dof_names)
    for name, _ in requested_size_bounds:
        if name not in available_names:
            raise ValueError(f"winding surface has no {name} DOF")
    if free_mpol > 0 or free_ntor > 0:
        if free_mpol > int(surf_coils.mpol):
            raise ValueError(
                "--winding-surface-free-mpol exceeds the winding-surface mpol"
            )
        if free_ntor > int(surf_coils.ntor):
            raise ValueError(
                "--winding-surface-free-ntor exceeds the winding-surface ntor"
            )
        surf_coils.fixed_range(
            mmin=0,
            mmax=free_mpol,
            nmin=-free_ntor,
            nmax=free_ntor,
            fixed=False,
        )
        for name in _WINDING_SIZE_MODES:
            if name in available_names and name not in requested_size_names:
                surf_coils.fix(name)
    for name, (lower, upper) in requested_size_bounds:
        surf_coils.unfix(name)
        surf_coils.set_lower_bound(name, lower)
        surf_coils.set_upper_bound(name, upper)
    return _actual_winding_free_dof_names(surf_coils)


def _build_tf_coils(
    device: constraint_table.DeviceSpec, tf_current_A: float
) -> tuple[Coil, ...]:
    """Fixed circular TF coils from the DeviceSpec count and radii."""
    count = _int_value("tf_coil_count", device.tf_coil_count, 1)
    major = _positive_value(
        "tf_coil_major_radius_m", device.tf_coil_major_radius_m
    )
    minor = _positive_value(
        "tf_coil_minor_radius_m", device.tf_coil_minor_radius_m
    )
    curves = create_equally_spaced_curves(
        count,
        1,
        stellsym=False,
        R0=major,
        R1=minor,
        order=1,
    )
    coils = []
    for curve in curves:
        curve.fix_all()
        current = Current(float(tf_current_A))
        current.fix_all()
        coils.append(Coil(curve, current))
    return tuple(coils)


def _build_finite_build_banana_coils(
    master_curve: CurveCWSFourierCPP,
    total_banana_current_A: float,
    finite_build: _FiniteBuildSettings,
    surf_coils: SurfaceRZFourier,
) -> tuple[list[Coil], Current]:
    """Symmetry-expanded multi-filament banana pack sharing one net current."""
    surface_major_radius = float(surf_coils.get_rc(0, 0))
    surface_midplane_z = 0.0
    if not bool(getattr(surf_coils, "stellsym", True)) and hasattr(
        surf_coils, "get_zc"
    ):
        surface_midplane_z = float(surf_coils.get_zc(0, 0))
    filaments = create_multifilament_grid(
        master_curve,
        finite_build.numfilaments_n,
        finite_build.numfilaments_b,
        finite_build.gapsize_n,
        finite_build.gapsize_b,
        rotation_order=finite_build.rotation_order,
        frame=finite_build.frame,
        surface_major_radius=surface_major_radius,
        surface_midplane_z=surface_midplane_z,
    )
    nfilaments = finite_build.nfilaments
    net_current = ScaledCurrent(Current(1), float(total_banana_current_A))
    filament_current = ScaledCurrent(net_current, 1.0 / nfilaments)
    coils = coils_via_symmetries(
        filaments,
        [filament_current] * nfilaments,
        int(surf_coils.nfp),
        bool(surf_coils.stellsym),
    )
    return list(coils), net_current


def _curve_component(curve, kind):
    """Find a component under symmetry and filament wrappers."""
    source = curve
    seen = set()
    while source is not None and id(source) not in seen:
        seen.add(id(source))
        if isinstance(source, kind):
            return source
        source = getattr(source, "curve", None)
    return None


def _resolve_master_cws_curve(curve):
    master = _curve_component(curve, CurveCWSFourierCPP)
    if master is not None:
        return master
    raise ValueError(
        f"banana coil curve lineage has no CurveCWSFourierCPP master: {type(curve).__name__}"
    )


def validate_winding_frame(banana_coils: Sequence[Coil]) -> None:
    """Require a fixed winding major radius matching the surface-tangent frame.

    The frame stores the axis radius in metres at construction. Inspect the
    actual coils after configuring freedoms. A saved pack can already have
    a stale axis even if the current run fixes the radius.
    """
    for coil in banana_coils:
        filament = _curve_component(coil.curve, CurveFilament)
        if filament is None or not isinstance(filament.framedcurve, FramedCurveSurfaceTangent):
            continue
        master = _curve_component(filament.curve, CurveCWSFourierCPP)
        if master is None:
            continue
        if not master.surf.is_fixed("rc(0,0)"):
            raise ValueError(
                "The surface_tangent filament frame requires a fixed winding major radius. "
                "Remove --winding-surface-free-r0 or use a centroid or frenet pack."
            )
        if filament.framedcurve.major_radius != master.surf.get_rc(0, 0):
            raise ValueError(
                "The saved surface_tangent frame radius does not match the winding major radius. "
                "Rebuild the pack from its centreline with a fixed major radius."
            )


def _net_banana_current(coil: Coil) -> Current:
    """Recover the single shared net banana-current optimizable of a coil."""
    curve = coil.curve
    current = coil.current
    source = curve
    seen = set()
    while source is not None and id(source) not in seen:
        seen.add(id(source))
        if isinstance(source, CurveFilament):
            if not isinstance(current, ScaledCurrent):
                raise ValueError(
                    "loaded banana filament does not carry its shared net-current scale"
                )
            return current.current_to_scale
        source = getattr(source, "curve", None)
    return current


def _partition_loaded_coils(loaded_bs: BiotSavart, seed_path):
    """Split a saved Stage-2 field into TF and banana coils (vacuum only)."""
    # vacuum only (decision A5): reject saved proxy or VF coil groups.
    coils = list(loaded_bs.coils)
    if not coils:
        raise ValueError("loaded Stage-2 seed has no coils")
    results_path = seed_path.with_name("results.json")
    tf_count = None
    banana_count = None
    if results_path.is_file():
        with results_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        groups = payload.get("COIL_GROUPS")
        if isinstance(groups, list):
            entries = {}
            for entry in groups:
                if isinstance(entry, Mapping) and "role" in entry:
                    entries[entry["role"]] = entry
            if "proxy" in entries and _int_value(
                "proxy count", entries["proxy"].get("count", 0), 0, 10**9
            ) != 0:
                raise ValueError("vacuum Stage-2 seed has proxy coils")
            if "vf" in entries and _int_value(
                "vf count", entries["vf"].get("count", 0), 0, 10**9
            ) != 0:
                raise ValueError("vacuum Stage-2 seed has VF coils")
            tf_entry = entries.get("tf")
            banana_entry = entries.get("banana")
            if isinstance(tf_entry, Mapping) and isinstance(banana_entry, Mapping):
                tf_start = _int_value(
                    "tf start", tf_entry.get("start", 0), 0, 10**9
                )
                tf_count = _int_value(
                    "tf count", tf_entry.get("count", 0), 0, 10**9
                )
                banana_start = _int_value(
                    "banana start", banana_entry.get("start", 0), 0, 10**9
                )
                banana_count = _int_value(
                    "banana count", banana_entry.get("count", 0), 0, 10**9
                )
                if tf_start != 0 or banana_start != tf_count:
                    raise ValueError("loaded Stage-2 COIL_GROUPS are not contiguous")
    if tf_count is None or banana_count is None:
        flags = [_is_pack_or_cws(coil.curve) for coil in coils]
        if any(flags):
            first_banana = flags.index(True)
            if not all(flags[first_banana:]):
                raise ValueError("loaded Stage-2 coils are not TF then banana")
            tf_count = first_banana
            banana_count = len(coils) - first_banana
        else:
            raise ValueError(
                "loaded Stage-2 seed has no CWS banana curve and no results.json COIL_GROUPS"
            )
    if tf_count + banana_count != len(coils):
        raise ValueError(
            "loaded Stage-2 COIL_GROUPS total does not match the saved BiotSavart coils"
        )
    return list(coils[:tf_count]), list(coils[tf_count : tf_count + banana_count])


def _is_pack_or_cws(curve) -> bool:
    source = curve
    seen = set()
    while source is not None and id(source) not in seen:
        seen.add(id(source))
        if isinstance(source, (CurveFilament, CurveCWSFourierCPP)):
            return True
        source = getattr(source, "curve", None)
    return False


def _loaded_pack_settings(
    banana_coils: Sequence[Coil], master_curve: CurveCWSFourierCPP, seed_path
) -> _FiniteBuildSettings | None:
    """Reconstruct the finite-build pack settings of a loaded seed."""
    if _curve_component(banana_coils[0].curve, CurveFilament) is None:
        return None
    metadata: Mapping[str, object] = {}
    results_path = Path(seed_path).with_name("results.json")
    if results_path.is_file():
        payload = json.loads(results_path.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError(
                "results.json alongside the Stage-2 seed must hold a JSON object"
            )
        metadata = payload
    dns = []
    dbs = []
    framed = None
    for coil in banana_coils:
        source = coil.curve
        seen = set()
        while source is not None and id(source) not in seen:
            seen.add(id(source))
            if isinstance(source, CurveFilament):
                framed = source.framedcurve
                if not any(abs(source.dn - value) < 1e-12 for value in dns):
                    dns.append(float(source.dn))
                if not any(abs(source.db - value) < 1e-12 for value in dbs):
                    dbs.append(float(source.db))
                break
            source = getattr(source, "curve", None)
    dns.sort()
    dbs.sort()
    gapsize_n = None if len(dns) < 2 else dns[1] - dns[0]
    gapsize_b = None if len(dbs) < 2 else dbs[1] - dbs[0]
    rotation = getattr(framed, "rotation", None)
    rotation_order = int(getattr(rotation, "order", 0))
    if isinstance(framed, FramedCurveSurfaceTangent):
        frame = "surface_tangent"
    elif isinstance(framed, FramedCurveFrenet):
        frame = "frenet"
    elif isinstance(framed, FramedCurveCentroid):
        frame = "centroid"
    else:
        raise ValueError("loaded banana pack frame type is not recognised")
    num_n = max(1, len(dns))
    num_b = max(1, len(dbs))
    if metadata.get("FINITEBUILD_NUMFILAMENTS_N") is not None:
        num_n = _int_value(
            "FINITEBUILD_NUMFILAMENTS_N",
            metadata["FINITEBUILD_NUMFILAMENTS_N"],
            1,
            16,
        )
    if metadata.get("FINITEBUILD_NUMFILAMENTS_B") is not None:
        num_b = _int_value(
            "FINITEBUILD_NUMFILAMENTS_B",
            metadata["FINITEBUILD_NUMFILAMENTS_B"],
            1,
            16,
        )
    if metadata.get("FINITEBUILD_GAPSIZE_N_M") is not None:
        gapsize_n = _positive_value(
            "FINITEBUILD_GAPSIZE_N_M", metadata["FINITEBUILD_GAPSIZE_N_M"]
        )
    if metadata.get("FINITEBUILD_GAPSIZE_B_M") is not None:
        gapsize_b = _positive_value(
            "FINITEBUILD_GAPSIZE_B_M", metadata["FINITEBUILD_GAPSIZE_B_M"]
        )
    if gapsize_n is None:
        raise ValueError(
            "loaded finite-build pack has fewer than two normal filament "
            "offsets and no FINITEBUILD_GAPSIZE_N_M metadata"
        )
    if gapsize_b is None:
        raise ValueError(
            "loaded finite-build pack has fewer than two binormal filament "
            "offsets and no FINITEBUILD_GAPSIZE_B_M metadata"
        )
    gapsize_n = _positive_value("gapsize_n", gapsize_n)
    gapsize_b = _positive_value("gapsize_b", gapsize_b)
    if metadata.get("FINITEBUILD_ROTATION_ORDER") is not None:
        rotation_order = _int_value(
            "FINITEBUILD_ROTATION_ORDER",
            metadata["FINITEBUILD_ROTATION_ORDER"],
            0,
            16,
        )
    if metadata.get("FINITEBUILD_FRAME") is not None:
        frame = str(metadata["FINITEBUILD_FRAME"])
    return _FiniteBuildSettings(
        numfilaments_n=num_n,
        numfilaments_b=num_b,
        gapsize_n=gapsize_n,
        gapsize_b=gapsize_b,
        rotation_order=rotation_order,
        frame=frame,
    )


def _map_flat_gradient(
    flat_gradient: np.ndarray,
    local_names: Sequence[str],
    target_names: Sequence[str],
) -> np.ndarray:
    """Move a gradient from one Optimizable dof order to the problem order."""
    gradient = np.asarray(flat_gradient, dtype=float)
    if gradient.size != len(local_names):
        raise ValueError("term gradient length does not match its free DOFs")
    index = {name: position for position, name in enumerate(target_names)}
    out = np.zeros(len(target_names))
    for position, name in enumerate(local_names):
        if name not in index:
            raise ValueError(
                f"term DOF {name!r} is not a free DOF of the Stage-2 field"
            )
        out[index[name]] += gradient[position]
    return out


@dataclasses.dataclass
class _Term:
    """One weighted penalty term with its objective."""

    name: str
    weight: float
    objective: Optimizable | None
    scale: float = 1.0

    def value(self) -> float:
        if self.objective is None:
            return 0.0
        return float(self.objective.J()) / self.scale

    def gradient(self, target_names: Sequence[str]) -> np.ndarray:
        """Gradient of the unweighted value in the field DOF order."""
        if self.objective is None:
            return np.zeros(len(target_names))
        flat = np.asarray(self.objective.dJ(), dtype=float)
        local_names = list(self.objective.dof_names)
        if flat.size != len(local_names):
            derivative = self.objective.dJ(partials=True)
            flat = np.asarray(derivative(self.objective), dtype=float)
        return _map_flat_gradient(flat, local_names, target_names) / self.scale


@dataclasses.dataclass
class _Stage2Snapshot:
    x: np.ndarray
    last_term_values: dict[str, float]
    last_value: float
    last_grad: np.ndarray
    last_base_value: float
    last_base_grad: np.ndarray
    last_rows: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None
    last_thresholds: dict[str, float]


@dataclasses.dataclass
class _Evaluation:
    value: float
    grad: np.ndarray
    base_value: float
    base_grad: np.ndarray
    term_values: dict[str, float]
    rows: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None
    thresholds: dict[str, float]
    spacing: Mapping[str, float]


def _current_magnitude_and_cotangent(current) -> tuple[float, float]:
    value = float(current.get_value())
    if value != 0.0:
        return abs(value), float(np.sign(value))
    leaf = current
    seen = set()
    while hasattr(leaf, "current_to_scale") and id(leaf) not in seen:
        seen.add(id(leaf))
        leaf = leaf.current_to_scale
    lower = np.asarray(getattr(leaf, "local_lower_bounds", []), dtype=float)
    upper = np.asarray(getattr(leaf, "local_upper_bounds", []), dtype=float)
    if lower.size == 1 and upper.size == 1:
        if lower[0] == 0.0 < upper[0]:
            return 0.0, 1.0
        if lower[0] < upper[0] == 0.0:
            return 0.0, -1.0
    return 0.0, 0.0


def _stage2_activity_tolerances(
    row_names: Sequence[str],
    *,
    distance_smoothing: float,
    curvature_smoothing: float,
    self_distance_smoothing: float,
) -> dict[str, float]:
    """Donor Stage-2 smoothing-derived activity tolerances, physical units."""
    distance = max(
        coil_terms.softmin_selection_window(distance_smoothing),
        _SMOOTHING_EPS,
    )
    curvature = max(4.0 * float(curvature_smoothing), _SMOOTHING_EPS)
    values = {
        "coil_coil_spacing": distance,
        "coil_surface_spacing": distance,
        "max_curvature": curvature,
        "coil_length_upper_bound": 1e-3,
        "coil_length_min": 1e-3,
        "poloidal_extent": max(float(curvature_smoothing), _SMOOTHING_EPS),
        "width_min": 1e-3,
        "width_max": 1e-3,
        "self_distance": max(
            coil_terms.softmin_selection_window(self_distance_smoothing),
            _SMOOTHING_EPS,
        ),
        "hardware_keepout": 1e-6,
        "banana_current_upper_bound": 1e-3,
    }
    missing = [name for name in row_names if name not in values]
    if missing:
        raise ValueError(f"no Stage-2 activity tolerance for rows {missing}")
    return {name: float(values[name]) for name in row_names}


def _normalized_gap_counts(
    history_entry: Mapping[str, object]
) -> dict[str, int]:
    names = [str(name) for name in history_entry["constraint_names"]]
    gaps = np.asarray(
        history_entry["surrogate_minus_hard_normalized_gap"], dtype=float
    )
    mismatches = [
        bool(value)
        for value in history_entry["surrogate_hard_sign_mismatch_by_constraint"]
    ]
    tolerance = float(history_entry["effective_feasibility_tolerance"])
    counts = {"distance": 0, "curvature": 0}
    for index, name in enumerate(names):
        if not (mismatches[index] or abs(float(gaps[index])) > tolerance):
            continue
        if name in _ALM_DISTANCE_GAP_NAMES:
            counts["distance"] += 1
        if name in _ALM_CURVATURE_GAP_NAMES:
            counts["curvature"] += 1
    return counts


def adapt_alm_smoothing_from_history(
    distance_smoothing: float,
    curvature_smoothing: float,
    history_entry: Mapping[str, object],
    *,
    distance_smoothing_min: float,
    curvature_smoothing_min: float,
) -> dict[str, object]:
    counts = _normalized_gap_counts(history_entry)

    def shrink(smoothing: float, floor: float, count: int) -> float:
        factor = 1.0 / (1.0 + _ALM_GAP_SHRINK_RATE * float(count))
        return max(float(floor), float(smoothing) * factor)

    return {
        "distance_smoothing": shrink(
            distance_smoothing, distance_smoothing_min, counts["distance"]
        ),
        "curvature_smoothing": shrink(
            curvature_smoothing, curvature_smoothing_min, counts["curvature"]
        ),
        "gap_counts": counts,
    }


@dataclasses.dataclass
class AlmSmoothingState:
    """Mutable outer-boundary smoothing widths and adaptation history for Stage-2 ALM."""

    distance_smoothing: float
    curvature_smoothing: float
    distance_smoothing_min: float
    curvature_smoothing_min: float
    events: list[dict[str, object]] = dataclasses.field(default_factory=list)
    processed_outer_iterations: set[int] = dataclasses.field(default_factory=set)


_AlmSmoothingState = AlmSmoothingState


def _segment_exact_clearance_fields(
    objective_curves: Sequence, lcfs_surface: SurfaceRZFourier
) -> dict[str, object]:
    """Piecewise-linear closed-polyline spacing diagnostics (no pass/fail)."""

    def segments(gamma):
        points = np.asarray(gamma, dtype=float)
        return np.ascontiguousarray(
            np.stack((points, np.roll(points, -1, axis=0)), axis=1)
        )

    def segment_segment_distance(p1, p2, q1, q2):
        u = p2 - p1
        v = q2 - q1
        w = p1 - q1
        a = float(u @ u)
        b = float(u @ v)
        c = float(v @ v)
        d = float(u @ w)
        e = float(v @ w)
        denom = a * c - b * b
        s_n, s_d = denom, denom
        t_n, t_d = denom, denom
        if denom < 1e-30:
            s_n, s_d = 0.0, 1.0
            t_n, t_d = e, c
        else:
            s_n = b * e - c * d
            t_n = a * e - b * d
            if s_n < 0.0:
                s_n = 0.0
                t_n = e
                t_d = c
            elif s_n > s_d:
                s_n = s_d
                t_n = e + b
                t_d = c
        if t_n < 0.0:
            t_n = 0.0
            if -d < 0.0:
                s_n = 0.0
            elif -d > a:
                s_n = s_d
            else:
                s_n = -d
                s_d = a
        elif t_n > t_d:
            t_n = t_d
            if -d + b < 0.0:
                s_n = 0.0
            elif -d + b > a:
                s_n = s_d
            else:
                s_n = -d + b
                s_d = a
        sc = 0.0 if abs(s_n) < 1e-30 else s_n / s_d
        tc = 0.0 if abs(t_n) < 1e-30 else t_n / t_d
        diff = w + sc * u - tc * v
        return float(np.linalg.norm(diff))

    def curve_curve_min(curves):
        gammas = [np.asarray(curve.gamma(), dtype=float) for curve in curves]
        segs = [segments(gamma) for gamma in gammas]
        best = float("inf")
        for i in range(len(segs)):
            for j in range(i):
                pd = np.linalg.norm(
                    gammas[i][:, None, :] - gammas[j][None, :, :], axis=2
                )
                candidate = float(np.min(pd))
                endpoint = np.minimum.reduce(
                    (
                        pd,
                        np.roll(pd, -1, axis=0),
                        np.roll(pd, -1, axis=1),
                        np.roll(np.roll(pd, -1, axis=0), -1, axis=1),
                    )
                )
                lengths_i = np.linalg.norm(
                    segs[i][:, 1] - segs[i][:, 0], axis=1
                )
                lengths_j = np.linalg.norm(
                    segs[j][:, 1] - segs[j][:, 0], axis=1
                )
                lower = endpoint - (lengths_i[:, None] + lengths_j[None, :])
                for row, col in np.argwhere(lower < candidate):
                    dist = segment_segment_distance(
                        segs[i][row, 0],
                        segs[i][row, 1],
                        segs[j][col, 0],
                        segs[j][col, 1],
                    )
                    if dist < candidate:
                        candidate = dist
                best = min(best, candidate)
        return float(best)

    def curve_surface_min(curves):
        points = np.ascontiguousarray(
            np.asarray(lcfs_surface.gamma(), dtype=float).reshape((-1, 3))
        )
        best = float("inf")
        for curve in curves:
            segs = segments(curve.gamma())
            starts = segs[:, 0]
            chords = segs[:, 1] - segs[:, 0]
            chord_sq = np.einsum("ij,ij->i", chords, chords)
            for index in range(starts.shape[0]):
                offsets = points - starts[index]
                if chord_sq[index] < 1.0e-30:
                    dist = float(np.min(np.linalg.norm(offsets, axis=1)))
                else:
                    t = np.clip(offsets @ chords[index] / chord_sq[index], 0.0, 1.0)
                    dist = float(
                        np.min(
                            np.linalg.norm(
                                offsets - t[:, None] * chords[index], axis=1
                            )
                        )
                    )
                if dist < best:
                    best = dist
        return float(best)

    return {
        "CURVE_CURVE_MIN_DIST_SEGMENT_EXACT": curve_curve_min(objective_curves),
        "CURVE_CURVE_MIN_DIST_SEGMENT_EXACT_METHOD": (
            "closed_chord_polyline_segment_segment"
        ),
        "CURVE_SURFACE_MIN_DIST_SEGMENT_EXACT": curve_surface_min(objective_curves),
        "CURVE_SURFACE_MIN_DIST_SEGMENT_EXACT_METHOD": (
            "closed_chord_polyline_segment_to_surface_point_cloud"
        ),
    }


class Stage2Problem:
    """Stage-2 coil optimization problem against a fixed plasma surface.

    The free DOFs are the banana-curve geometry, the shared banana current and
    any selected winding-surface modes. ``evaluate_alm_raw`` returns raw signed
    rows in physical units; ``value_and_grad`` returns the weighted penalty
    total. The problem is not thread-safe.
    """

    def __init__(self, settings) -> None:
        self._settings = settings
        self._device = settings.device
        if not isinstance(self._device, constraint_table.DeviceSpec):
            raise ValueError("device must be a constraint_table.DeviceSpec")
        self._equilibrium_path = settings.equilibrium_path
        self._nphi = int(settings.nphi)
        self._ntheta = int(settings.ntheta)
        self._finite_build = self._resolve_finite_build_settings(settings)
        self._smoothing = {
            "distance": float(settings.alm_controls.smoothing["distance"]),
            "curvature": float(settings.alm_controls.smoothing["curvature"]),
            "self_distance": float(settings.alm_controls.smoothing["self_distance"]),
        }
        self._load_geometry_and_coils()
        self._configure_terms()
        self._resolve_rows()
        self._last_term_values = {name: 0.0 for name in _TERM_NAMES}
        self._last_value = float("nan")
        self._last_grad = np.full(len(self.dof_names), float("nan"))
        self._last_base_value = float("nan")
        self._last_base_grad = np.full(len(self.dof_names), float("nan"))
        self._last_rows = None
        self._last_thresholds = dict(self._thresholds)

    # -- construction -------------------------------------------------------

    def _resolve_finite_build_settings(self, settings):
        if not _bool_value("finite_build", settings.finite_build):
            return None
        return _FiniteBuildSettings(
            numfilaments_n=settings.finitebuild_numfilaments_n,
            numfilaments_b=settings.finitebuild_numfilaments_b,
            gapsize_n=settings.finitebuild_gapsize_n,
            gapsize_b=settings.finitebuild_gapsize_b,
            rotation_order=settings.finitebuild_rotation_order,
            frame=settings.finitebuild_frame,
        )

    def _load_geometry_and_coils(self) -> None:
        settings = self._settings
        device = self._device
        equilibrium = str(self._equilibrium_path)
        lcfs_probe = _load_vmec_surface(equilibrium, 1.0, self._nphi, self._ntheta)
        self._nfp = int(lcfs_probe.nfp)
        references = _build_reference_surfaces(
            self._nfp,
            float(settings.banana_surf_radius),
            winding_surface_free_mpol=int(settings.winding_surface_free_mpol),
            winding_surface_free_ntor=int(settings.winding_surface_free_ntor),
            device=device,
        )
        self._reference_surfaces = references
        target_lcfs_major = _validate_target_lcfs_major_radius(
            device.target_lcfs_max_major_radius_m
        )
        target_lcfs_minor = _validate_target_lcfs_minor_radius(
            device.target_lcfs_max_minor_radius_m
        )
        requested_s = _normalized_toroidal_flux(
            "--toroidal-flux", settings.toroidal_flux_s
        )
        preflight = _select_plasma_geometry_preflight_candidate(
            lcfs_surface=lcfs_probe,
            requested_s=requested_s,
            target_lcfs_major_radius_m=target_lcfs_major,
            target_lcfs_minor_radius_m=target_lcfs_minor,
            vessel_surface=references.vessel,
            target_lcfs_search_min_major_radius_m=(
                device.target_lcfs_search_min_major_radius_m
            ),
            target_lcfs_search_step_m=device.target_lcfs_search_step_m,
        )
        selected = preflight.selected
        geometry = _load_plasma_geometry(
            selected.target_lcfs_major_radius_m,
            selected.s_working,
            equilibrium,
            self._nphi,
            self._ntheta,
        )
        if geometry.lcfs_minor_radius_m > target_lcfs_minor:
            raise ValueError(
                "Scaled LCFS minor radius "
                f"{geometry.lcfs_minor_radius_m:.6f} m exceeds the target LCFS "
                f"minor-radius cap {target_lcfs_minor:.6f} m"
            )
        self._plasma_geometry = geometry
        if settings.stage2_plasma_surface_path is None:
            self._working_surface = geometry.working_surface
        else:
            self._working_surface = _load_plasma_surface(
                settings.stage2_plasma_surface_path, expected_nfp=self._nfp
            )
        if int(self._working_surface.nfp) != self._nfp:
            raise ValueError("Stage 2 geometry preflight selected inconsistent NFP")
        self._lcfs_surface = geometry.lcfs_surface

        if settings.stage2_bs_path is not None:
            self._load_seed_coils(settings)
        else:
            self._build_fresh_coils(settings)
        validate_winding_frame(self._banana_coils)
        self._banana_curve_name = self._banana_curve.name
        self._objective_curves = tuple(self._objective_curves)
        self._winding_surface = self._banana_curve.surf
        self._winding_surface_free_dof_names = tuple(
            self._winding_surface_free_dof_names
        )
        self._coils = tuple(self._biot_savart.coils)
        self._curves = tuple(coil.curve for coil in self._coils)
        self._dof_names = tuple(self._biot_savart.dof_names)
        self._flux_field = _flux_field_with_cached_fixed_coils(
            self._biot_savart.coils
        )

    def _build_fresh_coils(self, settings) -> None:
        device = self._device
        self._tf_coils = _build_tf_coils(device, float(settings.tf_current_A))
        self._winding_surface = (
            self._reference_surfaces.coil_winding_surface
        )
        self._winding_surface_superseded_bounds: dict[str, dict[str, object]] = {}
        self._winding_surface_free_dof_names = (
            _configure_winding_surface_shape_dofs(
                self._winding_surface,
                free_mpol=int(settings.winding_surface_free_mpol),
                free_ntor=int(settings.winding_surface_free_ntor),
                free_r0=bool(settings.winding_surface_free_r0),
                free_minor=bool(settings.winding_surface_free_minor),
                device=device,
            )
        )
        _validate_winding_size_geometry(
            self._winding_surface,
            device,
            context="fresh Stage-2 build",
            require_free_bounds=True,
        )
        master = CurveCWSFourierCPP(
            np.linspace(0.0, 1.0, int(settings.num_quadpoints), endpoint=False),
            order=int(settings.order),
            surf=self._winding_surface,
        )
        master.set("phic(0)", float(settings.phi_center))
        master.set("thetac(0)", float(settings.theta_center))
        master.set("phic(1)", float(settings.phi_width))
        master.set("thetas(1)", float(settings.theta_width))
        self._banana_curve = master
        if self._finite_build is not None:
            banana_coils, net_current = _build_finite_build_banana_coils(
                master,
                float(settings.banana_init_current_A),
                self._finite_build,
                self._winding_surface,
            )
            self._banana_net_current = net_current
            self._banana_current_optimizable = net_current
            self._banana_coils = tuple(banana_coils)
            self._objective_curves = apply_symmetries_to_curves(
                [master],
                int(self._winding_surface.nfp),
                bool(self._winding_surface.stellsym),
            )
        else:
            net_current = ScaledCurrent(
                Current(1), float(settings.banana_init_current_A)
            )
            self._banana_net_current = net_current
            banana_coils = coils_via_symmetries(
                [master],
                [net_current],
                int(self._winding_surface.nfp),
                bool(self._winding_surface.stellsym),
            )
            self._banana_current_optimizable = banana_coils[0].current
            self._banana_coils = tuple(banana_coils)
            self._objective_curves = tuple(
                coil.curve for coil in self._banana_coils
            )
        self._apply_pin_current(settings)
        self._initial_banana_current_A = float(
            self._banana_current_optimizable.get_value()
        )
        # vacuum only (decision A5): the field has TF and banana groups only.
        self._biot_savart = BiotSavart(
            list(self._tf_coils) + list(self._banana_coils)
        )
        self._tf_current_A = float(self._tf_coils[0].current.get_value())

    def _load_seed_coils(self, settings) -> None:
        seed_path = settings.stage2_bs_path
        loaded = simsopt_load(str(seed_path))
        if not isinstance(loaded, BiotSavart):
            raise ValueError("--stage2-bs-path must hold a BiotSavart")
        tf_coils, banana_coils = _partition_loaded_coils(loaded, seed_path)
        if not banana_coils:
            raise ValueError("loaded Stage-2 seed has no banana coils")
        master = _resolve_master_cws_curve(banana_coils[0].curve)
        for coil in banana_coils[1:]:
            if _resolve_master_cws_curve(coil.curve) is not master:
                raise ValueError("loaded Stage-2 banana coils do not share one master curve")
        self._banana_curve = master
        self._tf_coils = tuple(tf_coils)
        if not self._tf_coils:
            raise ValueError("loaded Stage-2 seed has no TF coils")
        tf_currents: list[float] = []
        for coil in self._tf_coils:
            coil.curve.fix_all()
            coil.current.fix_all()
            current_val = _real_value(
                "loaded TF coil current", coil.current.get_value()
            )
            if current_val == 0.0:
                raise ValueError("loaded Stage-2 TF coil current must be nonzero")
            if abs(current_val) > self._device.tf_current_hard_limit_a:
                raise ValueError(
                    "loaded Stage-2 TF coil current exceeds the DeviceSpec TF current hard limit"
                )
            tf_currents.append(current_val)
        first_tf = tf_currents[0]
        if any(
            not math.isclose(val, first_tf, rel_tol=1e-9, abs_tol=1e-9)
            for val in tf_currents[1:]
        ):
            raise ValueError("loaded Stage-2 TF coils do not share one uniform current")
        requested_tf = _real_value("settings.tf_current_A", settings.tf_current_A)
        if not math.isclose(first_tf, requested_tf, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(
                "loaded Stage-2 TF coil current disagrees with requested --tf-current-A"
            )
        seed_results_path = seed_path.with_name("results.json")
        if seed_results_path.is_file():
            with seed_results_path.open("r", encoding="utf-8") as handle:
                seed_payload = json.load(handle)
            if isinstance(seed_payload, Mapping) and "TF_CURRENT_A" in seed_payload:
                declared_seed_tf = _real_value(
                    "seed results TF_CURRENT_A", seed_payload["TF_CURRENT_A"]
                )
                if not math.isclose(first_tf, declared_seed_tf, rel_tol=1e-9, abs_tol=1e-9):
                    raise ValueError(
                        "loaded Stage-2 TF coil current disagrees with seed results TF_CURRENT_A"
                    )
        self._winding_surface = master.surf
        loaded_pack = _loaded_pack_settings(
            banana_coils, master, settings.stage2_bs_path
        )
        if loaded_pack is not None:
            self._finite_build = loaded_pack
        elif self._finite_build is not None:
            net_current = _net_banana_current(banana_coils[0])
            built_coils, net_current = _build_finite_build_banana_coils(
                master,
                _real_value(
                    "loaded Stage-2 banana current", net_current.get_value()
                ),
                self._finite_build,
                self._winding_surface,
            )
            banana_coils = built_coils
        self._banana_coils = tuple(banana_coils)
        self._banana_net_current = _net_banana_current(self._banana_coils[0])
        self._banana_current_optimizable = self._banana_net_current
        self._apply_pin_current(settings)
        # vacuum only (decision A5): restore only TF and banana coil groups.
        if self._finite_build is not None:
            self._objective_curves = apply_symmetries_to_curves(
                [master],
                int(self._winding_surface.nfp),
                bool(self._winding_surface.stellsym),
            )
        else:
            self._objective_curves = tuple(
                coil.curve for coil in self._banana_coils
            )
        self._winding_surface_superseded_bounds = {}
        if (
            bool(settings.winding_surface_free_r0)
            or bool(settings.winding_surface_free_minor)
            or int(settings.winding_surface_free_mpol) > 0
            or int(settings.winding_surface_free_ntor) > 0
        ):
            self._winding_surface_free_dof_names = (
                _configure_winding_surface_shape_dofs(
                    self._winding_surface,
                    free_mpol=int(settings.winding_surface_free_mpol),
                    free_ntor=int(settings.winding_surface_free_ntor),
                    free_r0=bool(settings.winding_surface_free_r0),
                    free_minor=bool(settings.winding_surface_free_minor),
                    device=self._device,
                )
            )
            _validate_winding_size_geometry(
                self._winding_surface,
                self._device,
                context="loaded Stage-2 seed",
                require_free_bounds=True,
            )
        else:
            (
                self._winding_surface_free_dof_names,
                self._winding_surface_superseded_bounds,
            ) = _reconcile_inherited_winding_surface_bounds(
                self._winding_surface, self._device
            )
        self._initial_banana_current_A = _real_value(
            "loaded Stage-2 banana current",
            self._banana_current_optimizable.get_value(),
        )
        for coil in self._banana_coils:
            _real_value(
                "loaded Stage-2 banana coil current", coil.current.get_value()
            )
        self._biot_savart = BiotSavart(
            list(self._tf_coils) + list(self._banana_coils)
        )
        for name, val, lo, hi in zip(
            self._biot_savart.full_dof_names,
            np.asarray(self._biot_savart.full_x, dtype=float),
            np.asarray(self._biot_savart.full_lower_bounds, dtype=float),
            np.asarray(self._biot_savart.full_upper_bounds, dtype=float),
        ):
            _real_value(f"loaded Stage-2 seed DOF {name!r}", val)
            _checked_bound_pair(
                name, float(lo), float(hi), context="loaded Stage-2 seed"
            )
        for name, val, lo, hi in zip(
            self._biot_savart.dof_names,
            np.asarray(self._biot_savart.x, dtype=float),
            np.asarray(self._biot_savart.lower_bounds, dtype=float),
            np.asarray(self._biot_savart.upper_bounds, dtype=float),
        ):
            if not (lo <= val <= hi):
                raise ValueError(
                    f"loaded Stage-2 seed DOF {name!r}={val} is outside its "
                    f"stored bounds [{lo}, {hi}]"
                )
        validate_optimizable_gson(
            self._biot_savart, context="loaded Stage-2 seed"
        )
        self._tf_current_A = float(self._tf_coils[0].current.get_value())

    def _apply_pin_current(self, settings) -> None:
        if self._finite_build is None or not bool(settings.finitebuild_pin_current):
            return
        leaf = self._banana_net_current
        seen = set()
        while hasattr(leaf, "current_to_scale") and id(leaf) not in seen:
            seen.add(id(leaf))
            leaf = leaf.current_to_scale
        leaf.fix_all()

    def _configure_terms(self) -> None:
        settings = self._settings
        device = self._device
        thresholds = self._raw_thresholds(settings)
        self._raw_thresholds_map = thresholds
        finite_reach = (
            self._finite_build.pack_half_extent_n_m
            if self._finite_build is not None
            else 0.0
        )
        self._cc_threshold = thresholds["coil_coil_spacing"]
        base_cs = float(device.coil_plasma_min_dist_m)
        self._cs_threshold = base_cs + float(finite_reach)
        self._cc_objective_threshold = (
            self._cc_threshold + float(settings.cc_objective_margin)
        )
        length_target = thresholds["coil_length_upper_bound"]
        length_min_target = thresholds["coil_length_min"]

        # vacuum only (decision A5): squared flux sees the vacuum coil field.
        self._flux_objective = SquaredFlux(
            self._working_surface, self._flux_field
        )
        length_objective = CurveLength(self._banana_curve)
        self._length_objective = length_objective
        cc_objective = coil_terms.OrderedCurveCurveDistance(
            list(self._objective_curves), self._cc_objective_threshold
        )
        cs_objective = coil_terms.OrderedCurveSurfaceDistance(
            list(self._objective_curves),
            self._lcfs_surface,
            self._cs_threshold,
        )
        curvature_objective = LpCurveCurvature(
            self._banana_curve,
            int(settings.curvature_p_norm),
            thresholds["max_curvature"],
        )
        winding_fallback = float(self._winding_surface.get_rc(0, 0))
        winding_r0 = lambda: keepout.live_winding_r0(
            self._objective_curves, winding_fallback
        )
        self._winding_r0 = winding_r0
        poloidal_objective = coil_terms.PoloidalExtent(
            self._banana_curve,
            winding_fallback,
            thresholds["poloidal_extent"],
        )
        self._width_objective = coil_terms.ProjectedEllipseWidth(
            self._banana_curve,
            winding_fallback,
            float(settings.banana_surf_radius),
        )
        width_objective = QuadraticPenalty(
            self._width_objective, thresholds["width_min"], "min"
        ) + QuadraticPenalty(
            self._width_objective, thresholds["width_max"], "max"
        )
        neighbor_skip = coil_terms.self_intersect_neighbor_skip(
            self._banana_curve
        )
        self._self_intersect_objective = coil_terms.CurveSelfIntersect(
            self._banana_curve,
            thresholds["self_distance"],
            neighbor_skip,
        )
        self._self_intersect_row_skip = neighbor_skip
        if settings.self_envelope_mode == "groc":
            self._self_envelope_objective = (
                coil_terms.CurveGlobalRadiusOfCurvature(
                    self._banana_curve,
                    float(settings.self_envelope_floor),
                )
            )
        else:
            self._self_envelope_objective = coil_terms.CurveSelfDistance(
                self._banana_curve,
                float(settings.self_envelope_floor),
                self_window_m=float(settings.self_distance_window),
                sampling_margin_m=float(settings.self_envelope_sampling_margin),
            )
        fold_framed = FramedCurveSurfaceTangent(
            self._banana_curve, winding_fallback, 0.0
        )
        fold_threshold = thresholds["fold_geodesic_curvature_limit"] * (
            1.0 - float(settings.fold_geodesic_curvature_margin_fraction)
        )
        self._fold_threshold = fold_threshold
        self._fold_objective = coil_terms.CurveSurfaceGeodesicCurvature(
            fold_framed, p=2, threshold=fold_threshold
        )
        self._loaded_keepout = settings.loaded_keepout
        self._hardware_term = None
        if self._loaded_keepout is not None:
            self._hardware_term = keepout.build_keepout_term(
                self._loaded_keepout,
                self._objective_curves,
                half_w=float(device.channel_width_binormal_m) / 2.0,
                half_d=float(device.channel_depth_normal_m) / 2.0,
                winding_r0=winding_r0,
            )
        self._vessel_term = None
        if float(settings.keepout_config.vessel_weight) > 0.0:
            self._vessel_term = keepout.build_vessel_band_term(
                self._objective_curves,
                half_w=float(device.channel_width_binormal_m) / 2.0,
                half_d=float(device.channel_depth_normal_m) / 2.0,
                minimum_clearance_m=float(settings.vessel_keepout_clearance_m),
                winding_r0=winding_r0,
                vessel_r0=float(device.vacuum_vessel_major_radius_m),
                vessel_minor_radius=float(device.vacuum_vessel_minor_radius_m),
            )
        self._self_envelope_weight = (
            0.0
            if settings.self_envelope_mode == "off"
            else float(settings.self_envelope_weight)
        )
        self._terms: dict[str, _Term] = {
            "squared_flux": _Term(
                "squared_flux",
                float(settings.squared_flux_weight),
                self._flux_objective,
            ),
            "length": _Term(
                "length",
                float(settings.length_weight),
                QuadraticPenalty(length_objective, length_target, "max"),
            ),
            "length_min": _Term(
                "length_min",
                float(settings.length_min_weight),
                QuadraticPenalty(length_objective, length_min_target, "min"),
            ),
            "cc": _Term(
                "cc",
                float(settings.cc_weight),
                cc_objective,
            ),
            "cs": _Term(
                "cs",
                float(settings.cc_weight),
                cs_objective,
            ),
            "curvature": _Term(
                "curvature",
                float(settings.curvature_weight),
                curvature_objective,
            ),
            "poloidal": _Term(
                "poloidal",
                float(settings.stage2_poloidal_weight),
                poloidal_objective,
            ),
            "width": _Term(
                "width",
                float(settings.stage2_width_weight),
                width_objective,
            ),
            "selfint": _Term(
                "selfint",
                float(settings.stage2_selfint_weight),
                self._self_intersect_objective,
            ),
            "self_envelope": _Term(
                "self_envelope",
                self._self_envelope_weight,
                self._self_envelope_objective,
            ),
            "fold": _Term(
                "fold",
                float(settings.fold_weight),
                self._fold_objective,
            ),
            "hardware_keepout": _Term(
                "hardware_keepout",
                float(settings.keepout_config.weight),
                self._hardware_term,
            ),
            "vessel_keepout": _Term(
                "vessel_keepout",
                float(settings.keepout_config.vessel_weight),
                self._vessel_term,
            ),
        }
        self._base_term_names = {
            "squared_flux",
            "self_envelope",
            "fold",
            "vessel_keepout",
        }
        if float(settings.cc_objective_margin) > 0.0:
            self._base_term_names.add("cc")

    def _raw_thresholds(self, settings) -> dict[str, float]:
        device = self._device
        finite_reach = (
            self._finite_build.pack_half_extent_n_m
            if self._finite_build is not None
            else 0.0
        )
        thresholds = {
            "coil_coil_spacing": _positive_value(
                "--cc-threshold", settings.cc_threshold
            ),
            "coil_surface_spacing": _positive_value(
                "coil_surface_spacing",
                float(device.coil_plasma_min_dist_m) + float(finite_reach),
            ),
            "max_curvature": _positive_value(
                "--curvature-threshold", settings.curvature_threshold
            ),
            "coil_length_upper_bound": _positive_value(
                "--length-target", settings.length_target
            ),
            "coil_length_min": _positive_value(
                "coil_length_min",
                float(device.coil_length_min_fraction)
                * float(settings.length_target),
            ),
            "poloidal_extent": _positive_value(
                "poloidal_extent", device.poloidal_extent_half_width_rad
            ),
            "width_min": _positive_value("width_min", device.width_min_m),
            "width_max": _positive_value("width_max", device.width_max_m),
            "self_distance": _positive_value(
                "self_distance", device.single_filament_min_bend_radius_m
            ),
            "banana_current_upper_bound": _positive_value(
                "--banana-current-max-A", settings.banana_current_max_A
            ),
        }
        if settings.loaded_keepout is not None:
            loaded = settings.loaded_keepout
            required = loaded.required_clearance_m
            if required is None:
                required = min(loaded.group_margins_m.values())
            thresholds["hardware_keepout"] = _positive_value(
                "hardware_keepout", required
            )
        thresholds["fold_geodesic_curvature_limit"] = _positive_value(
            "--fold-geodesic-curvature-limit",
            settings.fold_geodesic_curvature_limit,
        )
        return thresholds

    def _resolve_rows(self) -> None:
        available = set(constraint_table.STAGE_ROWS["stage2"])
        if self._loaded_keepout is None:
            available.discard("hardware_keepout")
        self._row_names = tuple(
            name for name in constraint_table.ROW_ORDER if name in available
        )
        self._thresholds = {
            name: float(self._raw_thresholds_map[name])
            for name in self._row_names
        }
        self._resolved_rows = constraint_table.resolve_rows(
            "stage2",
            self._row_names,
            self._thresholds,
            activity_tolerances=self.alm_activity_tolerances(),
        )
        self._rows_available = available

    # -- public interface ---------------------------------------------------

    @property
    def dof_names(self) -> tuple[str, ...]:
        """Free DOF names in optimizer order."""
        return self._dof_names

    @property
    def x(self) -> np.ndarray:
        """Current free DOFs (an owned copy)."""
        return np.array(self._biot_savart.x, dtype=float, copy=True)

    @property
    def biot_savart(self) -> BiotSavart:
        """The problem's full magnetic field; callers must not change it."""
        return self._biot_savart

    @property
    def coils(self) -> tuple[Coil, ...]:
        """Coils in field order; callers must not change them."""
        return self._coils

    @property
    def banana_curve(self) -> CurveCWSFourierCPP:
        """The master banana centreline curve."""
        return self._banana_curve

    @property
    def objective_curves(self) -> tuple:
        """The symmetry-expanded banana centreline curves."""
        return self._objective_curves

    @property
    def winding_surface(self) -> SurfaceRZFourier:
        """The live winding surface embedded in the master curve."""
        return self._winding_surface

    @property
    def working_surface(self) -> SurfaceRZFourier:
        """The surface the squared-flux term is evaluated on."""
        return self._working_surface

    @property
    def lcfs_surface(self) -> SurfaceRZFourier:
        """The scaled LCFS used by the coil-surface clearance."""
        return self._lcfs_surface

    @property
    def finite_build_settings(self):
        """The finite-build pack settings, or None for filament-only."""
        return self._finite_build

    @property
    def loaded_keepout(self):
        """The loaded keep-out export, or None."""
        return self._loaded_keepout

    @property
    def hardware_term(self):
        """The hardware keep-out term, or None."""
        return self._hardware_term

    @property
    def vessel_term(self):
        """The vessel-wall band term, or None."""
        return self._vessel_term

    @property
    def thresholds(self) -> dict[str, float]:
        """Static row thresholds in physical units, keyed by row name."""
        return dict(self._thresholds)

    @property
    def view_resolved_rows(self):
        """The resolved row table in force at construction."""
        return self._resolved_rows

    def term_values(self) -> Mapping[str, float]:
        """Weighted penalty terms at the last evaluated DOF vector."""
        return dict(self._last_term_values)

    def alm_row_names(self) -> tuple[str, ...]:
        """ALM rows in ``constraint_table.STAGE_ROWS['stage2']`` order."""
        return self._row_names

    def alm_activity_tolerances(self) -> dict[str, float]:
        """Return per-row physical activity tolerances derived from live smoothing widths."""
        return _stage2_activity_tolerances(
            self._row_names,
            distance_smoothing=float(self._smoothing["distance"]),
            curvature_smoothing=float(self._smoothing["curvature"]),
            self_distance_smoothing=float(self._smoothing["self_distance"]),
        )

    def set_alm_smoothing(self, distance: float, curvature: float) -> None:
        """Update live Stage-2 ALM distance and curvature smoothing widths."""
        self._smoothing["distance"] = float(distance)
        self._smoothing["curvature"] = float(curvature)

    def _alm_smoothing_widths(self) -> tuple[float, float]:
        return float(self._smoothing["distance"]), float(self._smoothing["curvature"])

    def snapshot(self):
        """Opaque copy of the DOFs and last evaluation state."""
        rows = None
        if self._last_rows is not None:
            rows = tuple(np.array(array, dtype=float, copy=True) for array in self._last_rows)
        return _Stage2Snapshot(
            x=np.array(self._biot_savart.x, dtype=float, copy=True),
            last_term_values=dict(self._last_term_values),
            last_value=float(self._last_value),
            last_grad=np.array(self._last_grad, dtype=float, copy=True),
            last_base_value=float(self._last_base_value),
            last_base_grad=np.array(self._last_base_grad, dtype=float, copy=True),
            last_rows=rows,
            last_thresholds=dict(self._last_thresholds),
        )

    def restore(self, snapshot) -> None:
        """Restore a snapshot's DOFs and last evaluation state (copied arrays)."""
        if not isinstance(snapshot, _Stage2Snapshot):
            raise ValueError("snapshot must come from Stage2Problem.snapshot")
        self._biot_savart.x = np.array(snapshot.x, dtype=float, copy=True)
        self._last_term_values = dict(snapshot.last_term_values)
        self._last_value = float(snapshot.last_value)
        self._last_grad = np.array(snapshot.last_grad, dtype=float, copy=True)
        self._last_base_value = float(snapshot.last_base_value)
        self._last_base_grad = np.array(
            snapshot.last_base_grad, dtype=float, copy=True
        )
        if snapshot.last_rows is None:
            self._last_rows = None
        else:
            self._last_rows = tuple(
                np.array(array, dtype=float, copy=True)
                for array in snapshot.last_rows
            )
        self._last_thresholds = dict(snapshot.last_thresholds)

    def _checked_x(self, x: object) -> np.ndarray:
        return _checked_x("x", x, len(self._dof_names))

    # -- evaluation ---------------------------------------------------------

    def _hard_curve_curve_min(self) -> float | None:
        points = [
            np.asarray(curve.gamma(), dtype=float)
            for curve in self._objective_curves
        ]
        trees = [coil_terms.point_tree(point) for point in points]
        minima = [
            coil_terms.pairwise_block_min(
                points[index], points[previous], right_tree=trees[previous]
            )
            for index in range(len(points))
            for previous in range(index)
        ]
        if not minima:
            return None
        return float(min(minima))

    def _hard_curve_surface_min(self) -> float:
        surface_points, tree = coil_terms.surface_points_and_tree(
            self._lcfs_surface
        )
        return float(
            min(
                coil_terms.pairwise_block_min(
                    np.asarray(curve.gamma(), dtype=float),
                    surface_points,
                    right_tree=tree,
                )
                for curve in self._objective_curves
            )
        )

    def _spacing_values(self) -> dict[str, float | None]:
        cc_min = self._hard_curve_curve_min()
        return {
            "coil_coil_spacing_min_m": cc_min,
            "coil_surface_spacing_min_m": self._hard_curve_surface_min(),
        }

    def _evaluate(self, x: np.ndarray, *, with_rows: bool) -> _Evaluation:
        self._biot_savart.x = np.array(x, dtype=float, copy=True)
        target_names = self._dof_names
        term_values: dict[str, float] = {}
        total_value = 0.0
        total_grad = np.zeros(len(target_names))
        base_value = 0.0
        base_grad = np.zeros(len(target_names))
        hardware_hinge = None
        for name in _TERM_NAMES:
            term = self._terms[name]
            raw_value = term.value()
            weighted = float(term.weight) * raw_value
            term_values[name] = weighted
            total_value += weighted
            if with_rows and name == "hardware_keepout" and term.objective is not None:
                # A clear squared hinge has zero derivative at and below contact.
                raw_grad = (
                    term.gradient(target_names) if raw_value != 0.0 else np.zeros(len(target_names))
                )
                hardware_hinge = raw_value, raw_grad
                gradient = float(term.weight) * raw_grad
            elif term.weight != 0.0 and term.objective is not None:
                gradient = float(term.weight) * term.gradient(target_names)
            else:
                gradient = np.zeros(len(target_names))
            total_grad = total_grad + gradient
            if name in self._base_term_names:
                base_value += weighted
                base_grad = base_grad + gradient
        rows = None
        thresholds = {name: float(self._thresholds[name]) for name in self._row_names}
        spacing = self._spacing_values()
        if with_rows:
            rows = self._row_values(thresholds, spacing, hardware_hinge)
        return _Evaluation(
            value=float(total_value),
            grad=np.array(total_grad, dtype=float, copy=True),
            base_value=float(base_value),
            base_grad=np.array(base_grad, dtype=float, copy=True),
            term_values=term_values,
            rows=rows,
            thresholds=thresholds,
            spacing=spacing,
        )

    @staticmethod
    def _evaluation_is_finite(evaluation: _Evaluation) -> bool:
        vectors = [evaluation.grad, np.array([evaluation.value]), evaluation.base_grad, np.array([evaluation.base_value])]
        vectors.extend(np.array([value]) for value in evaluation.term_values.values())
        if not all(np.all(np.isfinite(array)) for array in vectors):
            return False
        if evaluation.rows is not None:
            if not all(np.all(np.isfinite(array)) for array in evaluation.rows):
                return False
        return True

    def _publish_evaluation(self, evaluation: _Evaluation) -> None:
        self._last_term_values = {
            name: float(evaluation.term_values[name]) for name in _TERM_NAMES
        }
        self._last_value = float(evaluation.value)
        self._last_grad = np.array(evaluation.grad, dtype=float, copy=True)
        self._last_base_value = float(evaluation.base_value)
        self._last_base_grad = np.array(evaluation.base_grad, dtype=float, copy=True)
        self._last_rows = (
            None
            if evaluation.rows is None
            else tuple(
                np.array(array, dtype=float, copy=True)
                for array in evaluation.rows
            )
        )
        self._last_thresholds = dict(evaluation.thresholds)

    def value_and_grad(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        """Penalty objective and gradient at ``x``; sets the DOFs."""
        checked = self._checked_x(x)
        entry = np.array(self._biot_savart.x, dtype=float, copy=True)
        try:
            evaluation = self._evaluate(checked, with_rows=False)
            if not self._evaluation_is_finite(evaluation):
                self._biot_savart.x = entry
                return float("nan"), np.full(len(self._dof_names), float("nan"))
            self._publish_evaluation(evaluation)
            return evaluation.value, np.array(evaluation.grad, dtype=float, copy=True)
        except BaseException:
            self._biot_savart.x = entry
            raise

    def evaluate_alm_raw(self, x: np.ndarray) -> alm_adapter.RawEvaluation:
        """Raw ALM rows and base objective at ``x``.

        Hardware uses the unweighted squared hinge for optimization and
        the signed worst clearance shortfall for feasibility and dual updates.
        """
        checked = self._checked_x(x)
        entry = np.array(self._biot_savart.x, dtype=float, copy=True)
        n = len(self._dof_names)
        m = len(self._row_names)
        thresholds = {name: float(self._thresholds[name]) for name in self._row_names}
        activity_tolerances = self.alm_activity_tolerances()
        rejected = lambda reason: alm_adapter.RawEvaluation(
            base_value=float("nan"),
            base_grad=np.full(n, float("nan")),
            row_names=self._row_names,
            values=np.full(m, float("nan")),
            grads=np.full((m, n), float("nan")),
            hard_values=np.full(m, float("nan")),
            dual_update_values=np.full(m, float("nan")),
            thresholds=thresholds,
            rejected=True,
            diagnostics={"rejected_reason": reason},
            activity_tolerances=activity_tolerances,
        )
        try:
            evaluation = self._evaluate(checked, with_rows=True)
        except BaseException:
            self._biot_savart.x = entry
            raise
        if not self._evaluation_is_finite(evaluation):
            self._biot_savart.x = entry
            return rejected("nonfinite_evaluation")
        self._publish_evaluation(evaluation)
        values, grads, hard, dual = evaluation.rows
        return alm_adapter.RawEvaluation(
            base_value=float(evaluation.base_value),
            base_grad=np.array(evaluation.base_grad, dtype=float, copy=True),
            row_names=self._row_names,
            values=np.array(values, dtype=float, copy=True),
            grads=np.array(grads, dtype=float, copy=True),
            hard_values=np.array(hard, dtype=float, copy=True),
            dual_update_values=np.array(dual, dtype=float, copy=True),
            thresholds=dict(evaluation.thresholds),
            rejected=False,
            diagnostics=self._diagnostics(evaluation),
            activity_tolerances=activity_tolerances,
        )

    def _row_values(
        self,
        thresholds: Mapping[str, float],
        spacing: Mapping[str, float | None],
        hardware_hinge: tuple[float, np.ndarray] | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        optimizable = self._biot_savart
        distance_smoothing = float(self._smoothing["distance"])
        curvature_smoothing = float(self._smoothing["curvature"])
        self_distance_smoothing = float(self._smoothing["self_distance"])
        lookup = {name: index for index, name in enumerate(self._row_names)}
        values = np.zeros(len(self._row_names))
        grads = np.zeros((len(self._row_names), len(self._dof_names)))
        hard = np.zeros(len(self._row_names))
        dual = np.zeros(len(self._row_names))

        def put(name, value, gradient, hard_value=None, dual_value=None):
            if name not in lookup:
                return
            index = lookup[name]
            values[index] = float(value)
            grads[index] = np.asarray(gradient, dtype=float)
            h = float(value if hard_value is None else hard_value)
            d = float(value if dual_value is None else dual_value)
            hard[index] = h
            dual[index] = d

        cc_threshold = thresholds["coil_coil_spacing"]
        smooth, gradient, _hard_signed = smooth_min_curve_curve_signed_constraint(
            self._objective_curves,
            cc_threshold,
            distance_smoothing,
            optimizable,
        )
        cc_min = spacing["coil_coil_spacing_min_m"]
        hard_signed = (
            -float(cc_threshold)
            if cc_min is None
            else float(cc_threshold) - float(cc_min)
        )
        put("coil_coil_spacing", smooth, gradient, hard_signed, hard_signed)

        cs_threshold = thresholds["coil_surface_spacing"]
        smooth, gradient, _hard_signed = smooth_min_curve_surface_signed_constraint(
            self._objective_curves,
            self._lcfs_surface,
            cs_threshold,
            distance_smoothing,
            optimizable,
        )
        cs_min = spacing["coil_surface_spacing_min_m"]
        hard_signed = float(cs_threshold) - float(cs_min)
        put("coil_surface_spacing", smooth, gradient, hard_signed, hard_signed)

        curvature_threshold = thresholds["max_curvature"]
        smooth, gradient, hard_signed = smooth_max_curvature_signed_constraint(
            self._banana_curve,
            curvature_threshold,
            curvature_smoothing,
            optimizable,
        )
        put("max_curvature", smooth, gradient, hard_signed, hard_signed)

        length = float(self._length_objective.J())
        length_gradient = np.asarray(
            self._length_objective.dJ(partials=True)(optimizable), dtype=float
        )
        put(
            "coil_length_upper_bound",
            length - thresholds["coil_length_upper_bound"],
            length_gradient,
        )
        put(
            "coil_length_min",
            thresholds["coil_length_min"] - length,
            -length_gradient,
        )

        live_r0 = self._winding_r0()
        poloidal_smooth, poloidal_gradient, poloidal_hard = (
            coil_terms.smooth_max_poloidal_extent_signed_constraint(
                self._banana_curve,
                live_r0,
                thresholds["poloidal_extent"],
                curvature_smoothing,
                optimizable,
                live_winding_frame=True,
            )
        )
        put(
            "poloidal_extent",
            poloidal_smooth,
            poloidal_gradient,
            poloidal_hard,
            poloidal_hard,
        )

        width = float(self._width_objective.J())
        width_gradient = np.asarray(
            self._width_objective.dJ(partials=True)(optimizable), dtype=float
        )
        put(
            "width_min",
            thresholds["width_min"] - width,
            -width_gradient,
        )
        put(
            "width_max",
            width - thresholds["width_max"],
            width_gradient,
        )

        self_distance_smooth, self_distance_gradient, self_distance_hard = (
            smooth_min_curve_self_signed_constraint(
                self._banana_curve,
                thresholds["self_distance"],
                self._self_intersect_row_skip,
                self_distance_smoothing,
                optimizable,
            )
        )
        put(
            "self_distance",
            self_distance_smooth,
            self_distance_gradient,
            self_distance_hard,
            self_distance_hard,
        )

        if hardware_hinge is not None:
            # A squared hinge loses negative slack and can mask small breaches.
            shortfall = self._hardware_term.hard_row_value()
            put("hardware_keepout", *hardware_hinge, shortfall, shortfall)

        current_abs, current_sign = _current_magnitude_and_cotangent(
            self._banana_current_optimizable
        )
        current_signed = current_abs - thresholds["banana_current_upper_bound"]
        cotangent = np.array([current_sign], dtype=float)
        current_gradient = np.asarray(
            self._banana_current_optimizable.vjp(cotangent)(optimizable),
            dtype=float,
        )
        put(
            "banana_current_upper_bound",
            current_signed,
            current_gradient,
            current_signed,
            current_signed,
        )
        return values, grads, hard, dual

    def _diagnostics(self, evaluation: _Evaluation | None = None) -> dict[str, object]:
        if evaluation is None:
            if self._last_rows is None:
                return {"rejected_reason": "not_evaluated"}
            _values, _grads, hard, _dual = self._last_rows
            rows = {name: float(hard[i]) for i, name in enumerate(self._row_names)}
            spacing = self._spacing_values()
        else:
            _values, _grads, hard, _dual = evaluation.rows
            rows = {name: float(hard[i]) for i, name in enumerate(self._row_names)}
            spacing = evaluation.spacing
        diagnostics: dict[str, object] = {
            "coil_coil_spacing_hard_signed_m": rows.get(
                "coil_coil_spacing", float("nan")
            ),
            "coil_surface_spacing_hard_signed_m": rows.get(
                "coil_surface_spacing", float("nan")
            ),
            "max_curvature_hard_signed_inv_m": rows.get(
                "max_curvature", float("nan")
            ),
            "coil_coil_spacing_min_proxy": spacing["coil_coil_spacing_min_m"],
            "coil_surface_spacing_min_proxy": spacing["coil_surface_spacing_min_m"],
        }
        if self._hardware_term is not None:
            by_group = self._hardware_term.per_group_proxy_min_clearance_m()
            diagnostics["hardware_keepout_proxy_min_clearance_by_group_m"] = {
                label: float(value) for label, value in by_group.items()
            }
            diagnostics["hardware_keepout_proxy_min_clearance_m"] = float(
                min(by_group.values())
            )
        return diagnostics

    # -- driver helpers -----------------------------------------------------

    def _final_evaluation(self) -> _Evaluation:
        evaluation = self._evaluate(self._checked_x(self.x), with_rows=True)
        if self._evaluation_is_finite(evaluation):
            self._publish_evaluation(evaluation)
        return evaluation

    def set_x(self, x: np.ndarray) -> None:
        """Assign validated free DOF vector ``x`` to the Stage-2 problem."""
        self._set_dofs_impl(x)

    _set_x = set_x
    _set_alm_smoothing = set_alm_smoothing
    _alm_activity_tolerances = alm_activity_tolerances

    def _set_dofs_impl(self, x: np.ndarray) -> None:
        self._biot_savart.x = np.array(
            self._checked_x(x), dtype=float, copy=True
        )

    def validate_export_winding_bounds(self) -> None:
        """Revalidate winding-surface size modes and free bounds before export."""
        _validate_winding_size_geometry(
            self._winding_surface,
            self._device,
            context="exported Stage-2 winding surface",
            require_free_bounds=True,
        )

    @property
    def winding_surface_superseded_bounds(self) -> Mapping[str, Mapping[str, object]]:
        """Deep copy of inherited winding-surface size bounds superseded by DeviceSpec."""
        return copy.deepcopy(self._winding_surface_superseded_bounds)

    @property
    def actual_winding_surface_free_r0(self) -> bool:
        """Whether the winding-surface major-radius mode ``rc(0,0)`` is free."""
        return "rc(0,0)" in self._winding_surface_free_dof_names

    @property
    def actual_winding_surface_free_minor(self) -> bool:
        """Whether either winding-surface minor-radius mode ``rc(1,0)`` or ``zs(1,0)`` is free."""
        return any(
            name in self._winding_surface_free_dof_names
            for name in ("rc(1,0)", "zs(1,0)")
        )

    @property
    def actual_winding_surface_free_mpol(self) -> int:
        """Maximum free non-size poloidal mode number, at least the requested ``free_mpol``."""
        actual = 0
        for name in self._winding_surface_free_dof_names:
            if name in _WINDING_SIZE_MODES:
                continue
            indices = _winding_mode_indices(name)
            if indices is not None:
                actual = max(actual, int(indices[0]))
        return max(actual, int(self._settings.winding_surface_free_mpol))

    @property
    def actual_winding_surface_free_ntor(self) -> int:
        """Maximum free non-size toroidal mode number, at least the requested ``free_ntor``."""
        actual = 0
        for name in self._winding_surface_free_dof_names:
            if name in _WINDING_SIZE_MODES:
                continue
            indices = _winding_mode_indices(name)
            if indices is not None:
                actual = max(actual, abs(int(indices[1])))
        return max(actual, int(self._settings.winding_surface_free_ntor))

    def _alm_base_bounds(self):
        lower = np.asarray(self._biot_savart.lower_bounds, dtype=float)
        upper = np.asarray(self._biot_savart.upper_bounds, dtype=float)
        if lower.size != len(self._dof_names) or upper.size != len(self._dof_names):
            return None
        pairs = []
        for name, lo, hi in zip(self._dof_names, lower, upper):
            lo_f, hi_f = _checked_bound_pair(
                name, float(lo), float(hi), context="Stage-2 ALM"
            )
            pairs.append(
                (
                    None if not math.isfinite(lo_f) else lo_f,
                    None if not math.isfinite(hi_f) else hi_f,
                )
            )
        return tuple(pairs)

    def _penalty_bounds(self) -> list[tuple[float | None, float | None]]:
        lower = np.asarray(self._biot_savart.lower_bounds, dtype=float).copy()
        upper = np.asarray(self._biot_savart.upper_bounds, dtype=float).copy()
        settings = self._settings
        if (
            self._banana_current_optimizable is not None
            and not (
                self._finite_build is not None
                and bool(settings.finitebuild_pin_current)
            )
        ):
            leaf = self._banana_current_optimizable
            scale = 1.0
            seen = set()
            while hasattr(leaf, "current_to_scale") and id(leaf) not in seen:
                seen.add(id(leaf))
                scale *= float(leaf.scale)
                leaf = leaf.current_to_scale
            leaf_names = list(leaf.dof_names)
            match = None
            for index, name in enumerate(self._dof_names):
                if name in leaf_names:
                    match = index
                    break
            if match is not None and abs(scale) > 0.0:
                limit = float(settings.banana_current_max_A) / abs(scale)
                loaded_seed = float(self._initial_banana_current_A)
                seed = (
                    loaded_seed
                    if settings.stage2_bs_path is not None and loaded_seed != 0.0
                    else float(settings.banana_init_current_A)
                )
                if np.sign(seed) == np.sign(scale):
                    lower[match] = max(float(lower[match]), 0.0)
                    upper[match] = min(float(upper[match]), limit)
                else:
                    lower[match] = max(float(lower[match]), -limit)
                    upper[match] = min(float(upper[match]), 0.0)
        bounds = []
        for name, lo, hi in zip(self._dof_names, lower, upper):
            lo_f, hi_f = _checked_bound_pair(
                name, float(lo), float(hi), context="Stage-2 penalty"
            )
            bounds.append(
                (
                    None if not math.isfinite(lo_f) else lo_f,
                    None if not math.isfinite(hi_f) else hi_f,
                )
            )
        return bounds

    def _packet_centreline_coils(self):
        if self._finite_build is not None:
            centreline = coils_via_symmetries(
                [self._banana_curve],
                [self._banana_net_current],
                int(self._winding_surface.nfp),
                bool(self._winding_surface.stellsym),
            )
            return tuple(centreline)
        return tuple(self._banana_coils)

    def _final_metrics(self, evaluation: _Evaluation) -> dict[str, object]:
        settings = self._settings
        values, _grads, hard, _dual = evaluation.rows
        row_by_name = {
            name: float(values[index]) for index, name in enumerate(self._row_names)
        }
        hard_by_name = {
            name: float(hard[index]) for index, name in enumerate(self._row_names)
        }
        spacing = evaluation.spacing
        length = float(self._length_objective.J())
        curvature = np.asarray(self._banana_curve.kappa(), dtype=float)
        max_curvature = float(np.max(curvature))
        live_r0 = self._winding_r0()
        poloidal_extent = coil_terms.max_poloidal_extent_rad(
            self._banana_curve, live_r0
        )
        width = float(self._width_objective.J())
        self_intersect_penalty = float(self._self_intersect_objective.J())
        shortest_self_distance = float(
            self._self_intersect_objective.shortest_self_distance()
        )
        self_envelope_penalty = float(self._self_envelope_objective.J())
        shortest_groc = getattr(self._self_envelope_objective, "shortest_groc", None)
        groc_radius = None if shortest_groc is None else float(shortest_groc())
        shortest_envelope = getattr(
            self._self_envelope_objective, "shortest_self_distance", None
        )
        if callable(shortest_envelope):
            self_envelope_min_dist = float(shortest_envelope())
        elif groc_radius is not None:
            # The donor's GROC diagnostic reports twice the point-tangent radius.
            self_envelope_min_dist = 2.0 * float(groc_radius)
        else:
            self_envelope_min_dist = None
        fold_penalty = float(self._fold_objective.J())
        fold_max = float(self._fold_objective.max_abs_geodesic_curvature())
        fold_limit = float(self._raw_thresholds_map["fold_geodesic_curvature_limit"])
        fold_ok = bool(fold_max <= fold_limit)
        banana_current = float(self._banana_current_optimizable.get_value())
        tf_current = float(self._tf_coils[0].current.get_value())
        self._biot_savart.set_points(
            np.asarray(self._working_surface.gamma(), dtype=float).reshape((-1, 3))
        )
        gamma = np.asarray(self._working_surface.gamma(), dtype=float)
        unitn = np.asarray(self._working_surface.unitnormal(), dtype=float)
        magnetic_field = np.asarray(self._biot_savart.B(), dtype=float).reshape(
            gamma.shape
        )
        field_error = float(
            np.mean(
                np.abs(np.sum(magnetic_field * unitn, axis=2))
                / np.linalg.norm(magnetic_field, axis=2)
            )
        )
        lcfs_points, lcfs_tree = coil_terms.surface_points_and_tree(
            self._lcfs_surface
        )
        vessel_points = np.asarray(
            self._reference_surfaces.vessel.gamma(), dtype=float
        ).reshape((-1, 3))
        plasma_vessel_min_dist = coil_terms.pairwise_block_min(
            lcfs_points, vessel_points
        )
        keepout_fields = keepout.keepout_results_fields(
            self._loaded_keepout, self._hardware_term
        )
        vessel_fields = {
            "STAGE2_VESSEL_KEEPOUT_WEIGHT": float(
                settings.keepout_config.vessel_weight
            ),
            "STAGE2_VESSEL_KEEPOUT_PENALTY": (
                None
                if self._vessel_term is None
                else float(self._vessel_term.J())
            ),
            "STAGE2_VESSEL_KEEPOUT_PROXY_MIN_CLEARANCE_M": (
                None
                if self._vessel_term is None
                else float(self._vessel_term.proxy_min_clearance_m())
            ),
        }
        metrics = {
            "coil_length": length,
            "curve_curve_min_dist": spacing["coil_coil_spacing_min_m"],
            "curve_surface_min_dist": spacing["coil_surface_spacing_min_m"],
            "max_curvature": max_curvature,
            "poloidal_extent_rad": poloidal_extent,
            "coil_width": width,
            "self_intersect_penalty": self_intersect_penalty,
            "shortest_self_distance": shortest_self_distance,
            "self_envelope_penalty": self_envelope_penalty,
            "self_envelope_min_dist": self_envelope_min_dist,
            "self_envelope_groc_radius": groc_radius,
            "fold_penalty": fold_penalty,
            "fold_curvature_max": fold_max,
            "fold_curvature_limit": fold_limit,
            "fold_ok": fold_ok,
            "banana_current_A": banana_current,
            "tf_current_A": tf_current,
            "field_error": field_error,
            "plasma_vessel_min_dist": plasma_vessel_min_dist,
            "final_volume": float(self._working_surface.volume()),
            "row_values": row_by_name,
            "row_hard_values": hard_by_name,
            "keepout_fields": keepout_fields,
            "vessel_fields": vessel_fields,
            "self_intersecting": bool(shortest_self_distance <= 0.0),
        }
        metrics["segment_exact_fields"] = _segment_exact_clearance_fields(
            self._objective_curves, self._lcfs_surface
        )
        metrics["hardware_constraints_ok"] = bool(
            all(
                value <= 0.0
                for value in hard_by_name.values()
            )
            and fold_ok
        )
        return metrics

    def _winding_geometry_radii(self) -> tuple[float, float, float]:
        surface = self._winding_surface
        return (
            float(surface.major_radius()),
            float(surface.minor_radius()),
            float(surface.get_rc(0, 0)),
        )
