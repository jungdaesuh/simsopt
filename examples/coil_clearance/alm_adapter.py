"""The coil-clearance drivers' only door to simsopt-alm.

A driver describes its problem as an :class:`AlmProblem`: raw signed rows in
physical units (``g <= 0`` feasible) at each DOF vector, plus a snapshot and a
restore of its own state. This module scales the rows through
``constraint_table`` (one scale per row, the same in both stages), builds the
PHR augmented Lagrangian with simsopt-alm's public algebra, runs
``simsopt_alm.minimize_alm`` under the campaign continuation policy, and
writes and resumes the ALM state file. No simsopt-alm type crosses its
interface.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import tempfile
import types
from collections import OrderedDict
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final, List, Union

import numpy as np

import constraint_table
try:
    import simsopt_alm
    from simsopt_alm import (
        ALMLoopState,
        ALMOuterBoundary,
        ALMOuterStepEvent,
        ALMSettings,
        augmented_inequality_objective,
        normalize_alm_constraints,
    )
    from simsopt_alm.checkpoint import (
        ALMFeasibleIncumbentSnapshot,
        ALMTransitionSnapshot,
        alm_checkpointing,
        transition_snapshot,
    )
    from simsopt_alm.errors import UnusableEvaluation
    from simsopt_alm.history import ALMHistoryRecorder
    from simsopt_alm.policy import (
        ALMContinue,
        ALMConverge,
        ALMDualUpdateStep,
        ALMHold,
        ALMInnerPlan,
        ALMInnerPlanView,
        ALMPostInnerView,
        ALMPreInnerView,
        ALMRaisePenalty,
        ALMStalledTrialView,
        ALMStepDecision,
        DefaultContinuationPolicy,
    )

    _ALM_CORE_AVAILABLE = True
except ModuleNotFoundError:
    simsopt_alm = None
    ALMLoopState = None
    ALMOuterBoundary = None
    ALMOuterStepEvent = None
    ALMSettings = None
    augmented_inequality_objective = None
    normalize_alm_constraints = None
    ALMFeasibleIncumbentSnapshot = None
    ALMTransitionSnapshot = None
    alm_checkpointing = None
    transition_snapshot = None
    UnusableEvaluation = None
    ALMHistoryRecorder = None
    ALMContinue = None
    ALMConverge = None
    ALMDualUpdateStep = None
    ALMHold = None
    ALMInnerPlan = None
    ALMInnerPlanView = None
    ALMPostInnerView = None
    ALMPreInnerView = None
    ALMRaisePenalty = None
    ALMStalledTrialView = None
    ALMStepDecision = None
    DefaultContinuationPolicy = None
    _ALM_CORE_AVAILABLE = False

try:
    from simsopt_alm.measurement import (
        alm_penalty_schedule_tolerances,
        measure_alm_state,
    )

    _MEASUREMENT_AVAILABLE = True
except ModuleNotFoundError:
    alm_penalty_schedule_tolerances = None
    measure_alm_state = None
    _MEASUREMENT_AVAILABLE = False

JSON = Union[None, bool, int, float, str, List["JSON"], Mapping[str, "JSON"]]

ALM_SCHEMA_VERSION: Final[str] = "alm_normalized_constraints_v2"
ALM_TRANSITION_CHECKPOINT_SCHEMA_VERSION: Final[str] = "coil_clearance_alm_transition_v2"
DEFAULT_LBFGSB_MAXCOR: Final[int] = 40

# The library's accepted-iteration budget exception, exported unchanged for
# drivers that must not import simsopt_alm themselves.
if _ALM_CORE_AVAILABLE:
    ProcessBudgetExhausted = simsopt_alm.ALMProcessBudgetExhausted
else:

    class ProcessBudgetExhausted(Exception):
        """Fallback budget-exhaustion marker when simsopt-alm is not installed."""


def _require_alm_dependency(*, require_measurement: bool = True) -> None:
    if not _ALM_CORE_AVAILABLE:
        raise RuntimeError(
            "ALM mode requires the optional simsopt-alm package "
            "(install a compatible simsopt-alm revision)."
        )
    if require_measurement and not _MEASUREMENT_AVAILABLE:
        raise RuntimeError(
            "ALM mode requires simsopt-alm with simsopt_alm.measurement "
            "(install a compatible simsopt-alm revision)."
        )


def alm_core_available() -> bool:
    """Return True when the optional ``simsopt-alm`` core package is importable."""
    return bool(_ALM_CORE_AVAILABLE)


def alm_available() -> bool:
    """Return True when ``simsopt-alm`` and ``simsopt_alm.measurement`` are importable."""
    return bool(_ALM_CORE_AVAILABLE and _MEASUREMENT_AVAILABLE)


def history_max_entries() -> int | None:
    """Return the configured ``simsopt-alm`` history ring-buffer capacity."""
    return ALMSettings().history_max_entries if _ALM_CORE_AVAILABLE else 512


def require_alm_available() -> None:
    """Verify that the optional ``simsopt-alm`` dependency and measurement module are installed."""
    _require_alm_dependency(require_measurement=True)

_POSITIVE_MIN: Final[float] = 1e-12
_POSITIVE_MAX: Final[float] = 1e6
_STATE_FILE_NAME: Final[str] = "alm_state.partial.json"
# The iteration-0 checkpoint's action; a run resumed from it starts outer 1.
_INITIAL_ACTION: Final[str] = "initial_state"
# The only non-terminal outer-ending actions that a resumable boundary (outer >= 1)
# or a completed non-final outer iteration in history can carry.
_RESUMABLE_OUTER_ACTIONS: Final[frozenset[str]] = frozenset(
    {
        "dual_update",
        "penalty_increase",
        "sufficient_decrease_hold",
        "infeasible_stall_penalty_increase",
        "subproblem_limit_penalty_increase",
        "signal_mismatch_penalty_increase",
        "signal_mismatch_subproblem_limit_penalty_increase",
    }
)
_PENALTY_ONLY_ACTIONS: Final[frozenset[str]] = (
    _RESUMABLE_OUTER_ACTIONS - {"dual_update", "sufficient_decrease_hold"}
)
# Accepted points whose evaluation stays available to callbacks and checkpoints.
_RECENT_POINTS: Final[int] = 64


# --- Small local utilities ---------------------------------------------------


def _finite_alm_value(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number; got {value!r}")
    value_f = float(value)
    if not math.isfinite(value_f):
        raise ValueError(f"{name} must be finite; got {value!r}")
    return value_f


def _finite_alm_value_or_none(name: str, value: object) -> float | None:
    return None if value is None else _finite_alm_value(name, value)


def _finite_alm_integer(name: str, value: object) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an int; got {value!r}")
    return int(value)


def _finite_alm_integer_or_none(name: str, value: object) -> int | None:
    return None if value is None else _finite_alm_integer(name, value)


def _read_only(array: np.ndarray) -> np.ndarray:
    owned = np.array(array, dtype=np.float64)
    owned.setflags(write=False)
    return owned


def _owned_copy(value: object) -> JSON:
    """A plain JSON copy: arrays and tuples become lists, mappings dicts."""
    if isinstance(value, np.ndarray):
        return _owned_copy(value.tolist())
    if isinstance(value, np.generic):
        return _owned_copy(value.item())
    if isinstance(value, Mapping):
        return {str(key): _owned_copy(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_owned_copy(item) for item in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise ValueError(f"value of type {type(value).__name__} is not JSON data")


def _as_float_list(values: object) -> list[float]:
    return [float(value) for value in np.asarray(values, dtype=np.float64).reshape(-1)]


def _optional_array_to_float_list(values: object) -> list[float] | None:
    return None if values is None else _as_float_list(values)


def _checked_stage(stage: object) -> constraint_table.Stage:
    if not isinstance(stage, str) or stage not in constraint_table.STAGE_ROWS:
        raise ValueError(f"stage must be 'stage2' or 'single_stage'; got {stage!r}")
    return "stage2" if stage == "stage2" else "single_stage"


def _reject_bool_elements(name: str, value: object) -> None:
    """Reject Python/NumPy booleans inside nested sequences or arrays before coercion."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must hold real numbers; got boolean element {value!r}")
    if isinstance(value, np.ndarray):
        if value.dtype == np.bool_:
            raise ValueError(f"{name} must hold real numbers; got bool array")
        if value.dtype == object:
            for item in value.flat:
                _reject_bool_elements(name, item)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _reject_bool_elements(name, item)


def _float_array(name: str, value: object, shape: tuple[int, ...]) -> np.ndarray:
    """``value`` as an owned float64 array of ``shape``; the dtype and ndim are
    checked before any element is read, so an empty bool array or mixed bool
    sequence is rejected."""
    _reject_bool_elements(name, value)
    raw = np.asarray(value)
    if raw.dtype.kind not in "fiu":
        raise ValueError(f"{name} must hold real numbers; got dtype {raw.dtype}")
    if raw.shape != shape:
        raise ValueError(f"{name} must have shape {shape}; got {raw.shape}")
    return np.array(raw, dtype=np.float64)


def require_positive_alm_threshold(name: str, value: object) -> float:
    """``value`` as a float, finite and in [1e-12, 1e6]; else ``ValueError`` naming ``name``."""
    value_f = _finite_alm_value(name, value)
    if not _POSITIVE_MIN <= value_f <= _POSITIVE_MAX:
        raise ValueError(f"{name} must lie in [1e-12, 1e6]; got {value!r}")
    return value_f


def upper_bound_residual(m: float, b: float) -> float:
    """Return the nonnegative upper-bound exceedance ``max(m - b, 0.0)``."""
    return float(max(float(m) - float(b), 0.0))


def zero_gradient_like(x: object) -> np.ndarray:
    """Return a float64 zero array with the same shape as ``x``."""
    return np.zeros_like(np.asarray(x, dtype=np.float64))


# --- Controls and CLI ----------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class AlmControls:
    """Validated stage-scoped ALM solver controls parsed from CLI flags."""
    max_outer_iterations: int
    penalty_init: float
    penalty_scale: float
    penalty_max: float
    penalty_sufficient_decrease_tau: float
    feasibility_tol: float
    stationarity_tol: float
    trust_radius_init: float
    trust_radius_min: float
    trust_radius_shrink: float
    trust_radius_grow: float
    max_inner_attempts: int
    max_subproblem_continuations: int
    smoothing: Mapping[str, float]  # "distance", "curvature", and Stage 2 "self_distance"
    inner_chunk_maxiter: int
    dual_update_every_round: bool
    fresh_rejection_reference: bool
    max_step_displacement_mm: float
    max_step_displacement_mm_cap: float
    maxiter: int
    maxcor: int
    ftol: float
    gtol: float


@dataclasses.dataclass(frozen=True)
class _Flag:
    flag: str
    field: str  # AlmControls field; "smoothing" for a width
    kind: str  # the valid range, see _checked_flag_value
    stage2: int | float | bool | None  # None: not a Stage 2 flag
    single_stage: int | float | bool | None  # None: not a single-stage flag


_FLAGS: Final[tuple[_Flag, ...]] = (
    _Flag("--maxcor", "maxcor", "maxcor", DEFAULT_LBFGSB_MAXCOR, DEFAULT_LBFGSB_MAXCOR),
    _Flag("--ftol", "ftol", "positive", 1e-15, 1e-15),
    _Flag("--gtol", "gtol", "positive", 1e-15, 1e-15),
    _Flag("--alm-max-outer-iters", "max_outer_iterations", "int_positive", 10, 10),
    _Flag("--alm-penalty-init", "penalty_init", "positive", 0.1, 1.0),
    _Flag("--alm-penalty-scale", "penalty_scale", "above_one", 2.0, 10.0),
    _Flag("--alm-penalty-max", "penalty_max", "penalty_max", 1e8, 1e8),
    _Flag(
        "--alm-penalty-sufficient-decrease-tau",
        "penalty_sufficient_decrease_tau",
        "open_unit",
        None,
        0.5,
    ),
    _Flag("--alm-feas-tol", "feasibility_tol", "positive", 1e-6, 1e-6),
    _Flag("--alm-stationarity-tol", "stationarity_tol", "positive", 1e-6, 1e-6),
    _Flag("--alm-trust-radius-init", "trust_radius_init", "nonnegative", 0.05, 0.05),
    _Flag("--alm-trust-radius-min", "trust_radius_min", "positive", 1e-4, 1e-4),
    _Flag("--alm-trust-radius-shrink", "trust_radius_shrink", "open_unit", 0.5, 0.5),
    _Flag("--alm-trust-radius-grow", "trust_radius_grow", "above_one", 1.5, 1.5),
    _Flag("--alm-max-inner-attempts", "max_inner_attempts", "int_positive", 4, 4),
    _Flag(
        "--alm-max-subproblem-continuations",
        "max_subproblem_continuations",
        "int_nonnegative",
        20,
        20,
    ),
    _Flag("--alm-distance-smoothing", "smoothing", "width", 0.005, 0.005),
    _Flag("--alm-curvature-smoothing", "smoothing", "width", 0.25, 0.05),
    _Flag("--alm-self-distance-smoothing", "smoothing", "width", 0.00025, None),
    _Flag("--alm-inner-chunk-maxiter", "inner_chunk_maxiter", "int_nonnegative", None, 0),
    _Flag("--alm-dual-update-every-round", "dual_update_every_round", "switch", None, False),
    _Flag("--alm-fresh-rejection-reference", "fresh_rejection_reference", "switch", None, False),
    _Flag("--alm-max-step-displacement-mm", "max_step_displacement_mm", "nonnegative", None, 1.0),
    _Flag("--alm-max-step-displacement-mm-cap", "max_step_displacement_mm_cap", "step_cap", None, 4.0),
)
# Controls a stage does not expose as flags: Stage 2 runs neither chunked inner
# solves nor the geometric trust box, and keeps simsopt-alm's ALGENCAN tau.
_FIXED_CONTROLS: Final[Mapping[str, Mapping[str, int | float | bool]]] = types.MappingProxyType(
    {
        "stage2": types.MappingProxyType(
            {
                "penalty_sufficient_decrease_tau": (
                    ALMSettings().penalty_sufficient_decrease_tau
                    if _ALM_CORE_AVAILABLE
                    else 0.5
                ),
                "inner_chunk_maxiter": 0,
                "dual_update_every_round": False,
                "fresh_rejection_reference": False,
                "max_step_displacement_mm": 0.0,
                "max_step_displacement_mm_cap": 0.0,
            }
        ),
        "single_stage": types.MappingProxyType({}),
    }
)


def _stage_default(flag: _Flag, stage: constraint_table.Stage) -> int | float | bool | None:
    return flag.stage2 if stage == "stage2" else flag.single_stage


def _dest(flag: str) -> str:
    return flag.removeprefix("--").replace("-", "_")


def _smoothing_key(flag: str) -> str:
    return flag.removeprefix("--alm-").removesuffix("-smoothing").replace("-", "_")


def add_alm_arguments(parser: argparse.ArgumentParser, *, stage: constraint_table.Stage) -> None:
    """Register the ALM solver CLI flags applicable to ``stage`` on ``parser``."""
    stage = _checked_stage(stage)
    for flag in _FLAGS:
        default = _stage_default(flag, stage)
        if default is None:
            continue
        if flag.kind == "switch":
            parser.add_argument(flag.flag, action="store_true", default=default)
        else:
            value_type = int if isinstance(default, int) else float
            parser.add_argument(flag.flag, type=value_type, default=default)


def _checked_flag_value(
    flag: str, kind: str, value: object, controls: Mapping[str, object]
) -> int | float | bool:
    """``value`` checked against the range ``kind`` names; ``ValueError`` names ``flag``."""
    if kind == "switch":
        if type(value) is not bool:
            raise ValueError(f"{flag} must be a bool; got {value!r}")
        return value
    if kind in ("maxcor", "int_positive", "int_nonnegative"):
        value_i = _finite_alm_integer(flag, value)
        low, high = {"maxcor": (1, 1000), "int_positive": (1, None), "int_nonnegative": (0, None)}[kind]
        if value_i < low or (high is not None and value_i > high):
            raise ValueError(f"{flag} must be an int in [{low}, {high or 'inf'}]; got {value!r}")
        return value_i
    if kind == "width":
        return require_positive_alm_threshold(flag, value)
    value_f = _finite_alm_value(flag, value)
    lower = {
        "penalty_max": controls.get("penalty_init"),
        "step_cap": controls.get("max_step_displacement_mm"),
    }.get(kind)
    out_of_range = {
        "nonnegative": value_f < 0.0,
        "positive": value_f <= 0.0,
        "above_one": value_f <= 1.0,
        "open_unit": not 0.0 < value_f < 1.0,
        "penalty_max": lower is not None and value_f < float(lower),
        "step_cap": lower is not None and value_f < float(lower),
    }[kind]
    if out_of_range:
        raise ValueError(f"{flag} is out of range ({kind}); got {value!r}")
    return value_f


def _validated_controls(values: Mapping[str, object], stage: constraint_table.Stage) -> AlmControls:
    """Every control checked in flag order; a breach names its flag."""
    checked: dict[str, object] = {}
    widths: dict[str, float] = {}
    smoothing = values.get("smoothing")
    if not isinstance(smoothing, Mapping):
        raise ValueError(f"smoothing must be a mapping; got {smoothing!r}")
    expected_widths = {
        _smoothing_key(flag.flag)
        for flag in _FLAGS
        if flag.field == "smoothing" and _stage_default(flag, stage) is not None
    }
    if set(smoothing) != expected_widths:
        raise ValueError(f"smoothing keys must be {sorted(expected_widths)}; got {sorted(smoothing)}")
    for flag in _FLAGS:
        if flag.field == "smoothing":
            key = _smoothing_key(flag.flag)
            if key in expected_widths:
                widths[key] = require_positive_alm_threshold(flag.flag, smoothing[key])
            continue
        checked[flag.field] = _checked_flag_value(flag.flag, flag.kind, values.get(flag.field), checked)
    maxiter = _finite_alm_integer("--maxiter", values.get("maxiter"))
    if maxiter < 1:
        raise ValueError(f"--maxiter must be an int >= 1; got {maxiter!r}")
    return AlmControls(**checked, smoothing=types.MappingProxyType(widths), maxiter=maxiter)


def alm_controls_from_args(args: argparse.Namespace, *, stage: constraint_table.Stage) -> AlmControls:
    """Validate and construct :class:`AlmControls` from parsed CLI arguments for ``stage``."""
    stage = _checked_stage(stage)
    values: dict[str, object] = dict(_FIXED_CONTROLS[stage])
    widths: dict[str, object] = {}
    for flag in _FLAGS:
        if _stage_default(flag, stage) is None:
            continue
        if not hasattr(args, _dest(flag.flag)):
            raise ValueError(f"{flag.flag} is missing from the parsed arguments")
        value = getattr(args, _dest(flag.flag))
        if flag.field == "smoothing":
            widths[_smoothing_key(flag.flag)] = value
        else:
            values[flag.field] = value
    values["smoothing"] = widths
    values["maxiter"] = getattr(args, "maxiter", None)
    return _validated_controls(values, stage)


def _controls_values(controls: AlmControls) -> dict[str, object]:
    return {field.name: getattr(controls, field.name) for field in dataclasses.fields(controls)}


def _alm_settings(controls: AlmControls, stage: constraint_table.Stage, geometric_box: bool) -> ALMSettings:
    """``ALMSettings`` for ``controls``. With the geometric box the radius is in
    millimetres of coil displacement (``dof_scale`` maps one unit to 1 mm)."""
    damped = stage == "single_stage" and controls.dual_update_every_round and controls.inner_chunk_maxiter > 0
    if geometric_box:
        trust_radius_init: float | None = controls.max_step_displacement_mm
        trust_radius_max: float | None = controls.max_step_displacement_mm_cap
    else:
        trust_radius_init = controls.trust_radius_init if controls.trust_radius_init > 0.0 else None
        trust_radius_max = None
    return ALMSettings(
        max_outer_iterations=controls.max_outer_iterations,
        max_subproblem_continuations=controls.max_subproblem_continuations,
        penalty_init=controls.penalty_init,
        penalty_scale=controls.penalty_scale,
        penalty_max=controls.penalty_max,
        feasibility_tol=controls.feasibility_tol,
        stationarity_tol=controls.stationarity_tol,
        trust_radius_init=trust_radius_init,
        trust_radius_min=controls.trust_radius_min,
        trust_radius_shrink=controls.trust_radius_shrink,
        trust_radius_grow=controls.trust_radius_grow,
        max_inner_attempts=controls.max_inner_attempts,
        penalty_sufficient_decrease_tau=controls.penalty_sufficient_decrease_tau,
        trust_radius_max=trust_radius_max,
        multiplier_decay_damping=0.5 if damped else None,
    )


def _inner_options(controls: AlmControls) -> dict[str, int | float]:
    # Each L-BFGS-B tolerance is passed by name; no top-level ``tol``.
    return {
        "maxiter": controls.maxiter,
        "maxcor": controls.maxcor,
        "ftol": controls.ftol,
        "gtol": controls.gtol,
    }


# --- Campaign continuation policy ----------------------------------------------


@dataclasses.dataclass(frozen=True)
class _InnerProfile:
    name: str
    maxiter_cap: int | None
    maxls_cap: int | None
    ftol_floor: float | None
    default_maxls: int = 20


_UNBOUNDED_PROFILE: Final = _InnerProfile("unbounded", None, None, None)
# Boxed inner solves get capped work: an infeasible start may use more
# iterations and line-search steps than a feasible one, a continuation fewer
# than a first solve.
_BOXED_PROFILES: Final[Mapping[tuple[bool, bool], _InnerProfile]] = types.MappingProxyType(
    {
        (False, False): _InnerProfile("boxed_infeasible_initial", 150, 50, 1e-13, 50),
        (False, True): _InnerProfile("boxed_infeasible_continuation", 100, 50, 1e-13, 50),
        (True, False): _InnerProfile("boxed_feasible_initial", 100, 40, 1e-11, 40),
        (True, True): _InnerProfile("boxed_feasible_continuation", 80, 40, 1e-11, 40),
    }
)


def _select_inner_profile(view: ALMInnerPlanView) -> _InnerProfile:
    if view.attempt_radius is None:
        return _UNBOUNDED_PROFILE
    return _BOXED_PROFILES[(bool(view.start_feasible), view.continuation_iteration > 0)]


def _staged_inner_options(view: ALMInnerPlanView, profile: _InnerProfile) -> dict[str, object]:
    """simsopt-alm's staged options (validated, ``gtol`` staged to the outer
    stationarity target) with the profile's ``maxls`` as the default."""
    opts = dict(view.inner_options)
    opts.setdefault("maxls", profile.default_maxls)
    return dict(
        DefaultContinuationPolicy()
        .inner_plan(dataclasses.replace(view, inner_options=types.MappingProxyType(opts)))
        .options
    )


def _build_inner_options(view: ALMInnerPlanView, profile: _InnerProfile) -> dict[str, object]:
    options = _staged_inner_options(view, profile)
    if profile.maxiter_cap is None or profile.maxls_cap is None or profile.ftol_floor is None:
        return options
    options["maxiter"] = min(int(options.get("maxiter", profile.maxiter_cap)), profile.maxiter_cap)
    options["maxls"] = min(int(options["maxls"]), profile.maxls_cap)
    options["ftol"] = max(float(options.get("ftol", 1e-15)), profile.ftol_floor)
    # Function evaluations: two per line-search step, at least 20.
    maxfun_cap = max(20, 2 * int(options["maxiter"]) * max(2, int(options["maxls"])))
    requested_maxfun = options.get("maxfun")
    options["maxfun"] = (
        maxfun_cap if requested_maxfun is None else min(max(1, int(requested_maxfun)), maxfun_cap)
    )
    return options


def _every_round_dual_update(view: ALMPostInnerView, decision: ALMStepDecision) -> ALMStepDecision:
    """End each round with the PHR multiplier update ``max(0, lambda + rho g)``
    (ALGENCAN), where the default would hold, raise the penalty alone, or
    re-solve a hard-feasible round with unchanged multipliers."""
    measured = view.inner.measured
    if isinstance(decision, ALMHold):
        return ALMDualUpdateStep(penalty_reason=None, feasible_stall_count=decision.feasible_stall_count)
    if (
        isinstance(decision, ALMRaisePenalty)
        and decision.action == "penalty_increase"
        and not decision.signal_mismatch_repair
    ):
        return ALMDualUpdateStep(
            penalty_reason="penalty_increase", feasible_stall_count=decision.feasible_stall_count
        )
    if (
        isinstance(decision, ALMContinue)
        and not decision.signal_mismatch_repair
        and not measured.signal_mismatch_active
        and measured.routing_state.hard_max_violation <= measured.effective_feasibility_tol
    ):
        return ALMDualUpdateStep(penalty_reason=None, feasible_stall_count=decision.feasible_stall_count)
    return decision


@dataclasses.dataclass(frozen=True)
class _CampaignContinuationPolicy:
    """The default decisions plus capped boxed inner work, a grown radius on a
    falsely successful stalled trial and on every subproblem continuation,
    optional inner chunks and the optional every-round dual update."""

    inner_chunk_maxiter: int | None = None
    dual_update_every_round: bool = False
    default: object = dataclasses.field(default_factory=lambda: DefaultContinuationPolicy())

    def inner_plan(self, view: ALMInnerPlanView) -> ALMInnerPlan:
        if self.inner_chunk_maxiter is not None:
            options = dict(view.inner_options)
            options["maxiter"] = min(
                int(options.get("maxiter", self.inner_chunk_maxiter)), self.inner_chunk_maxiter
            )
            view = dataclasses.replace(view, inner_options=types.MappingProxyType(options))
        if view.attempt_radius is None:
            return self.default.inner_plan(view)
        profile = _select_inner_profile(view)
        return ALMInnerPlan(
            profile=profile.name, options=types.MappingProxyType(_build_inner_options(view, profile))
        )

    def retry_stalled_trial(self, view: ALMStalledTrialView) -> float | None:
        if (
            view.inner_false_success
            and view.attempt_radius is not None
            and view.attempt_index < view.settings.max_inner_attempts
        ):
            return view.settings.grown_trust_radius(view.attempt_radius)
        return self.default.retry_stalled_trial(view)

    def before_inner(self, view: ALMPreInnerView) -> ALMConverge | None:
        return self.default.before_inner(view)

    def after_inner(self, view: ALMPostInnerView) -> ALMStepDecision:
        decision = self.default.after_inner(view)
        if self.dual_update_every_round:
            decision = _every_round_dual_update(view, decision)
        if not isinstance(decision, ALMContinue) or decision.trust_radius is None:
            return decision
        # Growth never passes trust_radius_max; the floor covers a radius
        # still below trust_radius_min after growing.
        return dataclasses.replace(
            decision,
            trust_radius=max(
                view.settings.trust_radius_min, view.settings.grown_trust_radius(decision.trust_radius)
            ),
        )


# --- One evaluation's ALM algebra ----------------------------------------------


@dataclasses.dataclass(frozen=True)
class RawEvaluation:
    """Driver-supplied objective and signed constraint evaluation in physical units at one DOF vector."""

    base_value: float
    base_grad: np.ndarray  # (n,)
    row_names: tuple[str, ...]
    values: np.ndarray  # (m,) raw signed, physical units, <= 0 feasible
    grads: np.ndarray  # (m, n)
    hard_values: np.ndarray  # (m,) raw value that certifies feasibility
    dual_update_values: np.ndarray  # (m,) raw value used for the multiplier update
    thresholds: Mapping[str, float]  # thresholds in force at x (live rows included)
    rejected: bool
    diagnostics: Mapping[str, JSON]
    activity_tolerances: Mapping[str, float] | None = None  # replaces AlmProblem's when not None
    rejection_barrier_factor: float | None = None  # optional >= 1.0 multiplier for rejected inner trials
    threshold_grads: Mapping[str, np.ndarray] | None = None  # optional d(scale)/dx for live-threshold rows

    def __post_init__(self) -> None:
        # A non-mapping value stays as given; resolve_rows rejects it.
        if isinstance(self.activity_tolerances, Mapping):
            object.__setattr__(
                self, "activity_tolerances", types.MappingProxyType(dict(self.activity_tolerances))
            )
        if isinstance(self.threshold_grads, Mapping):
            object.__setattr__(
                self,
                "threshold_grads",
                types.MappingProxyType(dict(self.threshold_grads)),
            )


@dataclasses.dataclass(frozen=True)
class AugmentedTerms:
    """Normalized PHR augmented-Lagrangian objective, gradient, scales, and per-row terms."""

    total: float
    grad: np.ndarray
    scales: np.ndarray
    scale_sources: tuple[str, ...]
    normalized_values: np.ndarray
    normalized_grads: np.ndarray
    positive_shift: np.ndarray
    term_by_row: np.ndarray
    dual_update: np.ndarray


@dataclasses.dataclass(frozen=True)
class _CheckedRaw:
    base_value: float
    base_grad: np.ndarray
    values: np.ndarray
    grads: np.ndarray
    hard_values: np.ndarray
    dual_update_values: np.ndarray
    threshold_grads: Mapping[str, np.ndarray] = dataclasses.field(
        default_factory=lambda: types.MappingProxyType({})
    )


def _checked_raw(
    raw: object, row_names: tuple[str, ...] | None, n: int | None
) -> tuple[RawEvaluation, _CheckedRaw]:
    """Shapes, dtypes and row names of ``raw``; a breach is a ``ValueError``."""
    if not isinstance(raw, RawEvaluation):
        raise ValueError(f"evaluate must return a RawEvaluation; got {type(raw).__name__}")
    if row_names is not None and tuple(raw.row_names) != row_names:
        raise ValueError(f"raw.row_names {tuple(raw.row_names)!r} differ from the problem rows {row_names!r}")
    m = len(raw.row_names)
    if isinstance(raw.base_value, (bool, np.bool_)) or not isinstance(
        raw.base_value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"raw.base_value must be a real number; got {raw.base_value!r}")
    if n is None:
        n = int(np.shape(raw.base_grad)[0]) if np.ndim(raw.base_grad) == 1 else -1
    if type(raw.rejected) is not bool:
        raise ValueError(f"raw.rejected must be a bool; got {raw.rejected!r}")
    if raw.rejection_barrier_factor is not None:
        if not raw.rejected:
            raise ValueError("raw.rejection_barrier_factor requires raw.rejected=True")
        barrier_factor = _finite_alm_value(
            "raw.rejection_barrier_factor", raw.rejection_barrier_factor
        )
        if barrier_factor < 1.0:
            raise ValueError(
                f"raw.rejection_barrier_factor must be >= 1.0; got {raw.rejection_barrier_factor!r}"
            )
    if not isinstance(raw.diagnostics, Mapping) or not isinstance(raw.thresholds, Mapping):
        raise ValueError("raw.diagnostics and raw.thresholds must be mappings")
    checked_threshold_grads: dict[str, np.ndarray] = {}
    if raw.threshold_grads is not None:
        if not isinstance(raw.threshold_grads, Mapping):
            raise ValueError(
                f"raw.threshold_grads must be a mapping or None; got {type(raw.threshold_grads).__name__}"
            )
        allowed_rows = set(raw.row_names)
        for key, grad_val in raw.threshold_grads.items():
            if key not in allowed_rows:
                raise ValueError(
                    f"raw.threshold_grads key {key!r} is not in raw.row_names {tuple(raw.row_names)!r}"
                )
            checked_threshold_grads[key] = _float_array(
                f"raw.threshold_grads[{key!r}]", grad_val, (n,)
            )
    return raw, _CheckedRaw(
        base_value=float(raw.base_value),
        base_grad=_float_array("raw.base_grad", raw.base_grad, (n,)),
        values=_float_array("raw.values", raw.values, (m,)),
        grads=_float_array("raw.grads", raw.grads, (m, n)),
        hard_values=_float_array("raw.hard_values", raw.hard_values, (m,)),
        dual_update_values=_float_array("raw.dual_update_values", raw.dual_update_values, (m,)),
        threshold_grads=types.MappingProxyType(checked_threshold_grads),
    )


def _checked_multipliers_penalty(
    multipliers: object, penalty: object, m: int
) -> tuple[np.ndarray, float | np.ndarray]:
    multiplier_array = _float_array("multipliers", multipliers, (m,))
    if not np.all(np.isfinite(multiplier_array)) or np.any(multiplier_array < 0.0):
        raise ValueError(f"multipliers must be finite and >= 0; got {multiplier_array!r}")
    penalty_raw = np.asarray(penalty)
    if penalty_raw.shape == ():
        penalty_value: float | np.ndarray = _finite_alm_value("penalty", penalty_raw.item())
        if penalty_value <= 0.0:
            raise ValueError(f"penalty must be > 0; got {penalty!r}")
        return multiplier_array, penalty_value
    penalty_array = _float_array("penalty", penalty, (m,))
    if not np.all(np.isfinite(penalty_array)) or np.any(penalty_array <= 0.0):
        raise ValueError(f"penalty must be finite and > 0; got {penalty_array!r}")
    return multiplier_array, penalty_array


def _augmented(
    raw: RawEvaluation,
    stage: constraint_table.Stage,
    multipliers: object,
    penalty: object,
    activity_tolerances: Mapping[str, float] | None,
    *,
    checked: _CheckedRaw | None = None,
) -> tuple[AugmentedTerms, dict[str, object]]:
    """The terms and the simsopt-alm evaluation dict of ``raw``."""
    if checked is None:
        raw, checked = _checked_raw(raw, None, None)
    for name, array in (
        ("raw.base_grad", checked.base_grad),
        ("raw.values", checked.values),
        ("raw.grads", checked.grads),
        ("raw.hard_values", checked.hard_values),
        ("raw.dual_update_values", checked.dual_update_values),
    ):
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} must be finite")
    for key, t_grad in checked.threshold_grads.items():
        if not np.all(np.isfinite(t_grad)):
            raise ValueError(f"raw.threshold_grads[{key!r}] must be finite")
    if not math.isfinite(checked.base_value):
        raise ValueError(f"raw.base_value must be finite; got {checked.base_value!r}")
    resolved = constraint_table.resolve_rows(
        stage, raw.row_names, raw.thresholds, activity_tolerances=activity_tolerances
    )
    m = len(resolved.names)
    multiplier_array, penalty_value = _checked_multipliers_penalty(multipliers, penalty, m)
    grads = list(checked.grads)
    surrogate = normalize_alm_constraints(
        checked.values,
        grads,
        np.maximum(checked.hard_values, 0.0),
        resolved.activity_tolerances,
        resolved.scales,
    )
    hard = normalize_alm_constraints(
        checked.hard_values, grads, checked.dual_update_values, resolved.activity_tolerances, resolved.scales
    )
    normalized_values = surrogate["normalized_signed_values"]
    normalized_grads = [np.array(grad, dtype=np.float64, copy=True) for grad in surrogate["normalized_constraint_grads"]]
    if checked.threshold_grads:
        for index, name in enumerate(resolved.names):
            d_scale = checked.threshold_grads.get(name)
            if d_scale is None:
                continue
            row_spec = constraint_table.CONSTRAINT_ROWS[name]
            if row_spec.rule is constraint_table.ScaleRule.THRESHOLD:
                scale = float(resolved.scales[index])
                normalized_grads[index] = (
                    normalized_grads[index] - (float(checked.values[index]) / (scale * scale)) * d_scale
                )
    evaluation = augmented_inequality_objective(
        checked.base_value,
        checked.base_grad,
        normalized_values,
        normalized_grads,
        multiplier_array,
        penalty_value,
    )
    normalized_hard_violation = surrogate["normalized_feasibility_values"]
    normalized_dual = hard["normalized_feasibility_values"]
    # The PHR first-order multiplier update on the dual-update channel.
    dual_update = np.maximum(
        0.0, multiplier_array + np.asarray(penalty_value, dtype=np.float64) * normalized_dual
    )
    max_violation = float(np.max(normalized_hard_violation, initial=0.0))
    evaluation.update(
        {
            "feasibility_values": normalized_hard_violation,
            "dual_update_values": normalized_dual,
            "hard_signed_constraint_values": hard["normalized_signed_values"],
            "hard_violation_values": normalized_hard_violation,
            "surrogate_signed_constraint_values": normalized_values,
            "hard_dual_update_values": normalized_dual,
            "max_violation": max_violation,
            "max_feasibility_violation": max_violation,
            "constraint_scales": np.array(resolved.scales),
            "constraint_activity_tolerances": surrogate["normalized_activity_tolerances"],
            "raw_constraint_values": checked.values.copy(),
            "raw_hard_violation_values": np.maximum(checked.hard_values, 0.0),
            "coil_clearance_diagnostics": _owned_copy(raw.diagnostics),
        }
    )
    terms = AugmentedTerms(
        total=float(evaluation["total"]),
        grad=_read_only(evaluation["grad"]),
        scales=resolved.scales,
        scale_sources=resolved.sources,
        normalized_values=_read_only(normalized_values),
        normalized_grads=_read_only(np.reshape(normalized_grads, checked.grads.shape)),
        positive_shift=_read_only(evaluation["positive_shift_values"]),
        term_by_row=_read_only(evaluation["augmented_term_by_constraint"]),
        dual_update=_read_only(dual_update),
    )
    return terms, evaluation


def augmented_terms(
    raw: RawEvaluation,
    stage: constraint_table.Stage,
    multipliers: np.ndarray,
    penalty: float | np.ndarray,
    *,
    activity_tolerances: Mapping[str, float] | None = None,
) -> AugmentedTerms:
    """PHR augmented-Lagrangian terms of one raw evaluation, its rows scaled by
    ``constraint_table.resolve_rows``. An explicit ``activity_tolerances``
    (physical units) replaces ``raw.activity_tolerances``; otherwise the raw
    evaluation's own mapping is used under the rule :class:`AlmProblem` states."""
    _require_alm_dependency(require_measurement=False)
    effective_tolerances = activity_tolerances if activity_tolerances is not None else raw.activity_tolerances
    return _augmented(raw, _checked_stage(stage), multipliers, penalty, effective_tolerances)[0]


# --- The run -------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class AlmProblem:
    """One ALM problem in raw physical units.

    ``activity_tolerances`` maps rows of ``row_names`` to finite positive
    tolerances in physical units; the problem keeps a read-only copy. None
    gives every row ``constraint_table.ACTIVITY_TOLERANCE_FRACTION * scale``.
    A Stage 2 mapping needs a key for every row; in a single-stage mapping a
    row without a key gets that fraction of its scale. A RawEvaluation whose
    own ``activity_tolerances`` is not None replaces this mapping for that
    evaluation. ``constraint_table.resolve_rows`` owns this rule, and
    ``run_alm`` applies it before any DOF moves.
    """

    stage: constraint_table.Stage
    x0: np.ndarray
    dof_names: tuple[str, ...]
    row_names: tuple[str, ...]
    evaluate: Callable[[np.ndarray], RawEvaluation]
    snapshot_state: Callable[[], object]
    restore_state: Callable[[object], None]
    base_bounds: tuple[tuple[float | None, float | None], ...] | None = None
    dof_scale: np.ndarray | None = None
    activity_tolerances: Mapping[str, float] | None = None

    def __post_init__(self) -> None:
        # A non-mapping value stays as given; run_alm rejects it.
        if isinstance(self.activity_tolerances, Mapping):
            object.__setattr__(
                self, "activity_tolerances", types.MappingProxyType(dict(self.activity_tolerances))
            )


@dataclasses.dataclass(frozen=True)
class AlmCheckpoint:
    """Serialized ALM outer-boundary checkpoint payload ready for atomic persistence."""

    payload: Mapping[str, JSON]  # the alm_state.partial.json content


@dataclasses.dataclass(frozen=True)
class AlmCallbacks:
    """Optional run callbacks.

    Only ``on_accepted`` may raise :data:`ProcessBudgetExhausted`: the library
    calls it once per outer iteration, after the outer iteration's inner
    solve, and catches that exception to end the run without another accepted
    iteration. ``run_alm`` then returns an :class:`AlmOutcome` whose
    ``termination_reason`` and ``solver_termination_reason`` are
    ``"process_budget_exhausted"``, except that ``termination_reason`` is
    ``"every_trial_rejected"`` when the every-trial-rejected rule applies
    (``solver_termination_reason`` keeps the library's reason). Raising it
    from ``on_outer_boundary`` or ``on_inner_iterate`` is not caught by the
    library; it propagates out of ``run_alm`` after restoring the entry state.
    """

    on_accepted: Callable[[np.ndarray, AugmentedTerms], None] | None = None
    on_outer_boundary: Callable[[AlmCheckpoint], None] | None = None
    on_inner_iterate: Callable[[np.ndarray], None] | None = None


@dataclasses.dataclass(frozen=True)
class AlmOutcome:
    """The result of one ``run_alm`` call.

    A run with at least one unusable evaluation (rejected or non-finite), no
    usable evaluation away from the run's start (its initial ``problem.x0`` or
    the bound-projected x0 the library starts from, compared bit for bit), and
    no convergence to tolerances ends with ``success=False`` and
    ``termination_reason="every_trial_rejected"``; ``solver_termination_reason``
    keeps the library's own reason. A rejected or non-finite evaluation at the
    run's start keeps its existing behavior: ``run_alm`` restores the entry
    state and re-raises ``UnusableEvaluation``. The two counts cover the whole
    run, including iterations before a resumed checkpoint.
    """

    stage: constraint_table.Stage
    x: np.ndarray
    success: bool
    converged_to_tolerances: bool
    termination_reason: str
    solver_termination_reason: str
    unusable_evaluations: int
    usable_evaluations_away_from_x0: int
    outer_iterations: int
    nit: int
    row_names: tuple[str, ...]
    raw_values: np.ndarray
    normalized_values: np.ndarray
    scales: np.ndarray
    scale_sources: tuple[str, ...]
    multipliers: np.ndarray
    penalty: float | np.ndarray
    restored_best_feasible: bool
    best_feasible_x: np.ndarray | None
    history: tuple[Mapping[str, JSON], ...]

    def results_fields(self) -> dict[str, JSON]:
        """Return the JSON-serializable ``ALM_*`` summary fields for driver ``results.json`` output."""
        return {
            "ALM_SCHEMA_VERSION": ALM_SCHEMA_VERSION,
            "ALM_SCALE_RULES_DIGEST": constraint_table.scale_rules_digest(self.stage),
            "ALM_SUCCESS": bool(self.success),
            "ALM_CONVERGED_TO_TOLERANCES": bool(self.converged_to_tolerances),
            "ALM_TERMINATION_REASON": self.termination_reason,
            "ALM_SOLVER_TERMINATION_REASON": self.solver_termination_reason,
            "ALM_UNUSABLE_EVALUATIONS": int(self.unusable_evaluations),
            "ALM_USABLE_EVALUATIONS_AWAY_FROM_X0": int(self.usable_evaluations_away_from_x0),
            "ALM_OUTER_ITERATIONS": int(self.outer_iterations),
            "ALM_NIT": int(self.nit),
            "ALM_CONSTRAINT_NAMES": list(self.row_names),
            "ALM_RAW_CONSTRAINT_VALUES": _as_float_list(self.raw_values),
            "ALM_NORMALIZED_CONSTRAINT_VALUES": _as_float_list(self.normalized_values),
            "ALM_CONSTRAINT_SCALES": _as_float_list(self.scales),
            "ALM_CONSTRAINT_SCALE_SOURCES": list(self.scale_sources),
            "ALM_MULTIPLIERS": _as_float_list(self.multipliers),
            "ALM_PENALTY": _owned_copy(self.penalty),
            "ALM_RESTORED_BEST_FEASIBLE": bool(self.restored_best_feasible),
            "ALM_BEST_FEASIBLE_X": _optional_array_to_float_list(self.best_feasible_x),
            "ALM_HISTORY_LENGTH": len(self.history),
        }


_HISTORY_FIELDS: Final[tuple[str, ...]] = (
    "outer_iteration",
    "inner_success",
    "signal_mismatch_active",
    "multiplier_cap_binding",
    "hard_positive_shift_zero",
    "meaningful_progress",
    "infeasible_stall",
    "inner_iterations",
    "inner_attempts",
    "active_violation_index",
    "action",
    "penalty",
    "constraint_scales",
    "trust_radius",
    "constraint_names",
    "surrogate_minus_hard_normalized_gap",
    "surrogate_hard_sign_mismatch_by_constraint",
    "effective_feasibility_tolerance",
)


def _history_entries(recorder: ALMHistoryRecorder) -> tuple[Mapping[str, JSON], ...]:
    # Every materialized library history entry carries all four gap fields:
    # constraint_names and effective_feasibility_tolerance on every measured
    # entry, and the two surrogate gaps in the materialized per-constraint
    # diagnostics. Direct indexing invents no default.
    return tuple(
        types.MappingProxyType({key: _owned_copy(entry[key]) for key in _HISTORY_FIELDS})
        for entry in recorder.history()
    )


@dataclasses.dataclass(frozen=True)
class _CheckedProblem:
    stage: constraint_table.Stage
    x0: np.ndarray
    rows: tuple[str, ...]
    blocks: tuple[str, ...]
    sources: tuple[str, ...]
    dof_scale: np.ndarray | None
    base_bounds: tuple[tuple[float | None, float | None], ...] | None

    @property
    def checkpoint_version(self) -> str:
        """Keep multipliers and saved evaluations tied to the hardware row definition."""
        return ALM_TRANSITION_CHECKPOINT_SCHEMA_VERSION + constraint_table.checkpoint_row_revision(self.rows)


def _checked_problem(problem: AlmProblem) -> _CheckedProblem:
    """The checks of the valid-input contract, in order, before any DOF moves."""
    if not isinstance(problem, AlmProblem):
        raise ValueError(f"problem must be an AlmProblem; got {type(problem).__name__}")
    stage = _checked_stage(problem.stage)
    # 1. DOFs: dtype and ndim before any element is read (reject mixed bools too).
    _reject_bool_elements("x0", problem.x0)
    x_raw = np.asarray(problem.x0)
    if x_raw.dtype.kind not in "fiu" or x_raw.ndim != 1:
        raise ValueError(f"x0 must be a 1-D real array; got dtype {x_raw.dtype}, shape {x_raw.shape}")
    x0 = np.array(x_raw, dtype=np.float64)
    if x0.size == 0 or not np.all(np.isfinite(x0)):
        raise ValueError(f"x0 must be non-empty and finite; got {x0!r}")
    dof_names = problem.dof_names
    if not isinstance(dof_names, (tuple, list)) or len(dof_names) != x0.size:
        raise ValueError(f"dof_names must be a sequence of {x0.size} names; got {dof_names!r}")
    # 2. Rows: a materialized sequence, never a one-shot iterator.
    if not isinstance(problem.row_names, (tuple, list)):
        raise ValueError(f"row_names must be a tuple or list; got {type(problem.row_names).__name__}")
    rows = tuple(problem.row_names)
    if not rows:
        raise ValueError("row_names: the ALM route needs at least one row")
    for name, function in (
        ("evaluate", problem.evaluate),
        ("snapshot_state", problem.snapshot_state),
        ("restore_state", problem.restore_state),
    ):
        if not callable(function):
            raise ValueError(f"{name} must be callable; got {function!r}")
    # 3. Scales: one finite positive DOF scale per DOF, and the row table's
    # own checks of the rows and activity tolerances (unit thresholds).
    dof_scale = None
    if problem.dof_scale is not None:
        dof_scale = _float_array("dof_scale", problem.dof_scale, x0.shape)
        for index, value in enumerate(dof_scale):
            require_positive_alm_threshold(f"dof_scale[{index}]", value)
    resolved = constraint_table.resolve_rows(
        stage, rows, {name: 1.0 for name in rows}, activity_tolerances=problem.activity_tolerances
    )
    base_bounds = None
    if problem.base_bounds is not None:
        if not isinstance(problem.base_bounds, (tuple, list)) or len(problem.base_bounds) != x0.size:
            raise ValueError(
                f"base_bounds must hold {x0.size} (lower, upper) pairs; got {problem.base_bounds!r}"
            )
        pairs = []
        for index, pair in enumerate(problem.base_bounds):
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError(f"base_bounds[{index}] must be a (lower, upper) pair; got {pair!r}")
            lower = _finite_alm_value_or_none(f"base_bounds[{index}][0]", pair[0])
            upper = _finite_alm_value_or_none(f"base_bounds[{index}][1]", pair[1])
            if lower is not None and upper is not None and lower > upper:
                raise ValueError(f"base_bounds[{index}] has lower > upper; got {pair!r}")
            pairs.append((lower, upper))
        base_bounds = tuple(pairs)
    return _CheckedProblem(stage, x0, rows, resolved.blocks, resolved.sources, dof_scale, base_bounds)


@dataclasses.dataclass(frozen=True)
class _Point:
    raw: RawEvaluation
    terms: AugmentedTerms
    checked: _CheckedRaw


def _projected_x0(x0: np.ndarray, base_bounds: tuple[tuple[float | None, float | None], ...] | None) -> np.ndarray:
    """``x0`` projected onto ``base_bounds``, as the library starts the run."""
    projected = np.array(x0, dtype=np.float64)
    if base_bounds is not None:
        lower = np.array([-np.inf if lo is None else lo for lo, _ in base_bounds])
        upper = np.array([np.inf if hi is None else hi for _, hi in base_bounds])
        projected = np.clip(projected, lower, upper)
    return projected


class _Evaluator:
    """``minimize_alm``'s evaluator over ``problem.evaluate``. A trial whose
    raw evaluation is rejected or non-finite raises ``UnusableEvaluation`` (the
    solver rejects the trial; at an outer iterate it propagates); a malformed
    evaluation raises a plain ``ValueError``. Recent accepted candidates keep
    their evaluation for callbacks and checkpoints. Records the unusable
    evaluations and the usable ones away from the run's start (the initial
    ``problem.x0`` or its bound projection)."""

    def __init__(
        self,
        problem: AlmProblem,
        checked: _CheckedProblem,
        *,
        fresh_rejection_reference: bool = False,
    ) -> None:
        self._problem = problem
        self._checked = checked
        self._fresh_rejection_reference = bool(fresh_rejection_reference)
        self._recent: OrderedDict[bytes, _Point] = OrderedDict()
        self._live_key: bytes | None = None
        self._reference_seeded: bool = False
        self._reference_usable: tuple[RawEvaluation, _CheckedRaw] | None = None
        self._reference_cache_key: tuple[int, bytes, bytes] | None = None
        self._reference_cache_eval: dict[str, object] | None = None
        self.unusable_evaluations = 0
        self.usable_evaluations_away_from_x0 = 0
        self.initial_x0 = np.array(checked.x0, dtype=np.float64)
        self.projected_initial_x0 = _projected_x0(checked.x0, checked.base_bounds)
        self._start_keys = {self.initial_x0.tobytes(), self.projected_initial_x0.tobytes()}

    def restore_run_counts(
        self,
        initial_x0: np.ndarray,
        projected_initial_x0: np.ndarray,
        unusable_evaluations: int,
        usable_evaluations_away_from_x0: int,
    ) -> None:
        """Continue a checkpointed run: compare points with its starts and
        carry the evaluation counts already spent."""
        self.initial_x0 = np.array(initial_x0, dtype=np.float64)
        self.projected_initial_x0 = np.array(projected_initial_x0, dtype=np.float64)
        self._start_keys = {self.initial_x0.tobytes(), self.projected_initial_x0.tobytes()}
        self.unusable_evaluations = int(unusable_evaluations)
        self.usable_evaluations_away_from_x0 = int(usable_evaluations_away_from_x0)

    def set_reference(self, x: np.ndarray) -> None:
        """Anchor rejected-trial barriers on accepted ``x``; fail closed if evicted."""
        point = self.point(x)
        self._reference_seeded = True
        self._reference_usable = None if point is None else (point.raw, point.checked)
        self._reference_cache_key = None
        self._reference_cache_eval = None

    def _evaluate_raw(
        self,
        x: np.ndarray,
        *,
        record: bool = True,
        allow_barrier_rejection: bool = False,
    ) -> tuple[RawEvaluation, _CheckedRaw]:
        x_owned = np.array(x, dtype=np.float64)
        self._live_key = None
        raw = self._problem.evaluate(x_owned.copy())
        raw, checked = _checked_raw(raw, self._checked.rows, x_owned.size)
        if raw.rejected:
            if record:
                self.unusable_evaluations += 1
            if (
                allow_barrier_rejection
                and raw.rejection_barrier_factor is not None
                and self._reference_usable is not None
            ):
                return raw, checked
            raise UnusableEvaluation("the evaluation rejected this point")
        finite = math.isfinite(checked.base_value) and all(
            bool(np.all(np.isfinite(array)))
            for array in (
                checked.base_grad,
                checked.values,
                checked.grads,
                checked.hard_values,
                checked.dual_update_values,
            )
        )
        live_thresholds = [raw.thresholds.get(name) for name in self._checked.rows]
        if not finite or any(
            isinstance(value, float) and not math.isfinite(value) for value in live_thresholds
        ) or any(not np.all(np.isfinite(grad)) for grad in checked.threshold_grads.values()):
            if record:
                self.unusable_evaluations += 1
            raise UnusableEvaluation("the evaluation is not finite at this point")
        self._live_key = x_owned.tobytes()
        if record and x_owned.tobytes() not in self._start_keys:
            self.usable_evaluations_away_from_x0 += 1
        if (not self._reference_seeded and self._reference_usable is None) or self._fresh_rejection_reference:
            self._reference_seeded = True
            self._reference_usable = (raw, checked)
            self._reference_cache_key = None
            self._reference_cache_eval = None
        return raw, checked

    def raw(self, x: np.ndarray, *, record: bool = True) -> tuple[RawEvaluation, _CheckedRaw]:
        return self._evaluate_raw(x, record=record, allow_barrier_rejection=False)

    def _barrier_evaluation(
        self,
        raw: RawEvaluation,
        multipliers: object,
        penalty: object,
    ) -> dict[str, object]:
        """Build a finite rejected-trial dict anchored at the current accepted point."""
        if self._reference_usable is None or raw.rejection_barrier_factor is None:
            raise UnusableEvaluation("the evaluation rejected this point")
        ref_raw, ref_checked = self._reference_usable
        m_bytes = np.asarray(multipliers, dtype=np.float64).tobytes()
        p_bytes = np.asarray(penalty, dtype=np.float64).tobytes()
        cache_key = (id(ref_raw), m_bytes, p_bytes)
        if self._reference_cache_key == cache_key and self._reference_cache_eval is not None:
            ref_eval = self._reference_cache_eval
        else:
            ref_activity_tolerances = (
                ref_raw.activity_tolerances
                if ref_raw.activity_tolerances is not None
                else self._problem.activity_tolerances
            )
            _ref_terms, ref_eval = _augmented(
                ref_raw,
                self._checked.stage,
                multipliers,
                penalty,
                ref_activity_tolerances,
                checked=ref_checked,
            )
            self._reference_cache_key = cache_key
            self._reference_cache_eval = ref_eval
        ref_total = float(ref_eval["total"])
        barrier_total = float(
            ref_total + max(abs(ref_total), 1.0) * float(raw.rejection_barrier_factor)
        )
        if not math.isfinite(barrier_total):
            raise UnusableEvaluation("the rejection barrier overflowed")
        barrier = {
            key: (
                value.copy()
                if isinstance(value, np.ndarray)
                else [item.copy() if isinstance(item, np.ndarray) else item for item in value]
                if isinstance(value, list)
                else value
            )
            for key, value in ref_eval.items()
        }
        barrier["total"] = barrier_total
        barrier["grad"] = np.array(ref_eval["grad"], dtype=np.float64, copy=True)
        barrier["search_step_success"] = False
        barrier["coil_clearance_diagnostics"] = _owned_copy(raw.diagnostics)
        return barrier

    def _store_point(self, x: np.ndarray, raw: RawEvaluation, terms: AugmentedTerms, checked: _CheckedRaw) -> None:
        key = np.asarray(x, dtype=np.float64).tobytes()
        self._recent[key] = _Point(raw, terms, checked)
        self._recent.move_to_end(key)
        while len(self._recent) > _RECENT_POINTS:
            self._recent.popitem(last=False)

    def augmented(
        self, x: np.ndarray, multipliers: object, penalty: object
    ) -> tuple[AugmentedTerms, dict[str, object]]:
        raw, checked = self.raw(x)
        activity_tolerances = (
            raw.activity_tolerances
            if raw.activity_tolerances is not None
            else self._problem.activity_tolerances
        )
        terms, evaluation = _augmented(
            raw, self._checked.stage, multipliers, penalty, activity_tolerances, checked=checked
        )
        self._store_point(x, raw, terms, checked)
        return terms, evaluation

    def __call__(
        self, x: np.ndarray, multipliers: np.ndarray, penalty: float | np.ndarray
    ) -> dict[str, object]:
        raw, checked = self._evaluate_raw(x, record=True, allow_barrier_rejection=True)
        if raw.rejected:
            return self._barrier_evaluation(raw, multipliers, penalty)
        activity_tolerances = (
            raw.activity_tolerances
            if raw.activity_tolerances is not None
            else self._problem.activity_tolerances
        )
        terms, evaluation = _augmented(
            raw, self._checked.stage, multipliers, penalty, activity_tolerances, checked=checked
        )
        self._store_point(x, raw, terms, checked)
        return evaluation

    def point(self, x: np.ndarray) -> _Point | None:
        return self._recent.get(np.asarray(x, dtype=np.float64).tobytes())

    def snapshot_inner(self, x: np.ndarray) -> object | None:
        """The caller's state for inner iterate ``x`` when ``x`` equals, bit for
        bit, the last point this evaluator evaluated (so the caller's DOFs are
        at ``x``). Otherwise None: simsopt-alm skips this inner iterate as an
        incumbent and keeps the previous one; the step itself stands."""
        if self._live_key == np.asarray(x, dtype=np.float64).tobytes():
            return self._problem.snapshot_state()
        return None


@dataclasses.dataclass(frozen=True)
class _Resume:
    snapshot: ALMTransitionSnapshot
    x: np.ndarray
    scales: tuple[float, ...]
    initial_x0: np.ndarray
    projected_initial_x0: np.ndarray
    unusable_evaluations: int
    usable_evaluations_away_from_x0: int
    history: tuple[dict[str, JSON], ...] = ()


def _every_trial_rejected(
    unusable_evaluations: int,
    usable_evaluations_away_from_x0: int,
    converged_to_tolerances: bool,
) -> bool:
    """The explicit failure rule: at least one unusable evaluation, none
    usable away from the run's start, and no convergence to tolerances."""
    return (
        unusable_evaluations > 0
        and usable_evaluations_away_from_x0 == 0
        and not converged_to_tolerances
    )


class _Run:
    """One ``run_alm`` call after its inputs passed their checks."""

    def __init__(
        self,
        problem: AlmProblem,
        checked: _CheckedProblem,
        controls: AlmControls,
        callbacks: AlmCallbacks,
    ) -> None:
        _require_alm_dependency(require_measurement=True)
        self.problem = problem
        self.checked = checked
        self.callbacks = callbacks
        self.settings = _alm_settings(controls, checked.stage, checked.dof_scale is not None)
        self.policy = _CampaignContinuationPolicy(
            inner_chunk_maxiter=controls.inner_chunk_maxiter or None,
            dual_update_every_round=controls.dual_update_every_round,
        )
        self.inner_options = _inner_options(controls)
        self.evaluator = _Evaluator(
            problem,
            checked,
            fresh_rejection_reference=bool(controls.fresh_rejection_reference),
        )
        self.recorder = ALMHistoryRecorder.from_settings(self.settings)
        self.prior_history: tuple[dict[str, JSON], ...] = ()
        self.digest = constraint_table.scale_rules_digest(checked.stage)
        self.best_feasible_x: np.ndarray | None = None

    def _combined_history(self) -> tuple[dict[str, JSON], ...]:
        combined = tuple(
            dict(entry) for entry in (*self.prior_history, *_history_entries(self.recorder))
        )
        cap = self.settings.history_max_entries
        if cap is not None and len(combined) > int(cap):
            combined = combined[-int(cap) :]
        return combined

    def scales_at(self, x: np.ndarray, boundary: ALMOuterBoundary | None) -> list[float]:
        point = self.evaluator.point(x)
        if point is not None:
            return _as_float_list(point.terms.scales)
        best = None if boundary is None else boundary.state.best_feasible
        if best is not None and np.array_equal(best.x, x):
            return _as_float_list(best.evaluation["constraint_scales"])
        raise KeyError("no evaluation is recorded at the checkpoint x")

    def payload(self, snapshot: ALMTransitionSnapshot, boundary: ALMOuterBoundary | None) -> dict[str, JSON]:
        x = np.asarray(snapshot.x, dtype=np.float64)
        best = snapshot.best_feasible
        return {
            "schema_version": self.checked.checkpoint_version,
            "alm_schema_version": ALM_SCHEMA_VERSION,
            "stage": self.checked.stage,
            "constraint_names": list(self.checked.rows),
            "constraint_blocks": list(self.checked.blocks),
            "constraint_scales": self.scales_at(x, boundary),
            "constraint_scale_sources": list(self.checked.sources),
            "scale_rules_digest": self.digest,
            "multipliers": list(snapshot.multipliers),
            "penalty": float(snapshot.penalty),
            "trust_radius": snapshot.trust_radius,
            "x": list(snapshot.x),
            "initial_x0": list(self.evaluator.initial_x0),
            "projected_initial_x0": list(self.evaluator.projected_initial_x0),
            "unusable_evaluations": self.evaluator.unusable_evaluations,
            "usable_evaluations_away_from_x0": self.evaluator.usable_evaluations_away_from_x0,
            "history": [dict(entry) for entry in self._combined_history()],
            "best_feasible": None
            if best is None
            else {
                "x": list(best.x),
                "evaluation": _owned_copy(best.evaluation),
                "multipliers": list(best.multipliers),
                "penalty": float(best.penalty),
            },
            "inner_options": _owned_copy(self.inner_options),
            "resume_policy": {
                key: _owned_copy(getattr(snapshot, key)) for key, _kind in _RESUME_POLICY_FIELDS
            },
        }

    def on_boundary(self, inner_options: Mapping[str, object] | None, boundary: ALMOuterBoundary) -> None:
        on_outer_boundary = self.callbacks.on_outer_boundary
        if on_outer_boundary is not None:
            snapshot = transition_snapshot(boundary, inner_options)
            on_outer_boundary(AlmCheckpoint(payload=types.MappingProxyType(self.payload(snapshot, boundary))))

    def on_step(self, event: ALMOuterStepEvent) -> None:
        self.recorder.record(event)
        self.evaluator.set_reference(event.after.x)
        best = event.after.best_feasible
        if best is not None:
            self.best_feasible_x = _read_only(best.x)

    def on_accepted(self, x: np.ndarray) -> None:
        self.evaluator.set_reference(x)
        if self.callbacks.on_accepted is not None:
            point = self.evaluator.point(x)
            if point is None:
                raise KeyError("no evaluation is recorded at the accepted x")
            self.callbacks.on_accepted(_read_only(x), point.terms)

    def initial_checkpoint(self) -> None:
        """Publish the iteration-0 checkpoint at the bound-projected x0."""
        x0 = _projected_x0(self.checked.x0, self.checked.base_bounds)
        multipliers = np.zeros(len(self.checked.rows))
        penalty = self.settings.penalty_init
        self.evaluator.augmented(x0, multipliers, penalty)
        feasibility_tol, stationarity_tol = alm_penalty_schedule_tolerances(self.settings, penalty)
        boundary = ALMOuterBoundary(
            completed_outer_iterations=0,
            completed_action=_INITIAL_ACTION,
            termination_reason=None,
            constraint_names=self.checked.rows,
            constraint_blocks=self.checked.blocks,
            accepted_state=None,
            geometry_identity=None,
            state=ALMLoopState(
                x=x0,
                multipliers=multipliers,
                penalty=penalty,
                update_feasibility_tol=feasibility_tol,
                update_stationarity_tol=stationarity_tol,
                trust_radius=self.settings.trust_radius_init,
                best_feasible=None,
                total_inner_iterations=0,
                last_cap_binding_active=False,
                cap_binding_detected=False,
                cap_binding_indices=(),
                penalty_cap_reached=False,
                penalty_cap_requested=None,
                sufficient_decrease_measure=None,
                sufficient_decrease_multipliers=None,
                sufficient_decrease_penalty=None,
            ),
        )
        self.on_boundary(self.inner_options, boundary)

    def check_resume_scales(self, resume: _Resume) -> None:
        """The scales at the restored DOFs must equal the stored ones bit for bit.
        This validation re-evaluates a point from the checkpointed run, so it
        does not count toward the run's evaluation totals."""
        raw, _checked = self.evaluator.raw(resume.x, record=False)
        activity_tolerances = (
            raw.activity_tolerances
            if raw.activity_tolerances is not None
            else self.problem.activity_tolerances
        )
        resolved = constraint_table.resolve_rows(
            self.checked.stage,
            raw.row_names,
            raw.thresholds,
            activity_tolerances=activity_tolerances,
        )
        for name, stored, current in zip(self.checked.rows, resume.scales, resolved.scales):
            if np.float64(stored).tobytes() != np.float64(current).tobytes():
                raise ValueError(
                    f"resume scale of row {name!r} differs at the restored DOFs: stored {stored!r}, now {float(current)!r}"
                )
        snapshot = resume.snapshot
        if snapshot.sufficient_decrease_measure is not None:
            sd_mult = np.asarray(snapshot.sufficient_decrease_multipliers, dtype=np.float64).reshape(-1)
            sd_pen = float(snapshot.sufficient_decrease_penalty)
            hard_norm = np.asarray(raw.hard_values, dtype=np.float64).reshape(-1) / np.asarray(
                resolved.scales, dtype=np.float64
            ).reshape(-1)
            expected_sdm = (
                0.0
                if hard_norm.size == 0
                else float(np.max(np.abs(np.maximum(hard_norm, -sd_mult / sd_pen))))
            )
            if not math.isclose(
                float(snapshot.sufficient_decrease_measure),
                expected_sdm,
                rel_tol=1e-12,
                abs_tol=1e-12,
            ):
                raise ValueError(
                    f"resume sufficient_decrease_measure ({snapshot.sufficient_decrease_measure!r}) "
                    f"disagrees with restored evaluation ({expected_sdm!r})"
                )
            if snapshot.completed_action == "dual_update":
                dual_g = np.asarray(raw.dual_update_values, dtype=np.float64).reshape(-1) / np.asarray(
                    resolved.scales, dtype=np.float64
                ).reshape(-1)
                expected_mult = np.maximum(0.0, sd_mult + sd_pen * dual_g)
                if self.settings.multiplier_max is not None:
                    expected_mult = np.minimum(expected_mult, float(self.settings.multiplier_max))
                if self.settings.multiplier_decay_damping is not None:
                    theta = float(self.settings.multiplier_decay_damping)
                    damped = np.clip(sd_mult + theta * (expected_mult - sd_mult), 0.0, sd_mult)
                    if self.settings.multiplier_max is not None:
                        damped = np.minimum(damped, float(self.settings.multiplier_max))
                    expected_mult = np.where(expected_mult < sd_mult, damped, expected_mult)
                if not np.allclose(
                    np.asarray(snapshot.multipliers, dtype=np.float64).reshape(-1),
                    expected_mult,
                    rtol=1e-12,
                    atol=1e-12,
                ):
                    raise ValueError(
                        "resume multipliers disagree with dual_update from sufficient_decrease_multipliers"
                    )

    def execute(self, resume: _Resume | None) -> AlmOutcome:
        if resume is None:
            if self.callbacks.on_outer_boundary is not None:
                self.initial_checkpoint()
            checkpointing = alm_checkpointing(self.inner_options)
        else:
            self.prior_history = tuple(dict(entry) for entry in resume.history)
            self.evaluator.restore_run_counts(
                resume.initial_x0,
                resume.projected_initial_x0,
                resume.unusable_evaluations,
                resume.usable_evaluations_away_from_x0,
            )
            self.check_resume_scales(resume)
            best = resume.snapshot.best_feasible
            if best is not None:
                self.best_feasible_x = _read_only(np.array(best.x, dtype=np.float64))
            checkpointing = alm_checkpointing(self.inner_options, resume.snapshot)
        loop_inner_options = checkpointing.inner_options
        result = simsopt_alm.minimize_alm(
            self.checked.x0 if resume is None else resume.x,
            self.checked.rows,
            self.evaluator,
            self.settings,
            None if loop_inner_options is None else dict(loop_inner_options),
            inner_callback=self.callbacks.on_inner_iterate,
            accepted_callback=self.on_accepted,
            snapshot_accepted_state_fn=self.problem.snapshot_state,
            restore_incumbent_state_fn=self.problem.restore_state,
            constraint_blocks=self.checked.blocks,
            base_bounds=None if self.checked.base_bounds is None else list(self.checked.base_bounds),
            resume_from=checkpointing.resume_from,
            on_outer_step=self.on_step,
            on_outer_boundary=lambda boundary: self.on_boundary(loop_inner_options, boundary),
            continuation_policy=self.policy,
            snapshot_inner_state_fn=self.evaluator.snapshot_inner,
            dof_scale=self.checked.dof_scale,
        )
        # Terminal diagnostics from a fresh evaluation at the returned x.
        terms, evaluation = self.evaluator.augmented(result.x, result.multipliers, result.penalty)
        measurement = measure_alm_state(
            evaluation,
            multipliers=result.multipliers,
            penalty=result.penalty,
            settings=self.settings,
            x=result.x,
            base_bounds=None if self.checked.base_bounds is None else list(self.checked.base_bounds),
            constraint_names=self.checked.rows,
            constraint_blocks=self.checked.blocks,
        )
        point = self.evaluator.point(result.x)
        best_x = _read_only(result.x) if result.restored_best_feasible else self.best_feasible_x
        solver_termination_reason = str(result.termination_reason)
        converged_to_tolerances = bool(measurement.kkt_point)
        unusable_evaluations = self.evaluator.unusable_evaluations
        usable_evaluations_away_from_x0 = self.evaluator.usable_evaluations_away_from_x0
        every_trial_rejected = _every_trial_rejected(
            unusable_evaluations,
            usable_evaluations_away_from_x0,
            converged_to_tolerances,
        )
        return AlmOutcome(
            stage=self.checked.stage,
            x=_read_only(result.x),
            success=False if every_trial_rejected else bool(result.success),
            converged_to_tolerances=converged_to_tolerances,
            termination_reason="every_trial_rejected" if every_trial_rejected else solver_termination_reason,
            solver_termination_reason=solver_termination_reason,
            unusable_evaluations=unusable_evaluations,
            usable_evaluations_away_from_x0=usable_evaluations_away_from_x0,
            outer_iterations=int(result.outer_iterations),
            nit=int(result.nit),
            row_names=self.checked.rows,
            raw_values=_read_only(point.raw.values),
            normalized_values=terms.normalized_values,
            scales=terms.scales,
            scale_sources=terms.scale_sources,
            multipliers=_read_only(result.multipliers),
            penalty=float(result.penalty),
            restored_best_feasible=bool(result.restored_best_feasible),
            best_feasible_x=best_x,
            history=self._combined_history(),
        )


def _restore_after_failure(problem: AlmProblem, state_before: object, error: BaseException) -> None:
    """Put the entry state back; a failing restore raises with ``error`` as its cause."""
    try:
        problem.restore_state(state_before)
    except BaseException as restore_error:
        raise restore_error from error


def _validate_resume_loop_limits(
    parsed_resume: _Resume,
    checked: _CheckedProblem,
    settings: ALMSettings,
    inner_options: Mapping[str, object],
    *,
    policy: _CampaignContinuationPolicy,
    allow_terminal: bool = False,
) -> None:
    """Mirror outer-loop resume cap/bound checks before touching caller state or disk."""
    snapshot = parsed_resume.snapshot
    inner_chunk_maxiter = policy.inner_chunk_maxiter
    is_resumable = bool(snapshot.resume_eligible and snapshot.termination_reason is None)
    enforce_resumable = (not allow_terminal) or is_resumable
    if enforce_resumable:
        alm_checkpointing(inner_options, snapshot)
    if not np.array_equal(_projected_x0(parsed_resume.x, checked.base_bounds), parsed_resume.x):
        raise ValueError("resume x lies outside base_bounds")
    if enforce_resumable and int(snapshot.completed_outer_iterations) >= int(
        settings.max_outer_iterations
    ):
        raise ValueError(
            "resume completed_outer_iterations must be less than max_outer_iterations"
        )
    if int(snapshot.completed_outer_iterations) > int(settings.max_outer_iterations):
        raise ValueError(
            "resume completed_outer_iterations exceeds max_outer_iterations"
        )

    def _check_multipliers(values: object, label: str) -> None:
        arr = np.asarray(values, dtype=np.float64)
        if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
            raise ValueError(f"{label} must be finite and >= 0")
        if settings.multiplier_max is not None and np.any(arr > float(settings.multiplier_max)):
            raise ValueError(f"{label} exceeds multiplier_max ({settings.multiplier_max})")

    def _check_penalty(value: object, label: str) -> None:
        val = float(value)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"{label} must be finite and > 0")
        if val > float(settings.penalty_max):
            raise ValueError(f"{label} exceeds penalty_max ({settings.penalty_max})")

    _check_multipliers(snapshot.multipliers, "resume ALM multipliers")
    _check_penalty(snapshot.penalty, "resume ALM penalty")
    if settings.trust_radius_init is None:
        if snapshot.trust_radius is not None:
            raise ValueError(
                "resume ALM trust_radius must be None when trust_radius_init is None"
            )
    else:
        if snapshot.trust_radius is None:
            raise ValueError(
                "resume ALM trust_radius must be provided when trust_radius_init is set"
            )
        radius = float(snapshot.trust_radius)
        if not math.isfinite(radius) or radius <= 0.0:
            raise ValueError("resume ALM trust_radius must be finite and positive")
        if settings.trust_radius_max is not None and radius > float(
            settings.trust_radius_max
        ):
            raise ValueError(
                f"resume ALM trust_radius ({radius}) exceeds trust_radius_max "
                f"({settings.trust_radius_max})"
            )
    if snapshot.best_feasible is not None:
        _check_multipliers(snapshot.best_feasible.multipliers, "resume best-feasible ALM multipliers")
        _check_penalty(snapshot.best_feasible.penalty, "resume best-feasible ALM penalty")
        if checked.base_bounds is not None:
            bf_x = np.asarray(snapshot.best_feasible.x, dtype=np.float64)
            for idx, (lower, upper) in enumerate(checked.base_bounds):
                coord = float(bf_x[idx])
                if lower is not None and coord < float(lower):
                    raise ValueError(
                        f"resume best-feasible x[{idx}] ({coord}) is below lower bound ({lower})"
                    )
                if upper is not None and coord > float(upper):
                    raise ValueError(
                        f"resume best-feasible x[{idx}] ({coord}) exceeds upper bound ({upper})"
                    )
    if enforce_resumable and (
        snapshot.penalty_cap_reached or snapshot.penalty_cap_requested is not None
    ):
        raise ValueError(
            "resumable ALM checkpoint cannot carry penalty_cap_reached or penalty_cap_requested"
        )
    if snapshot.sufficient_decrease_measure is not None:
        _check_multipliers(
            snapshot.sufficient_decrease_multipliers,
            "resume ALM sufficient_decrease_multipliers",
        )
        _check_penalty(
            snapshot.sufficient_decrease_penalty,
            "resume ALM sufficient_decrease_penalty",
        )
        if enforce_resumable:
            sd_mult_arr = np.asarray(snapshot.sufficient_decrease_multipliers, dtype=np.float64).reshape(-1)
            cur_mult_arr = np.asarray(snapshot.multipliers, dtype=np.float64).reshape(-1)
            sd_pen = float(snapshot.sufficient_decrease_penalty)
            cur_pen = float(snapshot.penalty)
            if sd_pen > cur_pen:
                raise ValueError(
                    "resume ALM sufficient_decrease_penalty exceeds current ALM penalty"
                )
            requested_pen = sd_pen * float(settings.penalty_scale)
            can_raise = math.isfinite(requested_pen) and requested_pen <= float(settings.penalty_max)
            if snapshot.completed_action == "sufficient_decrease_hold":
                if not np.array_equal(sd_mult_arr, cur_mult_arr):
                    raise ValueError(
                        "resume sufficient_decrease_multipliers must equal multipliers on sufficient_decrease_hold"
                    )
                if cur_pen != sd_pen:
                    raise ValueError(
                        "resume sufficient_decrease_penalty must equal penalty on sufficient_decrease_hold"
                    )
            elif snapshot.completed_action in _PENALTY_ONLY_ACTIONS:
                if not np.array_equal(sd_mult_arr, cur_mult_arr):
                    raise ValueError(
                        f"resume sufficient_decrease_multipliers must equal multipliers on "
                        f"{snapshot.completed_action!r}"
                    )
                if not can_raise:
                    raise ValueError(
                        f"resumable {snapshot.completed_action!r} from penalty {sd_pen} would "
                        f"exceed penalty_max ({settings.penalty_max}) and must be terminal"
                    )
                if cur_pen != requested_pen:
                    raise ValueError(
                        f"resume penalty ({cur_pen}) disagrees with penalty increase from "
                        f"sufficient_decrease_penalty ({sd_pen})"
                    )
            elif snapshot.completed_action == "dual_update":
                same_pen = cur_pen == sd_pen
                raised_ok = can_raise and cur_pen == requested_pen
                if not (same_pen or raised_ok):
                    raise ValueError(
                        f"resume penalty ({cur_pen}) disagrees with non-terminal dual_update "
                        f"transition from sufficient_decrease_penalty ({sd_pen})"
                    )
    if int(snapshot.completed_outer_iterations) == 0 and enforce_resumable:
        if snapshot.best_feasible is not None:
            raise ValueError("resume outer-0 best_feasible must be None")
        if float(snapshot.penalty) != float(settings.penalty_init):
            raise ValueError(
                f"resume outer-0 penalty ({snapshot.penalty}) disagrees with "
                f"penalty_init ({settings.penalty_init})"
            )
        if not np.all(np.asarray(snapshot.multipliers, dtype=np.float64) == 0.0):
            raise ValueError("resume outer-0 multipliers must all be 0.0")
        if settings.trust_radius_init is None:
            if snapshot.trust_radius is not None:
                raise ValueError("resume outer-0 trust_radius must be None")
        elif snapshot.trust_radius is None or float(snapshot.trust_radius) != float(
            settings.trust_radius_init
        ):
            raise ValueError(
                f"resume outer-0 trust_radius ({snapshot.trust_radius}) disagrees with "
                f"trust_radius_init ({settings.trust_radius_init})"
            )
        expected_ftol, expected_stol = alm_penalty_schedule_tolerances(
            settings, float(settings.penalty_init)
        )
        if float(snapshot.update_feasibility_tol) != float(expected_ftol):
            raise ValueError(
                "resume outer-0 update_feasibility_tol disagrees with penalty_init schedule"
            )
        if float(snapshot.update_stationarity_tol) != float(expected_stol):
            raise ValueError(
                "resume outer-0 update_stationarity_tol disagrees with penalty_init schedule"
            )
        if (
            snapshot.last_cap_binding_active
            or snapshot.cap_binding_detected
            or len(snapshot.cap_binding_indices) != 0
            or snapshot.penalty_cap_reached
            or snapshot.penalty_cap_requested is not None
            or snapshot.sufficient_decrease_measure is not None
            or snapshot.sufficient_decrease_multipliers is not None
            or snapshot.sufficient_decrease_penalty is not None
        ):
            raise ValueError(
                "resume outer-0 cap/sufficient-decrease state must be at initial values"
            )
    cap = settings.history_max_entries
    if cap is not None and len(parsed_resume.history) > int(cap):
        raise ValueError(
            f"resume history length ({len(parsed_resume.history)}) exceeds "
            f"history_max_entries ({int(cap)})"
        )
    max_entries_per_outer = int(settings.max_subproblem_continuations) + 1
    counts_by_outer: dict[int, int] = {}
    for entry in parsed_resume.history:
        outer_it = int(entry["outer_iteration"])
        counts_by_outer[outer_it] = counts_by_outer.get(outer_it, 0) + 1
        if counts_by_outer[outer_it] > max_entries_per_outer:
            raise ValueError(
                f"resume history has {counts_by_outer[outer_it]} entries for "
                f"outer_iteration {outer_it}, exceeding max_subproblem_continuations + 1 "
                f"({max_entries_per_outer})"
            )
    if snapshot.completed_outer_iterations >= 1:
        first_outer = int(parsed_resume.history[0]["outer_iteration"])
        first_outer_count = counts_by_outer[first_outer]
        hist_inner_total = sum(int(entry["inner_iterations"]) for entry in parsed_resume.history)
        max_attempts = int(settings.max_inner_attempts)
        for idx, entry in enumerate(parsed_resume.history):
            entry_attempts = int(entry["inner_attempts"])
            entry_iters = int(entry["inner_iterations"])
            if entry_attempts > max_attempts:
                raise ValueError(
                    f"resume history[{idx}].inner_attempts ({entry_attempts}) exceeds "
                    f"max_inner_attempts ({max_attempts})"
                )
            if inner_chunk_maxiter is not None and int(inner_chunk_maxiter) > 0:
                entry_bound = entry_attempts * int(inner_chunk_maxiter)
                if entry_iters > entry_bound:
                    raise ValueError(
                        f"resume history[{idx}].inner_iterations ({entry_iters}) exceeds "
                        f"inner_attempts * inner_chunk_maxiter ({entry_bound})"
                    )
        max_evicted = (
            0
            if (cap is None or len(parsed_resume.history) < int(cap))
            else (first_outer * max_entries_per_outer - first_outer_count)
        )
        if max_evicted == 0:
            if first_outer != 1:
                raise ValueError(
                    "resume history starts past outer_iteration 1 without reaching history_max_entries"
                )
            if int(snapshot.total_inner_iterations) != hist_inner_total:
                raise ValueError(
                    "resume total_inner_iterations disagrees with untruncated history inner_iterations"
                )
        elif inner_chunk_maxiter is not None and int(inner_chunk_maxiter) > 0:
            max_per_entry = int(inner_chunk_maxiter) * max_attempts
            max_possible_total = hist_inner_total + max_evicted * max_per_entry
            if int(snapshot.total_inner_iterations) > max_possible_total:
                raise ValueError(
                    f"resume total_inner_iterations ({snapshot.total_inner_iterations}) exceeds "
                    f"maximum possible work bound ({max_possible_total})"
                )
        # Validate exact penalty progression across history and predecessor consistency.
        # Evicted same-outer-1 subproblem_continue entries cannot change penalty or multipliers,
        # so whenever first_outer == 1 the pre-history penalty is penalty_init and multipliers are 0.
        # When first_outer > 1, history[0].penalty must still be reachable from penalty_init * penalty_scale**k.
        starts_at_outer1 = first_outer == 1
        pen_scale_f = float(settings.penalty_scale)
        pen_max_f = float(settings.penalty_max)
        first_k_raises: int | None = 0 if starts_at_outer1 else None
        if not starts_at_outer1:
            first_pen = float(parsed_resume.history[0]["penalty"])
            first_act = str(parsed_resume.history[0]["action"])
            min_raises = 1 if first_act in _PENALTY_ONLY_ACTIONS else 0
            max_raises = (
                first_outer - 1
                if first_act in ("subproblem_continue", "sufficient_decrease_hold")
                else first_outer
            )
            cand_pen = float(settings.penalty_init)
            for k_raises in range(max_raises + 1):
                if not math.isfinite(cand_pen) or cand_pen > pen_max_f:
                    break
                if k_raises >= min_raises and first_pen == cand_pen:
                    first_k_raises = k_raises
                    break
                cand_pen *= pen_scale_f
            if first_k_raises is None:
                raise ValueError(
                    f"resume history[0].penalty ({first_pen}) is not reachable from "
                    f"penalty_init ({settings.penalty_init}) with penalty_scale ({pen_scale_f})"
                )
        prev_pen: float | None = float(settings.penalty_init) if starts_at_outer1 else None
        for idx, entry in enumerate(parsed_resume.history):
            entry_pen = float(entry["penalty"])
            is_last_hist = idx + 1 == len(parsed_resume.history)
            allow_cap_clamp = (not enforce_resumable) and is_last_hist
            if prev_pen is not None:
                act = str(entry["action"])
                req_pen = prev_pen * pen_scale_f
                non_term_raise = math.isfinite(req_pen) and req_pen <= pen_max_f
                if act in ("subproblem_continue", "sufficient_decrease_hold"):
                    if entry_pen != prev_pen:
                        raise ValueError(
                            f"resume history[{idx}].penalty ({entry_pen}) disagrees with "
                            f"predecessor penalty ({prev_pen}) on {act!r}"
                        )
                elif act in _PENALTY_ONLY_ACTIONS:
                    if not allow_cap_clamp:
                        if not non_term_raise:
                            raise ValueError(
                                f"resume history[{idx}] {act!r} from {prev_pen} exceeds "
                                f"penalty_max ({pen_max_f}) and cannot be non-terminal"
                            )
                        if entry_pen != req_pen:
                            raise ValueError(
                                f"resume history[{idx}].penalty ({entry_pen}) disagrees with "
                                f"penalty increase ({req_pen}) from {prev_pen} on {act!r}"
                            )
                    else:
                        clamped = min(pen_max_f, req_pen) if math.isfinite(req_pen) else prev_pen
                        if entry_pen != clamped:
                            raise ValueError(
                                f"resume history[{idx}].penalty ({entry_pen}) disagrees with "
                                f"terminal penalty update ({clamped}) from {prev_pen} on {act!r}"
                            )
                elif act == "dual_update":
                    same_p = entry_pen == prev_pen
                    raised_p = non_term_raise and entry_pen == req_pen
                    if allow_cap_clamp and not non_term_raise:
                        clamped = min(pen_max_f, req_pen) if math.isfinite(req_pen) else prev_pen
                        raised_p = entry_pen == clamped
                    if not (same_p or raised_p):
                        raise ValueError(
                            f"resume history[{idx}].penalty ({entry_pen}) disagrees with "
                            f"dual_update transition from {prev_pen}"
                        )
            prev_pen = entry_pen
        if enforce_resumable:
            if len(parsed_resume.history) >= 2:
                expected_sd_pen: float | None = float(parsed_resume.history[-2]["penalty"])
            elif starts_at_outer1:
                expected_sd_pen = float(settings.penalty_init)
            else:
                expected_sd_pen = None
            if (
                expected_sd_pen is not None
                and snapshot.sufficient_decrease_penalty is not None
                and float(snapshot.sufficient_decrease_penalty) != expected_sd_pen
            ):
                raise ValueError(
                    f"resume sufficient_decrease_penalty ({snapshot.sufficient_decrease_penalty}) "
                    f"disagrees with predecessor history penalty ({expected_sd_pen})"
                )
            # Validate update_feasibility_tol and update_stationarity_tol against the deterministic schedule.
            cur_pen = float(snapshot.penalty)
            base_ftol, base_stol = alm_penalty_schedule_tolerances(settings, cur_pen)
            min_f = float(settings.feasibility_tol)
            min_s = float(settings.stationarity_tol)
            cur_ftol = float(snapshot.update_feasibility_tol)
            cur_stol = float(snapshot.update_stationarity_tol)
            if cur_ftol < min_f:
                raise ValueError(
                    f"resume update_feasibility_tol ({cur_ftol}) is below feasibility_tol ({min_f})"
                )
            if cur_stol < min_s:
                raise ValueError(
                    f"resume update_stationarity_tol ({cur_stol}) is below stationarity_tol ({min_s})"
                )
            # Find the last penalty raise in retained history (if any).
            last_raise_idx: int | None = None
            prev_p_tol: float | None = float(settings.penalty_init) if starts_at_outer1 else None
            for idx, entry in enumerate(parsed_resume.history):
                ep = float(entry["penalty"])
                if prev_p_tol is not None and ep > prev_p_tol:
                    last_raise_idx = idx
                prev_p_tol = ep
            if last_raise_idx is None and not starts_at_outer1:
                # If history[0] is a penalty-only action or every outer 1..first_outer had to raise
                # penalty to reach history[0].penalty, history[0] is necessarily the last raise.
                if (
                    str(parsed_resume.history[0]["action"]) in _PENALTY_ONLY_ACTIONS
                    or (
                        first_k_raises is not None
                        and first_k_raises >= 1
                        and first_outer == first_k_raises
                    )
                ):
                    last_raise_idx = 0
            # Every-round dual updates replace the feasible continuations that
            # can tighten stationarity. Signal-mismatch continuations preserve it.
            stall_can_tighten = (
                settings.max_subproblem_continuations > 0 and not policy.dual_update_every_round
            )
            if last_raise_idx is not None or starts_at_outer1:
                start_idx = 0 if last_raise_idx is None else last_raise_idx + 1
                exp_f, exp_s = float(base_ftol), float(base_stol)
                had_stall_continue = last_raise_idx is None and max_evicted > 0
                for entry in parsed_resume.history[start_idx:]:
                    if entry["action"] == "dual_update":
                        exp_f = max(exp_f / pen_scale_f, min_f)
                        exp_s = max(exp_s / pen_scale_f, min_s)
                    elif (
                        entry["action"] == "subproblem_continue"
                        and not entry["meaningful_progress"]
                    ):
                        had_stall_continue = True
                if not math.isclose(cur_ftol, exp_f, rel_tol=1e-12, abs_tol=0.0):
                    raise ValueError(
                        f"resume update_feasibility_tol ({cur_ftol}) disagrees with "
                        f"scheduled tolerance ({exp_f})"
                    )
                if stall_can_tighten and had_stall_continue:
                    if cur_stol > exp_s * (1.0 + 1e-12):
                        raise ValueError(
                            f"resume update_stationarity_tol ({cur_stol}) lies outside "
                            f"continuation-tightened range [{min_s}, {exp_s}]"
                        )
                elif not math.isclose(cur_stol, exp_s, rel_tol=1e-12, abs_tol=0.0):
                    raise ValueError(
                        f"resume update tolerances ({cur_ftol}, {cur_stol}) disagree with "
                        f"scheduled tolerances ({exp_f}, {exp_s})"
                    )
            else:
                # Last penalty raise occurred at or before history[0] with first_k_raises < first_outer.
                # Bound post-raise plain dual updates by mandatory raises and retained actions;
                # if d_step == vis_duals_after_0 with history[0] raising, no stall could be evicted.
                k_r = 0 if first_k_raises is None else int(first_k_raises)
                vis_duals_after_0 = sum(
                    1 for entry in parsed_resume.history[1:] if entry["action"] == "dual_update"
                )
                vis_stall_after_0 = any(
                    entry["action"] == "subproblem_continue" and not entry["meaningful_progress"]
                    for entry in parsed_resume.history[1:]
                )
                h0_is_dual = parsed_resume.history[0]["action"] == "dual_update"
                h0_can_be_raise = h0_is_dual and k_r >= 1
                min_duals = (
                    vis_duals_after_0
                    if h0_can_be_raise
                    else vis_duals_after_0 + (1 if h0_is_dual else 0)
                )
                max_duals = (
                    ((first_outer - 1) - k_r)
                    + (1 if h0_is_dual else 0)
                    + vis_duals_after_0
                )
                tol_reachable = False
                cand_f, cand_s = float(base_ftol), float(base_stol)
                for d_step in range(max_duals + 1):
                    if d_step >= min_duals and math.isclose(
                        cur_ftol, cand_f, rel_tol=1e-12, abs_tol=0.0
                    ):
                        raised_at_start = h0_can_be_raise and d_step == vis_duals_after_0
                        if stall_can_tighten and (vis_stall_after_0 or not raised_at_start):
                            if cur_stol <= cand_s * (1.0 + 1e-12):
                                tol_reachable = True
                                break
                        elif math.isclose(cur_stol, cand_s, rel_tol=1e-12, abs_tol=0.0):
                            tol_reachable = True
                            break
                    next_f = max(cand_f / pen_scale_f, min_f)
                    next_s = max(cand_s / pen_scale_f, min_s)
                    if (
                        d_step >= min_duals
                        and d_step > vis_duals_after_0
                        and next_f == cand_f
                        and next_s == cand_s
                    ):
                        break
                    cand_f, cand_s = next_f, next_s
                if not tol_reachable:
                    raise ValueError(
                        f"resume update tolerances ({cur_ftol}, {cur_stol}) are not reachable "
                        f"from penalty {cur_pen} schedule"
                    )
            if starts_at_outer1:
                prior_has_dual = any(
                    entry["action"] == "dual_update" for entry in parsed_resume.history[:-1]
                )
                if not prior_has_dual and snapshot.sufficient_decrease_multipliers is not None:
                    if not np.all(
                        np.asarray(snapshot.sufficient_decrease_multipliers, dtype=np.float64) == 0.0
                    ):
                        raise ValueError(
                            "resume sufficient_decrease_multipliers must be 0.0 when no earlier "
                            "history entry performed a dual_update"
                        )
                if not prior_has_dual and parsed_resume.history[-1]["action"] != "dual_update":
                    if not np.all(np.asarray(snapshot.multipliers, dtype=np.float64) == 0.0):
                        raise ValueError(
                            "resume multipliers must be 0.0 when history from outer 1 has no dual_update"
                        )


def validate_resume(
    problem: AlmProblem,
    controls: AlmControls,
    resume: Mapping[str, JSON],
) -> None:
    """Validate an ALM resume payload, loop caps, and live scales without mutating state or disk.

    Performs every structural, digest, option, non-terminal, outer-loop cap,
    bound, and bit-identical scale check that :func:`run_alm` performs on
    ``resume``, then restores ``problem`` to its entry snapshot before returning.
    """
    checked = _checked_problem(problem)
    if not isinstance(controls, AlmControls):
        raise ValueError(f"controls must be AlmControls; got {type(controls).__name__}")
    controls = _validated_controls(_controls_values(controls), checked.stage)
    if checked.dof_scale is not None and controls.max_step_displacement_mm <= 0.0:
        raise ValueError("dof_scale needs --alm-max-step-displacement-mm > 0 (the geometric trust box)")
    run = _Run(problem, checked, controls, AlmCallbacks())
    parsed_resume = _parsed_resume(resume, checked, run.inner_options)
    _validate_resume_loop_limits(
        parsed_resume,
        checked,
        run.settings,
        run.inner_options,
        policy=run.policy,
    )
    state_before = problem.snapshot_state()
    try:
        run.check_resume_scales(parsed_resume)
    finally:
        problem.restore_state(state_before)


def validate_sibling_state(
    problem: AlmProblem,
    controls: AlmControls,
    sibling: Mapping[str, JSON],
) -> None:
    """Validate a sibling ``alm_state.partial.json`` payload's full typed schema.

    Allows terminal sibling states and an older generation's ``x`` while
    enforcing every schema key, numeric type, bound, cap, and history invariant.
    """
    checked = _checked_problem(problem)
    if not isinstance(controls, AlmControls):
        raise ValueError(f"controls must be AlmControls; got {type(controls).__name__}")
    controls = _validated_controls(_controls_values(controls), checked.stage)
    if checked.dof_scale is not None and controls.max_step_displacement_mm <= 0.0:
        raise ValueError("dof_scale needs --alm-max-step-displacement-mm > 0 (the geometric trust box)")
    run = _Run(problem, checked, controls, AlmCallbacks())
    parsed_sibling = _parsed_resume(
        sibling,
        checked,
        run.inner_options,
        allow_terminal=True,
        check_x_matches_x0=False,
    )
    _validate_resume_loop_limits(
        parsed_sibling,
        checked,
        run.settings,
        run.inner_options,
        allow_terminal=True,
        policy=run.policy,
    )


def run_alm(
    problem: AlmProblem,
    controls: AlmControls,
    *,
    callbacks: AlmCallbacks = AlmCallbacks(),
    resume: Mapping[str, JSON] | None = None,
) -> AlmOutcome:
    """Run the campaign ALM on ``problem``. Inputs are checked before any DOF
    moves; any failure afterwards restores the entry state and re-raises.

    ``resume`` is a state file this function's checkpoints wrote; the caller
    starts ``problem`` at its ``x``. The resumed run carries the stored loop
    state, best-feasible incumbent (x, evaluation, multipliers, penalty), the
    initial ``problem.x0``, its bound-projected start and the evaluation
    counts. The caller's own state
    at that incumbent is not in the file: if the resumed run ends on it,
    simsopt-alm returns its x without calling ``restore_state``, and the
    closing evaluation at the returned x moves the caller there through
    ``problem.evaluate``.

    A run with at least one unusable evaluation, none usable away from its
    start (the initial ``problem.x0`` or its bound projection) and no
    convergence to tolerances ends with
    ``termination_reason="every_trial_rejected"``; a rejected or non-finite
    evaluation at the run's start restores the entry state and re-raises
    ``UnusableEvaluation`` as before.
    """
    checked = _checked_problem(problem)
    if not isinstance(controls, AlmControls):
        raise ValueError(f"controls must be AlmControls; got {type(controls).__name__}")
    controls = _validated_controls(_controls_values(controls), checked.stage)
    if checked.dof_scale is not None and controls.max_step_displacement_mm <= 0.0:
        raise ValueError("dof_scale needs --alm-max-step-displacement-mm > 0 (the geometric trust box)")
    if not isinstance(callbacks, AlmCallbacks):
        raise ValueError(f"callbacks must be AlmCallbacks; got {type(callbacks).__name__}")
    for name in ("on_accepted", "on_outer_boundary", "on_inner_iterate"):
        function = getattr(callbacks, name)
        if function is not None and not callable(function):
            raise ValueError(f"callbacks.{name} must be callable or None; got {function!r}")
    run = _Run(problem, checked, controls, callbacks)
    parsed_resume = None if resume is None else _parsed_resume(resume, checked, run.inner_options)
    if parsed_resume is not None:
        _validate_resume_loop_limits(
            parsed_resume,
            checked,
            run.settings,
            run.inner_options,
            policy=run.policy,
        )
    state_before = problem.snapshot_state()
    try:
        return run.execute(parsed_resume)
    except BaseException as error:
        _restore_after_failure(problem, state_before, error)
        raise


# --- State file ------------------------------------------------------------------


_TOP_LEVEL_FIELDS: Final[tuple[str, ...]] = (
    "schema_version",
    "alm_schema_version",
    "stage",
    "constraint_names",
    "constraint_blocks",
    "constraint_scales",
    "constraint_scale_sources",
    "scale_rules_digest",
    "multipliers",
    "penalty",
    "trust_radius",
    "x",
    "initial_x0",
    "projected_initial_x0",
    "unusable_evaluations",
    "usable_evaluations_away_from_x0",
    "history",
    "best_feasible",
    "inner_options",
    "resume_policy",
)
# The loop state a resume restores beyond x, multipliers, penalty and radius.
_RESUME_POLICY_FIELDS: Final[tuple[tuple[str, str], ...]] = (
    ("completed_outer_iterations", "int"),
    ("completed_action", "str"),
    ("termination_reason", "str_or_none"),
    ("resume_eligible", "bool"),
    ("update_feasibility_tol", "float"),
    ("update_stationarity_tol", "float"),
    ("last_cap_binding_active", "bool"),
    ("sufficient_decrease_measure", "float_or_none"),
    ("sufficient_decrease_multipliers", "floats_or_none"),
    ("sufficient_decrease_penalty", "float_or_none"),
    ("total_inner_iterations", "int"),
    ("cap_binding_detected", "bool"),
    ("cap_binding_indices", "ints"),
    ("penalty_cap_reached", "bool"),
    ("penalty_cap_requested", "float_or_none"),
)


def _typed(name: str, kind: str, value: object) -> object:
    """One state-file value of ``kind``; a wrong type is a ``ValueError`` naming ``name``."""
    if kind.endswith("_or_none") and value is None:
        return None
    base = kind.removesuffix("_or_none")
    if base == "str":
        if not isinstance(value, str):
            raise ValueError(f"resume {name} must be a string; got {value!r}")
        return value
    if base == "bool":
        if type(value) is not bool:
            raise ValueError(f"resume {name} must be a bool; got {value!r}")
        return value
    if base == "int":
        return _finite_alm_integer(f"resume {name}", value)
    if base == "float":
        return _finite_alm_value(f"resume {name}", value)
    if not isinstance(value, list):
        raise ValueError(f"resume {name} must be a list; got {value!r}")
    item_kind = {"floats": "float", "ints": "int", "strs": "str"}[base]
    return tuple(_typed(f"{name}[{index}]", item_kind, item) for index, item in enumerate(value))


def _encoded_from_json(value: object) -> object:
    """The transition encoding of a value read back from JSON (lists become
    the tuples the encoding uses)."""
    if isinstance(value, list):
        return tuple(_encoded_from_json(item) for item in value)
    return value


def _parsed_best_feasible(best: object, m: int, n: int) -> ALMFeasibleIncumbentSnapshot | None:
    """The state file's best-feasible incumbent, without the caller's state."""
    if best is None:
        return None
    keys = {"x", "evaluation", "multipliers", "penalty"}
    if not isinstance(best, Mapping) or set(best) != keys:
        raise ValueError(f"resume best_feasible must be null or hold exactly {sorted(keys)}")
    x = _typed("best_feasible.x", "floats", best["x"])
    multipliers = _typed("best_feasible.multipliers", "floats", best["multipliers"])
    if len(x) != n or len(multipliers) != m:
        raise ValueError(f"resume best_feasible holds {len(x)} DOFs and {len(multipliers)} multipliers")
    if not isinstance(best["evaluation"], list):
        raise ValueError("resume best_feasible.evaluation must be a list of [key, value] pairs")
    try:
        return ALMFeasibleIncumbentSnapshot(
            x=x,
            evaluation=_encoded_from_json(best["evaluation"]),
            multipliers=multipliers,
            penalty=_typed("best_feasible.penalty", "float", best["penalty"]),
            accepted_state=None,
        )
    except TypeError as error:
        raise ValueError(f"resume best_feasible.evaluation is not a transition encoding: {error}") from error


def _parsed_resume(
    resume: object,
    checked: _CheckedProblem,
    inner_options: Mapping[str, object],
    *,
    allow_terminal: bool = False,
    check_x_matches_x0: bool = True,
) -> _Resume:
    """The state file's checks that need no evaluation: keys, types, schema,
    stage, scale-rules digest, rows, x and inner options."""
    if not isinstance(resume, Mapping):
        raise ValueError(f"resume must be a mapping; got {type(resume).__name__}")
    missing = [key for key in _TOP_LEVEL_FIELDS if key not in resume]
    extra = [key for key in resume if key not in _TOP_LEVEL_FIELDS]
    if missing or extra:
        raise ValueError(f"resume keys differ from the state file schema: missing {missing}, extra {extra}")
    if resume["schema_version"] != checked.checkpoint_version:
        raise ValueError(f"resume schema_version {resume['schema_version']!r} is not supported")
    if resume["alm_schema_version"] != ALM_SCHEMA_VERSION:
        raise ValueError(f"resume alm_schema_version {resume['alm_schema_version']!r} is not supported")
    if resume["stage"] != checked.stage:
        raise ValueError(f"resume stage {resume['stage']!r} differs from {checked.stage!r}")
    if resume["scale_rules_digest"] != constraint_table.scale_rules_digest(checked.stage):
        raise ValueError(
            f"resume scale_rules_digest {resume['scale_rules_digest']!r} differs from this table's"
        )
    m, n = len(checked.rows), checked.x0.size
    vectors = {}
    for key, kind, size in (
        ("constraint_names", "strs", m),
        ("constraint_blocks", "strs", m),
        ("constraint_scales", "floats", m),
        ("constraint_scale_sources", "strs", m),
        ("multipliers", "floats", m),
        ("x", "floats", n),
        ("initial_x0", "floats", n),
        ("projected_initial_x0", "floats", n),
    ):
        vectors[key] = _typed(key, kind, resume[key])
        if len(vectors[key]) != size:
            raise ValueError(f"resume {key} must have {size} entries; got {len(vectors[key])}")
    if vectors["constraint_names"] != checked.rows or vectors["constraint_blocks"] != checked.blocks:
        raise ValueError("resume constraint_names or constraint_blocks differ from the problem's")
    if vectors["constraint_scale_sources"] != checked.sources:
        raise ValueError("resume constraint_scale_sources differ from the table's")
    if any(float(scale) <= 0.0 for scale in vectors["constraint_scales"]):
        raise ValueError("resume constraint_scales must all be positive")
    x = np.array(vectors["x"], dtype=np.float64)
    if check_x_matches_x0 and not np.array_equal(x, checked.x0):
        raise ValueError("resume x differs from problem.x0; start the problem at the stored x")
    initial_x0 = np.array(vectors["initial_x0"], dtype=np.float64)
    projected_initial_x0 = np.array(vectors["projected_initial_x0"], dtype=np.float64)
    expected_projected_x0 = _projected_x0(initial_x0, checked.base_bounds)
    if not np.array_equal(projected_initial_x0, expected_projected_x0):
        raise ValueError(
            "resume projected_initial_x0 disagrees with initial_x0 projected onto base_bounds"
        )
    unusable_evaluations = _typed("unusable_evaluations", "int", resume["unusable_evaluations"])
    if unusable_evaluations < 0:
        raise ValueError(f"resume unusable_evaluations must be >= 0; got {unusable_evaluations!r}")
    usable_evaluations_away_from_x0 = _typed(
        "usable_evaluations_away_from_x0", "int", resume["usable_evaluations_away_from_x0"]
    )
    if usable_evaluations_away_from_x0 < 0:
        raise ValueError(
            "resume usable_evaluations_away_from_x0 must be >= 0; "
            f"got {usable_evaluations_away_from_x0!r}"
        )
    penalty = _typed("penalty", "float", resume["penalty"])
    trust_radius = _typed("trust_radius", "float_or_none", resume["trust_radius"])
    if trust_radius is not None and (not math.isfinite(float(trust_radius)) or float(trust_radius) <= 0.0):
        raise ValueError(f"resume trust_radius must be finite and positive or None; got {trust_radius!r}")
    if not isinstance(resume["history"], list) or not all(
        isinstance(entry, Mapping) for entry in resume["history"]
    ):
        raise ValueError("resume history must be a list of mappings")
    expected_history_keys = set(_HISTORY_FIELDS)
    validated_history: list[dict[str, JSON]] = []
    prev_outer_it = 0
    prev_pen_val = 0.0
    history_inner_sum = 0
    for idx, entry in enumerate(resume["history"]):
        if set(entry) != expected_history_keys:
            raise ValueError(
                f"resume history[{idx}] keys differ from the history entry schema"
            )
        outer_it = _finite_alm_integer(f"resume history[{idx}].outer_iteration", entry["outer_iteration"])
        if outer_it < 1 or outer_it < prev_outer_it:
            raise ValueError(
                f"resume history[{idx}].outer_iteration must be non-decreasing >= 1"
            )
        if prev_outer_it > 0 and outer_it - prev_outer_it > 1:
            raise ValueError(
                f"resume history[{idx}].outer_iteration skips an outer iteration"
            )
        prev_outer_it = outer_it
        for flag_key in (
            "inner_success",
            "signal_mismatch_active",
            "multiplier_cap_binding",
            "hard_positive_shift_zero",
            "meaningful_progress",
            "infeasible_stall",
        ):
            if not isinstance(entry[flag_key], bool):
                raise ValueError(f"resume history[{idx}].{flag_key} must be a bool")
        inner_iters = _finite_alm_integer(
            f"resume history[{idx}].inner_iterations", entry["inner_iterations"]
        )
        if inner_iters < 0:
            raise ValueError(f"resume history[{idx}].inner_iterations must be >= 0")
        history_inner_sum += inner_iters
        if _finite_alm_integer(f"resume history[{idx}].inner_attempts", entry["inner_attempts"]) < 0:
            raise ValueError(f"resume history[{idx}].inner_attempts must be >= 0")
        if entry["active_violation_index"] is not None:
            avi = _finite_alm_integer(
                f"resume history[{idx}].active_violation_index",
                entry["active_violation_index"],
            )
            if avi < 0 or avi >= m:
                raise ValueError(f"resume history[{idx}].active_violation_index out of range")
        if not isinstance(entry["action"], str) or not entry["action"]:
            raise ValueError(f"resume history[{idx}].action must be a non-empty string")
        pen_val = _finite_alm_value(f"resume history[{idx}].penalty", entry["penalty"])
        if pen_val <= 0.0:
            raise ValueError(f"resume history[{idx}].penalty must be positive")
        if prev_pen_val > 0.0 and pen_val < prev_pen_val:
            raise ValueError(f"resume history[{idx}].penalty decreased from {prev_pen_val} to {pen_val}")
        prev_pen_val = pen_val
        tr_val = _finite_alm_value_or_none(f"resume history[{idx}].trust_radius", entry["trust_radius"])
        if tr_val is not None and tr_val <= 0.0:
            raise ValueError(f"resume history[{idx}].trust_radius must be positive or None")
        if (
            not isinstance(entry["constraint_names"], list)
            or tuple(entry["constraint_names"]) != checked.rows
        ):
            raise ValueError(f"resume history[{idx}].constraint_names differ from problem rows")
        if (
            not isinstance(entry["constraint_scales"], list)
            or len(entry["constraint_scales"]) != m
        ):
            raise ValueError(f"resume history[{idx}].constraint_scales length mismatch")
        for s_item in entry["constraint_scales"]:
            if _finite_alm_value(f"resume history[{idx}].constraint_scales", s_item) <= 0.0:
                raise ValueError(f"resume history[{idx}].constraint_scales must be positive")
        gap_arr = entry["surrogate_minus_hard_normalized_gap"]
        if not isinstance(gap_arr, list) or len(gap_arr) != m:
            raise ValueError(
                f"resume history[{idx}].surrogate_minus_hard_normalized_gap must be a list of {m} finite floats"
            )
        for g_item in gap_arr:
            _finite_alm_value(f"resume history[{idx}].surrogate_minus_hard_normalized_gap", g_item)
        mismatch_arr = entry["surrogate_hard_sign_mismatch_by_constraint"]
        if (
            not isinstance(mismatch_arr, list)
            or len(mismatch_arr) != m
            or not all(isinstance(flag, bool) for flag in mismatch_arr)
        ):
            raise ValueError(
                f"resume history[{idx}].surrogate_hard_sign_mismatch_by_constraint must be a list of {m} bools"
            )
        if _finite_alm_value(
            f"resume history[{idx}].effective_feasibility_tolerance",
            entry["effective_feasibility_tolerance"],
        ) <= 0.0:
            raise ValueError(
                f"resume history[{idx}].effective_feasibility_tolerance must be positive"
            )
        validated_history.append(_owned_copy(dict(entry)))
    prior_history = tuple(validated_history)
    best_feasible = _parsed_best_feasible(resume["best_feasible"], m, n)
    stored_options = resume["inner_options"]
    if not isinstance(stored_options, Mapping):
        raise ValueError("resume inner_options must be a mapping")
    if "maxiter" in stored_options and stored_options["maxiter"] is not None:
        if _finite_alm_integer("resume inner_options['maxiter']", stored_options["maxiter"]) < 0:
            raise ValueError("resume inner_options['maxiter'] must be >= 0")
    if {k: v for k, v in stored_options.items() if k != "maxiter"} != {
        k: v for k, v in inner_options.items() if k != "maxiter"
    }:
        raise ValueError("resume inner_options differ from this run's (maxiter aside)")
    policy = resume["resume_policy"]
    if not isinstance(policy, Mapping) or set(policy) != {key for key, _kind in _RESUME_POLICY_FIELDS}:
        raise ValueError("resume resume_policy keys differ from the state file schema")
    loop = {key: _typed(f"resume_policy[{key!r}]", kind, policy[key]) for key, kind in _RESUME_POLICY_FIELDS}
    is_resumable = bool(loop["resume_eligible"] and loop["termination_reason"] is None)
    if not allow_terminal and not is_resumable:
        raise ValueError("resume names a terminal checkpoint; it cannot be resumed")
    enforce_resumable = (not allow_terminal) or is_resumable
    for idx, entry in enumerate(validated_history):
        same_next_outer = (
            idx + 1 < len(validated_history)
            and int(validated_history[idx + 1]["outer_iteration"]) == int(entry["outer_iteration"])
        )
        if same_next_outer:
            if entry["action"] != "subproblem_continue":
                raise ValueError(
                    f"resume history[{idx}].action must be 'subproblem_continue' before "
                    f"another entry for outer_iteration {entry['outer_iteration']}; "
                    f"got {entry['action']!r}"
                )
        else:
            is_last_entry = idx + 1 == len(validated_history)
            allow_terminal_continue = (not enforce_resumable) and is_last_entry
            if entry["action"] == "subproblem_continue" and not allow_terminal_continue:
                raise ValueError(
                    f"resume history[{idx}].action cannot be 'subproblem_continue' on the "
                    f"final entry of outer_iteration {entry['outer_iteration']}"
                )
            if (enforce_resumable or not is_last_entry) and (
                entry["action"] not in _RESUMABLE_OUTER_ACTIONS
            ):
                raise ValueError(
                    f"resume history[{idx}].action {entry['action']!r} is not a resumable "
                    f"non-terminal outer action"
                )
    sd_fields = (
        loop["sufficient_decrease_measure"],
        loop["sufficient_decrease_multipliers"],
        loop["sufficient_decrease_penalty"],
    )
    if any(v is not None for v in sd_fields) and not all(v is not None for v in sd_fields):
        raise ValueError(
            "resume sufficient_decrease_measure, multipliers, and penalty must be all None or all set"
        )
    if loop["sufficient_decrease_measure"] is not None:
        if float(loop["sufficient_decrease_measure"]) < 0.0:
            raise ValueError("resume sufficient_decrease_measure must be >= 0")
        if len(loop["sufficient_decrease_multipliers"]) != m:
            raise ValueError(
                f"resume sufficient_decrease_multipliers must have {m} entries"
            )
        if float(loop["sufficient_decrease_penalty"]) <= 0.0:
            raise ValueError("resume sufficient_decrease_penalty must be positive")
    completed_outer = int(loop["completed_outer_iterations"])
    total_inner = int(loop["total_inner_iterations"])
    if completed_outer == 0:
        if prior_history:
            raise ValueError("resume history must be empty when completed_outer_iterations is 0")
        if enforce_resumable and loop["completed_action"] != _INITIAL_ACTION:
            raise ValueError(
                f"resume completed_action must be {_INITIAL_ACTION!r} when "
                f"completed_outer_iterations is 0; got {loop['completed_action']!r}"
            )
        if total_inner != 0:
            raise ValueError(
                "resume total_inner_iterations must be 0 when completed_outer_iterations is 0"
            )
        if not np.array_equal(x, projected_initial_x0):
            raise ValueError(
                "resume x must equal projected_initial_x0 when completed_outer_iterations is 0"
            )
        if unusable_evaluations != 0 or usable_evaluations_away_from_x0 != 0:
            raise ValueError(
                "resume evaluation counts must be 0 when completed_outer_iterations is 0"
            )
    else:
        if not prior_history:
            raise ValueError("resume history must not be empty when completed_outer_iterations >= 1")
        if int(prior_history[-1]["outer_iteration"]) != completed_outer:
            raise ValueError(
                "resume history last outer_iteration disagrees with completed_outer_iterations"
            )
        if enforce_resumable:
            if loop["completed_action"] not in _RESUMABLE_OUTER_ACTIONS:
                raise ValueError(
                    f"resume completed_action {loop['completed_action']!r} is terminal or invalid "
                    "for a resumable checkpoint"
                )
            if prior_history[-1]["action"] != loop["completed_action"]:
                raise ValueError(
                    "resume history last action disagrees with resume_policy.completed_action"
                )
            if float(penalty) != float(prior_history[-1]["penalty"]):
                raise ValueError(
                    f"resume penalty ({penalty}) disagrees with history[-1].penalty "
                    f"({prior_history[-1]['penalty']})"
                )
            if trust_radius != prior_history[-1]["trust_radius"]:
                raise ValueError(
                    f"resume trust_radius ({trust_radius!r}) disagrees with "
                    f"history[-1].trust_radius ({prior_history[-1]['trust_radius']!r})"
                )
            hist_scales = [float(s) for s in prior_history[-1]["constraint_scales"]]
            for row_name, cur_scale, hist_scale in zip(
                checked.rows, vectors["constraint_scales"], hist_scales
            ):
                if float(cur_scale) != hist_scale:
                    raise ValueError(
                        f"resume constraint_scales for row {row_name!r} disagrees with "
                        "history[-1].constraint_scales"
                    )
            if loop["sufficient_decrease_measure"] is None:
                raise ValueError(
                    "resume sufficient_decrease_measure must be set when completed_outer_iterations >= 1"
                )
    if total_inner == 0 and not np.array_equal(x, projected_initial_x0):
        raise ValueError(
            "resume total_inner_iterations cannot be 0 when x moved from projected_initial_x0"
        )
    if total_inner < history_inner_sum:
        raise ValueError("resume total_inner_iterations is less than the sum of history inner_iterations")
    # The caller's state is opaque to this module, so neither the boundary nor
    # the incumbent carries it (accepted_state None).
    snapshot = ALMTransitionSnapshot(
        x=vectors["x"],
        accepted_state=None,
        geometry_identity=None,
        constraint_names=checked.rows,
        constraint_blocks=checked.blocks,
        multipliers=vectors["multipliers"],
        penalty=penalty,
        trust_radius=trust_radius,
        best_feasible=best_feasible,
        inner_options=None,
        **loop,
    )
    return _Resume(
        snapshot=snapshot,
        x=x,
        scales=vectors["constraint_scales"],
        initial_x0=initial_x0,
        projected_initial_x0=projected_initial_x0,
        unusable_evaluations=unusable_evaluations,
        usable_evaluations_away_from_x0=usable_evaluations_away_from_x0,
        history=prior_history,
    )


def _fsync_directory(directory: Path) -> None:
    """Flush directory entry metadata to durable storage on POSIX filesystems."""
    flags = getattr(os, "O_RDONLY", None)
    if flags is None or os.name == "nt":
        return
    flags |= getattr(os, "O_DIRECTORY", 0)
    dir_fd = os.open(directory, flags)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def write_alm_partial_state(out_dir: Path, checkpoint: AlmCheckpoint) -> Path:
    """Write ``alm_state.partial.json`` in ``out_dir`` atomically (temporary
    file in the same folder, file fsync, ``os.replace``, and parent directory fsync)."""
    directory = Path(out_dir)
    if not directory.is_dir():
        raise ValueError(f"out_dir must name an existing directory; got {str(out_dir)!r}")
    if not isinstance(checkpoint, AlmCheckpoint):
        raise ValueError(f"checkpoint must be an AlmCheckpoint; got {type(checkpoint).__name__}")
    text = json.dumps(_owned_copy(checkpoint.payload), allow_nan=False, sort_keys=True, indent=1)
    target = directory / _STATE_FILE_NAME
    handle = tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=directory, prefix=".alm_state.", suffix=".tmp", delete=False
    )
    try:
        with handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(handle.name, target)
    except BaseException:
        Path(handle.name).unlink(missing_ok=True)
        raise
    _fsync_directory(directory)
    return target
