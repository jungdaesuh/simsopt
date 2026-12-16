"""Command-line driver for the single-stage coil-clearance optimization.

The driver loads one resume packet (a vacuum coil set and its solved Boozer
surface), builds the single-stage objective, and runs either a soft-penalty
L-BFGS-B search or the augmented Lagrangian (ALM) adapter.  Single-stage means
that the vacuum Boozer surface is re-solved at every evaluation, so the search
policy owns the accepted state separately from the last evaluated trial: a
failed solve, an invalid step, a runaway step, or a hardware violation returns
a rejection value with the accepted gradient and restores the accepted state
before the next line-search trial.  All objective mathematics lives in
``single_stage_objectives``, all keep-out mathematics in ``keepout``, and all
ALM algebra in ``alm_adapter``.  Lengths are metres, currents amperes, angles
radians; the optimizer coordinates are the free coil and winding-surface DOFs
supplied by the packet.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import tempfile
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Final

import numpy as np
from scipy.optimize import minimize

import alm_adapter
import constraint_table
import handoff
import keepout
import single_stage_objectives
from simsopt.geo.boozersurface import CHORD_NEWTON_ABORT_REASONS

_SOLVER_CHECKPOINT_SCHEMA_VERSION: Final[str] = "coil_clearance_single_stage_solver_v1"
_RESUME_POLICY_DIGEST_PREFIX: Final[bytes] = b"coil-clearance-alm-resume-policy-v1\0"
_RUNAWAY_TRIAL_STEP_NORM: Final[float] = 10.0
_STEP_NORM_EPSILON: Final[float] = 1.0e-12
_REJECTION_BARRIER_FLOOR: Final[float] = 0.02
_PENALTY_STEP_CAP_CHUNK_MAXITER: Final[int] = 1
_SOBOLEV_ALPHA: Final[float] = 1.0
_SOBOLEV_POWER: Final[int] = 2
_NONGEOMETRIC_RELATIVE_SCALE: Final[float] = 1.0e-2
_SENSITIVITY_RELATIVE_STEP: Final[float] = 1.0e-6
_METRES_PER_MILLIMETRE: Final[float] = 1.0e-3
_CURVATURE_TRAVERSAL_BAND_RATIO: Final[float] = 0.0
_CURVATURE_TRAVERSAL_EVAL_BUDGET: Final[int] = 0
_HARDWARE_SEARCH_SOFT_ITERATIONS: Final[int] = 0
_ALM_EVALUATION_CACHE_LIMIT: Final[int] = 2
_CURVATURE_VIOLATION_REL_TOLERANCE: Final[float] = 1.0e-6
_POSITIVE_MIN: Final[float] = 1.0e-12
_POSITIVE_MAX: Final[float] = 1.0e6
_SHA256_CHARACTERS: Final[str] = "0123456789abcdef"
_POSITIVE_SCALE_SINGLE_SURFACE: Final[float] = 1.0
_DEFAULT_OUTPUT_ROOT: Final[str] = "single_stage_output"
_CURVE_FOURIER_DOF_PREFIXES: Final[tuple[str, ...]] = (
    "phic(",
    "phis(",
    "thetac(",
    "thetas(",
)
_HARD_CHECK_GROUPS: Final[tuple[tuple[str, tuple[str, ...]], ...]] = (
    ("coil_coil_spacing", ("coil_coil_spacing",)),
    ("coil_surface_spacing", ("coil_surface_spacing",)),
    ("max_curvature", ("max_curvature",)),
    ("coil_length", ("coil_length_upper_bound", "coil_length_min")),
    ("poloidal_extent", ("poloidal_extent",)),
    ("width", ("width_min", "width_max")),
    ("self_intersect", ("self_intersect",)),
    ("banana_current", ("banana_current_upper_bound",)),
)
_OPTIONAL_HARD_CHECK_GROUPS: Final[tuple[tuple[str, tuple[str, ...]], ...]] = (
    ("hardware_keepout", ("hardware_keepout",)),
    ("vessel_wall_band", ("vessel_wall_band",)),
)
_COUNTER_RESULT_KEYS: Final[tuple[tuple[str, str], ...]] = (
    ("accepted_iterations", "SEARCH_STEP_IT"),
    ("surface_solve_attempts", "SEARCH_STEP_SURFACE_SOLVE_ATTEMPTS"),
    ("surface_solve_successes", "SEARCH_STEP_SURFACE_SOLVE_SUCCESSES"),
    ("surface_solve_failures", "SEARCH_STEP_SURFACE_SOLVE_FAILURES"),
    ("invalid_state_rejects_total", "INVALID_STATE_REJECTS_TOTAL"),
    ("optimizer_invalid_accepts_total", "OPTIMIZER_INVALID_ACCEPTS_TOTAL"),
    ("surface_solve_rejects", "SEARCH_STEP_SURFACE_SOLVE_REJECTS"),
    ("hardware_rejects", "SEARCH_STEP_HARDWARE_REJECTS"),
    ("step_norm_rejects", "SEARCH_STEP_STEP_NORM_REJECTS"),
    ("curvature_precheck_rejects", "SEARCH_STEP_CURVATURE_PRECHECK_REJECTS"),
    ("curvature_overcap_boozer_evals", "SEARCH_STEP_CURVATURE_OVERCAP_BOOZER_EVALS"),
    ("nonfinite_evaluation_rejects", "SEARCH_STEP_NONFINITE_EVALUATION_REJECTS"),
    ("boozer_chord_hits", "BOOZER_CHORD_HITS"),
    ("boozer_lbfgs_fallbacks", "BOOZER_LBFGS_FALLBACKS"),
)
_RUN_COUNTER_KEYS: Final[tuple[str, ...]] = (
    "accepted_iterations",
    "surface_solve_attempts",
    "surface_solve_successes",
    "surface_solve_failures",
    "invalid_state_rejects_total",
    "optimizer_invalid_accepts_total",
    "surface_solve_rejects",
    "hardware_rejects",
    "step_norm_rejects",
    "curvature_precheck_rejects",
    "curvature_overcap_boozer_evals",
    "nonfinite_evaluation_rejects",
    "boozer_chord_hits",
    "boozer_lbfgs_fallbacks",
    "boozer_chord_abort_reasons",
)
_SOLVER_CHECKPOINT_COMMON_KEYS: Final[tuple[str, ...]] = (
    "schema_version",
    "constraint_method",
    "resume_packet_identity",
    "requested_maxiter",
    "runtime_maxiter",
    "remaining_maxiter",
    "runtime_inner_maxiter",
    "remaining_inner_maxiter",
    "accepted_iterations",
    "accepted_boozer_stage",
    "accepted_incumbent",
    "best_feasible",
    "run_counters",
    "out_dir_iter",
    "scale_rules_digest",
    "realized_scales",
    "resume_policy_digest",
    "trace_next_index",
)
_PACKET_IDENTITY_KEYS: Final[tuple[str, ...]] = (
    "bs_sha256",
    "results_sha256",
    "surface_sha256",
    "state_sha256",
)


def _real_value(name: str, value: object) -> float:
    """Return ``value`` as a finite float, rejecting bools and non-numbers.

    Args:
        name (str): Parameter name used in the error message.
        value (object): Candidate scalar value.

    Returns:
        float: Finite float conversion of ``value``.

    Raises:
        ValueError: If ``value`` is a bool, non-real or non-finite.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a real number; got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite; got {value!r}")
    return number


def _positive_value(name: str, value: object) -> float:
    """Return a finite float in the positive threshold range ``[1e-12, 1e6]``.

    Args:
        name (str): Parameter name used in the error message.
        value (object): Candidate threshold, scale or smoothing width.

    Returns:
        float: Finite value within the contract's positive range.

    Raises:
        ValueError: If ``value`` is non-real, non-finite or out of range.
    """
    number = _real_value(name, value)
    if not _POSITIVE_MIN <= number <= _POSITIVE_MAX:
        raise ValueError(f"{name} must lie in [1e-12, 1e6]; got {value!r}")
    return number


def _nonnegative_value(name: str, value: object) -> float:
    """Return a finite non-negative weight."""
    number = _real_value(name, value)
    if number < 0.0:
        raise ValueError(f"{name} must be >= 0; got {value!r}")
    return number


def _int_value(name: str, value: object, low: int, high: int | None = None) -> int:
    """Return an integer in ``[low, high]`` (``high=None`` means no upper cap).

    Args:
        name (str): Parameter name used in the error message.
        value (object): Candidate integer; Python and numpy bools are rejected.
        low (int): Inclusive lower bound.
        high (int | None): Inclusive upper bound, or None for no upper cap.

    Returns:
        int: Checked integer value.

    Raises:
        ValueError: If ``value`` is not an int or lies outside the range.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an int; got {value!r}")
    number = int(value)
    if number < low or (high is not None and number > high):
        high_text = "inf" if high is None else str(high)
        raise ValueError(f"{name} must lie in [{low}, {high_text}]; got {value!r}")
    return number


def _bool_value(name: str, value: object) -> bool:
    """Return ``value`` when it is a Python bool; reject ints and numpy bools."""
    if type(value) is not bool:
        raise ValueError(f"{name} must be a bool; got {value!r}")
    return value


def _checked_existing_file(name: str, value: object) -> Path:
    """Return ``Path(value)`` when it names an existing regular file."""
    if not isinstance(value, (str, os.PathLike)):
        raise ValueError(f"{name} must be a path; got {value!r}")
    path = Path(value)
    if not path.is_file():
        raise ValueError(f"{name} must name an existing regular file; got {str(value)!r}")
    return path


def _checked_sha256(name: str, value: object) -> str:
    """Return a 64-character lowercase hexadecimal digest string."""
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in _SHA256_CHARACTERS for character in value)
    ):
        raise ValueError(f"{name} must be 64 lowercase hexadecimal characters; got {value!r}")
    return value


def _checked_dof_vector(name: str, value: object, size: int | None = None) -> np.ndarray:
    """Convert a real 1-D DOF vector to float64, rejecting bool/complex/object/string data.

    Args:
        name (str): Parameter name used in the error message.
        value (object): Candidate 1-D vector.
        size (int | None): Required length, or None when any positive length is accepted.

    Returns:
        np.ndarray: Owned finite float64 copy shaped ``(n,)``.

    Raises:
        ValueError: If dtype, dimensionality, length or finiteness is invalid.
    """
    raw = np.asarray(value)
    if raw.dtype.kind not in "fiu":
        raise ValueError(
            f"{name} must be a real numeric vector; got dtype {raw.dtype} and value {value!r}"
        )
    array = np.asarray(raw, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional; got shape {array.shape}")
    if size is not None and array.size != size:
        raise ValueError(f"{name} must have length {size}; got {array.size}")
    if array.size == 0:
        raise ValueError(f"{name} must be non-empty; got {value!r}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite; got {value!r}")
    return array.copy()


def _jsonable(value: object) -> object:
    """Return a plain JSON value: mappings become dicts, arrays and tuples lists.

    Non-finite floats become None so JSON output can stay strict
    (``allow_nan=False``); callers that need exact finite provenance validate
    values before serialization or use explicit checks at read time.

    Args:
        value (object): Value built from JSON primitives, mappings, tuples or arrays.

    Returns:
        object: Plain JSON-serializable value.

    Raises:
        ValueError: If ``value`` contains a type with no JSON representation.
    """
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return value
    raise ValueError(f"value of type {type(value).__name__} is not JSON data")


def _canonical_json_bytes(value: object) -> bytes:
    """Canonical JSON bytes (sorted keys, compact separators, Python float repr)."""
    return json.dumps(
        _jsonable(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _fsync_file(path: Path) -> None:
    """Flush a file's bytes to durable storage."""
    with path.open("rb") as handle:
        os.fsync(handle.fileno())


def _write_json_atomic(path: Path, payload: object) -> None:
    """Write JSON atomically through a temporary file in the target folder.

    The temporary file is created next to the target, flushed and fsynced, and
    then published with ``os.replace`` so readers never observe a partial JSON
    document. The parent directory is created when needed.

    Args:
        path (Path): Destination JSON file.
        payload (object): JSON payload converted with :func:`_jsonable`.

    Raises:
        ValueError: If ``payload`` is not JSON data or contains non-finite values.
        OSError: If staging, syncing or replacing the file fails.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(
        _jsonable(payload),
        indent=2,
        sort_keys=True,
        ensure_ascii=True,
        allow_nan=False,
    ) + "\n"
    descriptor, temporary_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    flags = getattr(os, "O_RDONLY", None)
    if flags is not None and os.name != "nt":
        dir_fd = os.open(path.parent, flags | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)


def _write_optimizable_atomic(optimizable: object, target: Path) -> None:
    """Save a simsopt optimizable atomically through a temporary file.

    The temporary file keeps the destination's suffix so simsopt selects the
    same serialization format; it is fsynced and renamed into place.

    Args:
        optimizable (object): Simsopt optimizable exposing ``save(path)``.
        target (Path): Destination file.

    Raises:
        OSError: If save or replacement fails.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=str(target.parent), prefix=f".{target.name}.", suffix=f".tmp{target.suffix}"
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        optimizable.save(str(temporary))
        _fsync_file(temporary)
        os.replace(temporary, target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _new_run_counters() -> dict[str, object]:
    """Fresh counters for one single-stage run, with every chord fallback key."""
    counters: dict[str, object] = {
        "accepted_iterations": 0,
        "surface_solve_attempts": 0,
        "surface_solve_successes": 0,
        "surface_solve_failures": 0,
        "invalid_state_rejects_total": 0,
        "optimizer_invalid_accepts_total": 0,
        "surface_solve_rejects": 0,
        "hardware_rejects": 0,
        "step_norm_rejects": 0,
        "curvature_precheck_rejects": 0,
        "curvature_overcap_boozer_evals": 0,
        "nonfinite_evaluation_rejects": 0,
        "boozer_chord_hits": 0,
        "boozer_lbfgs_fallbacks": 0,
        "boozer_chord_abort_reasons": {
            reason: 0 for reason in CHORD_NEWTON_ABORT_REASONS
        },
    }
    return counters


def _copy_run_counters(counters: Mapping[str, object]) -> dict[str, object]:
    """Return an owned copy of a run-counter mapping."""
    return {
        "accepted_iterations": int(counters["accepted_iterations"]),
        "surface_solve_attempts": int(counters["surface_solve_attempts"]),
        "surface_solve_successes": int(counters["surface_solve_successes"]),
        "surface_solve_failures": int(counters["surface_solve_failures"]),
        "invalid_state_rejects_total": int(counters["invalid_state_rejects_total"]),
        "optimizer_invalid_accepts_total": int(
            counters["optimizer_invalid_accepts_total"]
        ),
        "surface_solve_rejects": int(counters["surface_solve_rejects"]),
        "hardware_rejects": int(counters["hardware_rejects"]),
        "step_norm_rejects": int(counters["step_norm_rejects"]),
        "curvature_precheck_rejects": int(counters["curvature_precheck_rejects"]),
        "curvature_overcap_boozer_evals": int(
            counters["curvature_overcap_boozer_evals"]
        ),
        "nonfinite_evaluation_rejects": int(
            counters["nonfinite_evaluation_rejects"]
        ),
        "boozer_chord_hits": int(counters["boozer_chord_hits"]),
        "boozer_lbfgs_fallbacks": int(counters["boozer_lbfgs_fallbacks"]),
        "boozer_chord_abort_reasons": {
            reason: int(counters["boozer_chord_abort_reasons"][reason])
            for reason in CHORD_NEWTON_ABORT_REASONS
        },
    }


def _validate_run_counters(value: object) -> dict[str, object]:
    """Validate a checkpointed run-counter mapping and return an owned copy."""
    if not isinstance(value, Mapping):
        raise ValueError("run_counters must be a mapping")
    keys = set(value)
    expected = set(_RUN_COUNTER_KEYS)
    if keys != expected:
        missing = sorted(expected - keys)
        extra = sorted(keys - expected)
        raise ValueError(f"run_counters keys differ: missing {missing}, extra {extra}")
    counters = _new_run_counters()
    for key in _RUN_COUNTER_KEYS:
        if key == "boozer_chord_abort_reasons":
            abort = value[key]
            if not isinstance(abort, Mapping):
                raise ValueError("run_counters.boozer_chord_abort_reasons must be a mapping")
            abort_keys = set(abort)
            expected_abort = set(CHORD_NEWTON_ABORT_REASONS)
            if abort_keys != expected_abort:
                missing_abort = sorted(expected_abort - abort_keys)
                extra_abort = sorted(abort_keys - expected_abort)
                raise ValueError(
                    "run_counters.boozer_chord_abort_reasons keys differ: "
                    f"missing {missing_abort}, extra {extra_abort}"
                )
            counters[key] = {
                reason: _int_value(
                    f"run_counters.boozer_chord_abort_reasons[{reason!r}]",
                    abort[reason],
                    0,
                )
                for reason in CHORD_NEWTON_ABORT_REASONS
            }
        else:
            counters[key] = _int_value(f"run_counters[{key!r}]", value[key], 0)
    return counters


def _checked_abort_reasons(name: str, value: object) -> dict[str, int]:
    """Validate a complete chord-Newton abort-reason mapping."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    if set(value) != set(CHORD_NEWTON_ABORT_REASONS):
        raise ValueError(
            f"{name} keys must be {list(CHORD_NEWTON_ABORT_REASONS)}; got {sorted(value)}"
        )
    return {
        reason: _int_value(f"{name}[{reason!r}]", value[reason], 0)
        for reason in CHORD_NEWTON_ABORT_REASONS
    }


def _record_chord_counters(
    counters: dict[str, object],
    report: single_stage_objectives.SurfaceSolveReport | None,
) -> tuple[int, int, dict[str, int]]:
    """Add one surface-solve report's chord deltas to the run counters.

    Args:
        counters (dict[str, object]): Mutable cumulative run counters.
        report (SurfaceSolveReport | None): One evaluation's solve report, or None
            when no surface solve ran.

    Returns:
        tuple[int, int, dict[str, int]]: Chord hits, L-BFGS fallback count and a
        mapping of nonzero fallback abort-reason deltas for the trace line.
    """
    if report is None:
        return 0, 0, {}
    chord_hits = int(report.chord_hits)
    lbfgs_fallbacks = int(report.lbfgs_fallbacks)
    counters["boozer_chord_hits"] = int(counters["boozer_chord_hits"]) + chord_hits
    counters["boozer_lbfgs_fallbacks"] = (
        int(counters["boozer_lbfgs_fallbacks"]) + lbfgs_fallbacks
    )
    abort_deltas: dict[str, int] = {}
    abort_counters = counters["boozer_chord_abort_reasons"]
    if not isinstance(abort_counters, dict):
        raise ValueError("boozer_chord_abort_reasons counters must be a dict")
    for reason in CHORD_NEWTON_ABORT_REASONS:
        delta = int(report.abort_reasons.get(reason, 0))
        if delta:
            abort_counters[reason] = int(abort_counters[reason]) + delta
            abort_deltas[reason] = delta
    return chord_hits, lbfgs_fallbacks, abort_deltas


def _surface_solve_ok(report: object) -> bool:
    """Whether a surface-solve report counts as a successful non-self-intersecting solve."""
    return bool(
        getattr(report, "success", False)
        and not bool(getattr(report, "self_intersecting", False))
    )


def _increment_counter(counters: dict[str, object], name: str) -> None:
    """Increment one integer run counter by one."""
    counters[name] = int(counters[name]) + 1


def _record_surface_attempt(counters: dict[str, object], *, success: bool) -> None:
    """Record one surface-solve attempt and its success/failure outcome."""
    _increment_counter(counters, "surface_solve_attempts")
    if success:
        _increment_counter(counters, "surface_solve_successes")
    else:
        _increment_counter(counters, "surface_solve_failures")


def _hardware_rejection_increment(previous_objective: float) -> float:
    """Flat rejection increment from the last accepted objective."""
    return max(abs(float(previous_objective)), 1.0)


def _hard_row_checks(
    hard_values: Mapping[str, float],
) -> tuple[dict[str, bool], dict[str, bool], bool]:
    """Evaluate the eight hard hardware checks plus any present optional checks.

    Each row is feasible when its hard signed value is finite and ``<= 0``.
    Missing required rows fail closed; optional keep-out/vessel rows participate
    only when the problem built them.

    Args:
        hard_values (Mapping[str, float]): Hard signed row values keyed by row name.

    Returns:
        tuple[dict[str, bool], dict[str, bool], bool]: The eight core check
        booleans, the present optional check booleans, and their conjunction.
    """
    checks: dict[str, bool] = {}
    for name, row_names in _HARD_CHECK_GROUPS:
        present = [row for row in row_names if row in hard_values]
        if not present:
            checks[name] = False
            continue
        checks[name] = all(
            math.isfinite(float(hard_values[row])) and float(hard_values[row]) <= 0.0
            for row in present
        )
    optional_checks: dict[str, bool] = {}
    for name, row_names in _OPTIONAL_HARD_CHECK_GROUPS:
        present = [row for row in row_names if row in hard_values]
        if not present:
            continue
        optional_checks[name] = all(
            math.isfinite(float(hard_values[row])) and float(hard_values[row]) <= 0.0
            for row in present
        )
    feasible = all(checks.values()) and all(optional_checks.values())
    return checks, optional_checks, feasible


def _all_active_hard_rows_feasible(
    hard_values: Mapping[str, float],
    active_row_names: Sequence[str],
) -> tuple[dict[str, bool], dict[str, bool], bool, bool]:
    """Evaluate hardware checks and full active-row feasibility including LCFS rows.

    Returns ``(checks, optional_checks, hardware_ok, all_rows_ok)``.
    ``hardware_ok`` preserves the hardware-only diagnostic; ``all_rows_ok``
    additionally requires every active row in ``active_row_names`` (including
    every active ``lcfs_*`` boundary row) to be present, finite, and ``<= 0``.
    """
    checks, optional_checks, hardware_ok = _hard_row_checks(hard_values)
    if not hardware_ok:
        return checks, optional_checks, False, False
    for row in active_row_names:
        if row not in hard_values:
            return checks, optional_checks, True, False
        value = float(hard_values[row])
        if not math.isfinite(value) or value > 0.0:
            return checks, optional_checks, True, False
    return checks, optional_checks, True, True


def _alm_search_hardware_ok(
    hard_values: Mapping[str, float],
    thresholds: Mapping[str, float],
    alm_row_names: Sequence[str],
) -> bool:
    """Evaluate the donor ALM search-step hardware check.

    Covers the eight core groups and present optional groups (allowing the
    donor's ``1e-6`` relative tolerance on ``max_curvature``) plus every
    ``lcfs_*`` row present in ``alm_row_names`` (strict ``<= 0``).
    """
    curvature_cap = thresholds.get("max_curvature")
    if curvature_cap is None or not math.isfinite(float(curvature_cap)) or float(curvature_cap) <= 0.0:
        return False
    curvature_tol = _CURVATURE_VIOLATION_REL_TOLERANCE * float(curvature_cap)
    for _name, row_names in _HARD_CHECK_GROUPS:
        present = [row for row in row_names if row in hard_values]
        if not present:
            return False
        for row in present:
            val = float(hard_values[row])
            limit = curvature_tol if row == "max_curvature" else 0.0
            if not math.isfinite(val) or val > limit:
                return False
    for _name, row_names in _OPTIONAL_HARD_CHECK_GROUPS:
        present = [row for row in row_names if row in hard_values]
        if not present:
            continue
        for row in present:
            val = float(hard_values[row])
            if not math.isfinite(val) or val > 0.0:
                return False
    for row in alm_row_names:
        if not str(row).startswith("lcfs_"):
            continue
        if row not in hard_values:
            return False
        val = float(hard_values[row])
        if not math.isfinite(val) or val > 0.0:
            return False
    return True


@dataclasses.dataclass(frozen=True)
class _CurvatureTraversalDecision:
    """Cheap curvature precheck outcome for one trial point."""

    allow_boozer_eval: bool
    over_threshold: bool
    reason: str
    far_invalid_limit: float


def _decide_curvature_traversal(
    *,
    max_curvature: float,
    curvature_threshold: float,
    band_ratio: float,
    eval_budget: int,
    used_budget: int,
) -> _CurvatureTraversalDecision:
    """Decide whether a trial may proceed to the Boozer solve from its max curvature.

    Args:
        max_curvature (float): Trial maximum banana-centreline curvature [1/m].
        curvature_threshold (float): Allowed curvature threshold [1/m].
        band_ratio (float): Non-negative fractional traversal band above the cap.
        eval_budget (int): Allowed over-cap Boozer evaluations.
        used_budget (int): Over-cap Boozer evaluations already used this iteration.

    Returns:
        _CurvatureTraversalDecision: Whether a surface solve is allowed, whether
        the trial exceeded the threshold, a short reason token and the far limit.
    """
    far_invalid_limit = float(curvature_threshold) * (1.0 + float(band_ratio))
    if not math.isfinite(float(max_curvature)):
        return _CurvatureTraversalDecision(
            allow_boozer_eval=False,
            over_threshold=True,
            reason="far_invalid_curvature",
            far_invalid_limit=far_invalid_limit,
        )
    tolerance = _CURVATURE_VIOLATION_REL_TOLERANCE * abs(float(curvature_threshold))
    if float(max_curvature) <= float(curvature_threshold) + tolerance:
        return _CurvatureTraversalDecision(
            allow_boozer_eval=True,
            over_threshold=False,
            reason="within_threshold",
            far_invalid_limit=far_invalid_limit,
        )
    if float(max_curvature) > far_invalid_limit:
        return _CurvatureTraversalDecision(
            allow_boozer_eval=False,
            over_threshold=True,
            reason="far_invalid_curvature",
            far_invalid_limit=far_invalid_limit,
        )
    if int(used_budget) >= int(eval_budget):
        return _CurvatureTraversalDecision(
            allow_boozer_eval=False,
            over_threshold=True,
            reason="curvature_traversal_budget_exhausted",
            far_invalid_limit=far_invalid_limit,
        )
    return _CurvatureTraversalDecision(
        allow_boozer_eval=True,
        over_threshold=True,
        reason="within_traversal_band",
        far_invalid_limit=far_invalid_limit,
    )


@dataclasses.dataclass(frozen=True)
class _HardwareSearchDecision:
    """Search action for one trial whose hardware rows are infeasible."""

    reject: bool
    warning_only: bool
    rejection_increment: float | None
    reason: str | None


def _is_adaptive_soft_phase(
    *,
    accepted_iterations: int,
    gate_scale: float,
    soft_iterations: int,
) -> bool:
    """Whether adaptive hardware mode is still in its warning-only phase."""
    if float(gate_scale) >= 1.0:
        return False
    if int(soft_iterations) <= 0:
        return True
    return int(accepted_iterations) < int(soft_iterations)


def _decide_hardware_search_action(
    mode: str,
    *,
    hardware_ok: bool,
    accepted_iterations: int,
    gate_scale: float,
    previous_objective: float,
    soft_iterations: int = _HARDWARE_SEARCH_SOFT_ITERATIONS,
) -> _HardwareSearchDecision:
    """Apply the hardware-search mode to one trial's hard-hardware status."""
    if hardware_ok:
        return _HardwareSearchDecision(False, False, None, None)
    if mode == "warn":
        return _HardwareSearchDecision(False, True, None, "warn_mode")
    if mode == "adaptive" and _is_adaptive_soft_phase(
        accepted_iterations=accepted_iterations,
        gate_scale=gate_scale,
        soft_iterations=soft_iterations,
    ):
        return _HardwareSearchDecision(False, True, None, "adaptive_soft_phase")
    return _HardwareSearchDecision(
        True,
        False,
        _hardware_rejection_increment(previous_objective),
        "hard_reject",
    )


def _sobolev_curve_mode_weights(
    dof_names: Sequence[str],
    *,
    alpha: float = _SOBOLEV_ALPHA,
    power: int = _SOBOLEV_POWER,
) -> np.ndarray:
    """Per-DOF Sobolev mode weights ``1 / (1 + alpha * k**power)`` for curve Fourier DOFs."""
    names = list(dof_names)
    weights = np.ones(len(names), dtype=np.float64)
    if not alpha:
        return weights
    if not math.isfinite(float(alpha)) or float(alpha) <= 0.0:
        raise ValueError(f"sobolev alpha must be finite and positive; got {alpha!r}")
    if isinstance(power, (bool, np.bool_)) or not isinstance(power, (int, np.integer)) or int(power) < 1:
        raise ValueError(f"sobolev power must be an integer >= 1; got {power!r}")
    power_value = int(power)
    for index, name in enumerate(names):
        suffix = str(name).rsplit(":", 1)[-1]
        for prefix in _CURVE_FOURIER_DOF_PREFIXES:
            if suffix.startswith(prefix):
                closing = suffix.index(")", len(prefix))
                mode = int(suffix[len(prefix) : closing])
                weights[index] = 1.0 / (1.0 + float(alpha) * mode**power_value)
                break
    return weights


@dataclasses.dataclass(frozen=True)
class _SingleStageDofScaling:
    """Millimetre-unit per-DOF scale and its displacement sensitivities.

    ``scale[i]`` is the change in DOF ``i`` corresponding to one scaled unit
    (one millimetre of first-order sampled centreline displacement), and
    ``displacement_per_dof_m[i]`` is ``max_t |d gamma(t) / dx_i|`` in metres.
    """

    scale: np.ndarray
    displacement_per_dof_m: np.ndarray
    sobolev_weight: np.ndarray
    geometric: np.ndarray
    sobolev_alpha: float
    sobolev_power: int

    def first_order_displacement_bound_mm(self, step: np.ndarray) -> float:
        """First-order bound ``sum_i |step_i| g_i`` in millimetres."""
        step_array = np.asarray(step, dtype=np.float64)
        return float(
            np.sum(np.abs(step_array) * self.displacement_per_dof_m)
            / _METRES_PER_MILLIMETRE
        )


def _centreline_displacement_sensitivity(
    coil_points_at: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
) -> np.ndarray:
    """Central-difference ``max_t |d gamma(t) / dx_i|`` (metres per DOF unit).

    Args:
        coil_points_at (Callable[[np.ndarray], np.ndarray]): Returns all coil
            centreline points shaped ``(n, 3)`` at the given DOF vector and
            leaves the live coils there.
        x (np.ndarray): DOF vector shaped ``(n_dof,)`` where sensitivity is measured.

    Returns:
        np.ndarray: Nonnegative sensitivity vector shaped ``(n_dof,)`` in m per
        DOF unit; the callable is left at ``x``.
    """
    x_array = np.asarray(x, dtype=np.float64)
    sensitivity = np.zeros(x_array.size, dtype=np.float64)
    for index in range(x_array.size):
        step = _SENSITIVITY_RELATIVE_STEP * max(1.0, abs(float(x_array[index])))
        forward = x_array.copy()
        backward = x_array.copy()
        forward[index] += step
        backward[index] -= step
        forward_points = np.asarray(coil_points_at(forward), dtype=np.float64)
        backward_points = np.asarray(coil_points_at(backward), dtype=np.float64)
        if forward_points.shape != backward_points.shape or forward_points.size == 0:
            raise ValueError("coil point samples must have identical nonempty shapes")
        delta = forward_points - backward_points
        norms = np.linalg.norm(delta, axis=-1)
        sensitivity[index] = float(np.max(norms)) / float(forward[index] - backward[index])
    coil_points_at(x_array)
    return sensitivity


def _build_single_stage_dof_scaling(
    dof_names: Sequence[str],
    x: np.ndarray,
    displacement_per_dof_m: np.ndarray,
    *,
    sobolev_alpha: float,
    sobolev_power: int,
) -> _SingleStageDofScaling:
    """Build the millimetre-unit DOF scale from centreline displacement sensitivities.

    Geometric DOFs share a displacement budget weighted by ``1/(1+alpha*k**power)``
    on curve Fourier modes; nongeometric DOFs (for example coil currents) scale by
    a fixed fraction of their seed magnitude.

    Args:
        dof_names (Sequence[str]): Names in optimizer order.
        x (np.ndarray): Seed DOF vector shaped ``(n_dof,)``.
        displacement_per_dof_m (np.ndarray): Nonnegative sensitivity shaped
            ``(n_dof,)`` in metres per DOF unit.
        sobolev_alpha (float): Finite nonnegative Sobolev weight coefficient.
        sobolev_power (int): Sobolev exponent >= 1.

    Returns:
        _SingleStageDofScaling: Read-only scale and provenance arrays.

    Raises:
        ValueError: If shapes disagree, no DOF is geometric, or a nongeometric
            DOF has zero seed magnitude.
    """
    names = list(dof_names)
    x_array = np.asarray(x, dtype=np.float64)
    sensitivity = np.asarray(displacement_per_dof_m, dtype=np.float64)
    if x_array.shape != (len(names),) or sensitivity.shape != (len(names),):
        raise ValueError("dof_names, x and displacement_per_dof_m must align")
    if not np.all(np.isfinite(sensitivity) & (sensitivity >= 0.0)):
        raise ValueError("displacement sensitivities must be finite and nonnegative")
    power = _int_value("sobolev_power", sobolev_power, 1, None)
    sobolev_weight = _sobolev_curve_mode_weights(
        names, alpha=float(sobolev_alpha), power=power
    )
    geometric = sensitivity > 0.0
    if not np.any(geometric):
        raise ValueError("no DOF moves a coil centreline; nothing to scale geometrically")
    nongeometric_seed = np.abs(x_array[~geometric])
    if np.any(nongeometric_seed == 0.0):
        zero_names = [
            name
            for name, is_geometric, value in zip(names, geometric, x_array)
            if not is_geometric and value == 0.0
        ]
        raise ValueError(
            "non-geometric DOFs are scaled by their seed magnitude, which is zero "
            f"for {zero_names}"
        )
    scale = np.empty(len(names), dtype=np.float64)
    budget = float(np.sum(sobolev_weight[geometric]))
    scale[geometric] = (
        sobolev_weight[geometric]
        * _METRES_PER_MILLIMETRE
        / (sensitivity[geometric] * budget)
    )
    scale[~geometric] = _NONGEOMETRIC_RELATIVE_SCALE * nongeometric_seed
    for array in (scale, sensitivity, sobolev_weight, geometric):
        array.setflags(write=False)
    return _SingleStageDofScaling(
        scale=scale,
        displacement_per_dof_m=sensitivity,
        sobolev_weight=sobolev_weight,
        geometric=geometric,
        sobolev_alpha=float(sobolev_alpha),
        sobolev_power=power,
    )


def _coil_points_at(problem: single_stage_objectives.SingleStageProblem, x: np.ndarray) -> np.ndarray:
    """Every coil's centreline points at DOFs ``x``; moves the live coils there."""
    problem.biot_savart.x = np.asarray(x, dtype=np.float64)
    return np.concatenate(
        [
            np.asarray(coil.curve.gamma(), dtype=np.float64).reshape((-1, 3))
            for coil in problem.coils
        ],
        axis=0,
    )


def _build_problem_dof_scaling(
    problem: single_stage_objectives.SingleStageProblem,
    x: np.ndarray,
) -> _SingleStageDofScaling:
    """Derive the DOF scaling at ``x`` and restore the caller's problem state."""
    snapshot = problem.snapshot()
    try:
        sensitivity = _centreline_displacement_sensitivity(
            lambda trial_x: _coil_points_at(problem, trial_x), x
        )
        return _build_single_stage_dof_scaling(
            problem.dof_names,
            x,
            sensitivity,
            sobolev_alpha=_SOBOLEV_ALPHA,
            sobolev_power=_SOBOLEV_POWER,
        )
    finally:
        problem.restore(snapshot)


def _banana_curves(
    problem: single_stage_objectives.SingleStageProblem,
    packet: handoff.ResumePacket,
) -> tuple[object, ...]:
    """The packet's banana coil curves in packet order."""
    groups = packet.coil_groups
    start, count = groups.banana
    return tuple(coil.curve for coil in problem.coils[start : start + count])


def _max_banana_curvature(
    problem: single_stage_objectives.SingleStageProblem,
    packet: handoff.ResumePacket,
) -> float:
    """Largest curvature over the packet's banana coil centrelines [1/m]."""
    curves = _banana_curves(problem, packet)
    if not curves:
        raise ValueError("the packet has no banana coils")
    maxima = [
        float(np.max(np.asarray(curve.kappa(), dtype=np.float64))) for curve in curves
    ]
    return max(maxima)


def _thresholds_at_current_state(
    problem: single_stage_objectives.SingleStageProblem,
) -> dict[str, float]:
    """Live row thresholds from the problem's most recent evaluation."""
    evaluation = problem.last_evaluation()
    if evaluation is None:
        raise ValueError("the problem has no evaluation to read thresholds from")
    return {str(name): float(value) for name, value in evaluation.thresholds.items()}


def _scales_from_thresholds(
    problem: single_stage_objectives.SingleStageProblem,
    thresholds: Mapping[str, float],
) -> dict[str, float]:
    """Row-name to ALM scale mapping resolved from ``thresholds`` at the current state."""
    row_names = tuple(problem.alm_row_names())
    resolved = constraint_table.resolve_rows("single_stage", row_names, thresholds)
    return {
        str(name): float(scale)
        for name, scale in zip(resolved.names, resolved.scales)
    }


def _row_dicts_from_arrays(
    row_names: Sequence[str],
    values: np.ndarray,
    hard_values: np.ndarray,
) -> tuple[dict[str, float], dict[str, float]]:
    """Convert aligned row arrays to mappings keyed by row name."""
    names = tuple(row_names)
    value_array = np.asarray(values, dtype=np.float64).reshape(-1)
    hard_array = np.asarray(hard_values, dtype=np.float64).reshape(-1)
    if value_array.size != len(names) or hard_array.size != len(names):
        raise ValueError("row arrays must align with row_names")
    return (
        {name: float(value) for name, value in zip(names, value_array)},
        {name: float(value) for name, value in zip(names, hard_array)},
    )


def _row_dicts_from_raw(
    raw: alm_adapter.RawEvaluation,
) -> tuple[dict[str, float], dict[str, float]]:
    """Convert one raw ALM evaluation's rows to value and hard-value mappings."""
    return _row_dicts_from_arrays(raw.row_names, raw.values, raw.hard_values)


def _validated_positive_mapping(
    name: str, value: object
) -> dict[str, float]:
    """Validate a mapping from row name to finite positive threshold/scale."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping; got {value!r}")
    result: dict[str, float] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"{name} row names must be non-empty strings; got {key!r}")
        result[key] = _positive_value(f"{name}[{key!r}]", item)
    return result


def _checked_mapping(name: str, value: object) -> Mapping[str, object]:
    """Validate a JSON object mapping with string keys."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping; got {type(value).__name__}")
    for key in value:
        if not isinstance(key, str):
            raise ValueError(f"{name} keys must be strings; got {key!r}")
    return value


def _packet_identity(packet: handoff.ResumePacket) -> dict[str, str]:
    """The four packet file sha256 values bound into the solver checkpoint."""
    return {
        "bs_sha256": packet.bs_sha256,
        "results_sha256": packet.results_sha256,
        "surface_sha256": packet.surface_sha256,
        "state_sha256": packet.state_sha256,
    }


def _device_spec_payload(device: constraint_table.DeviceSpec) -> dict[str, object]:
    """JSON payload of every DeviceSpec field for the resume-policy digest."""
    return {
        field.name: _jsonable(getattr(device, field.name))
        for field in dataclasses.fields(constraint_table.DeviceSpec)
    }


def _winding_freedom_payload(
    freedom: single_stage_objectives.WindingSurfaceFreedom,
) -> dict[str, object]:
    """JSON payload of the winding-surface freedom settings."""
    return {
        "mpol": int(freedom.mpol),
        "ntor": int(freedom.ntor),
        "r0": bool(freedom.r0),
        "minor": bool(freedom.minor),
    }


def _settings_policy_payload(
    settings: single_stage_objectives.SingleStageSettings,
) -> dict[str, object]:
    """Objective- and constraint-relevant settings fields for the policy digest."""
    return {
        "nphi": int(settings.nphi),
        "ntheta": int(settings.ntheta),
        "mpol": int(settings.mpol),
        "ntor": int(settings.ntor),
        "vol_target": float(settings.vol_target),
        "constraint_weight": float(settings.constraint_weight),
        "iota_target": None if settings.iota_target is None else float(settings.iota_target),
        "boozer_stage": str(settings.boozer_stage),
        "chord_newton_warmstart": bool(settings.chord_newton_warmstart),
        "weights": {
            name: float(settings.weights[name]) for name in sorted(settings.weights)
        },
        "thresholds": {
            name: float(settings.thresholds[name]) for name in sorted(settings.thresholds)
        },
        "curvature_p_norm": int(settings.curvature_p_norm),
        "lcfs_constraint_mode": str(settings.lcfs_constraint_mode),
        "winding_surface_free": _winding_freedom_payload(settings.winding_surface_free),
        "banana_surf_radius_m": float(settings.banana_surf_radius_m),
        "banana_surf_major_radius_m": float(settings.banana_surf_major_radius_m),
        "banana_current_max_A": float(settings.banana_current_max_A),
        "hold_banana_current": bool(settings.hold_banana_current),
        "smoothing": {
            name: float(settings.smoothing[name]) for name in sorted(settings.smoothing)
        },
        "vessel_keepout_clearance_m": float(settings.vessel_keepout_clearance_m),
        "allow_off_spec": bool(settings.allow_off_spec),
    }


def _keepout_policy_payload(
    config: keepout.KeepoutConfig,
    loaded: keepout.LoadedKeepout | None,
) -> dict[str, object] | None:
    """No-path JSON summary of keepout configuration and loaded export identity."""
    if config.backend == "none" and loaded is None:
        return None
    if loaded is None:
        return {
            "backend": str(config.backend),
            "clearance_policy": str(config.clearance_policy),
            "weight": float(config.weight),
            "vessel_weight": float(config.vessel_weight),
            "vessel_clearance_m": float(config.vessel_clearance_m),
        }
    payload = {
        "backend": str(loaded.backend),
        "groups": [str(label) for label in loaded.groups],
        "export_sha256": str(loaded.export_sha256),
        "glb_sha256": loaded.glb.sha256,
        "glb_verified": bool(loaded.glb.verified),
        "clearance_policy": str(loaded.clearance_policy),
        "required_clearance_m": (
            None
            if loaded.required_clearance_m is None
            else float(loaded.required_clearance_m)
        ),
        "group_margins_m": {
            str(label): float(loaded.group_margins_m[label])
            for label in sorted(loaded.group_margins_m)
        },
        "evidence_status": str(loaded.evidence_status),
        "agreement_export": loaded.agreement_export,
        "weight": float(config.weight),
        "vessel_weight": float(config.vessel_weight),
        "vessel_clearance_m": float(config.vessel_clearance_m),
    }
    if loaded.backend == "sdf":
        # A penalty checkpoint caches the objective of the accepted geometry.
        payload["sweep_quadrature"] = "overlapping_grids_v1"
    return payload


def _alm_controls_payload(controls: alm_adapter.AlmControls) -> dict[str, object]:
    """JSON payload of every ALM control that changes the optimization mathematics.

    ``maxiter`` is an iteration budget carried separately in the checkpoint's
    ``requested_maxiter``/``runtime_maxiter``/``remaining_maxiter`` fields and
    is intentionally excluded so a continuation may change the budget.
    """
    payload: dict[str, object] = {}
    for field in dataclasses.fields(alm_adapter.AlmControls):
        if field.name == "maxiter":
            continue
        value = getattr(controls, field.name)
        if isinstance(value, Mapping):
            payload[field.name] = {
                str(key): _jsonable(value[key]) for key in sorted(value)
            }
        else:
            payload[field.name] = _jsonable(value)
    return payload


def _resume_policy_payload(
    *,
    args: argparse.Namespace,
    settings: single_stage_objectives.SingleStageSettings,
    controls: alm_adapter.AlmControls,
    keepout_config: keepout.KeepoutConfig,
    loaded_keepout: keepout.LoadedKeepout | None,
    device: constraint_table.DeviceSpec,
    wout_convention: str,
    off_spec_reasons: Sequence[str],
) -> dict[str, object]:
    """Resume-policy payload covered by the checkpoint digest.

    The payload includes the constraint method, scale-rules digest, resolved
    settings (thresholds, weights, smoothing, winding freedom, geometry limits),
    keep-out export identity and effective margins, every DeviceSpec field,
    hardware-search and penalty-cap policy, and all ALM controls that affect the
    optimization mathematics. No file path is stored; input files contribute
    only through their digests and resolved values.

    Args:
        args (argparse.Namespace): Validated CLI namespace.
        settings (SingleStageSettings): Resolved single-stage settings.
        controls (AlmControls): Adapter-validated ALM controls.
        keepout_config (KeepoutConfig): Resolved keep-out configuration.
        loaded_keepout (LoadedKeepout | None): Loaded keep-out export, or None.
        device (DeviceSpec): Device limits.
        wout_convention (str): Lane of the run equilibrium.
        off_spec_reasons (Sequence[str]): Sorted off-spec trigger tokens.

    Returns:
        dict[str, object]: Canonical-JSON-compatible policy payload.
    """
    return {
        "constraint_method": str(args.constraint_method),
        "scale_rules_digest": constraint_table.scale_rules_digest("single_stage"),
        "wout_convention": str(wout_convention),
        "off_spec_reasons": [str(reason) for reason in off_spec_reasons],
        "hardware_search_mode": str(args.hardware_search_mode),
        "penalty_max_step_displacement_mm": float(
            args.penalty_max_step_displacement_mm
        ),
        "offgrid_flux_surface_max_bn_over_b": float(
            args.offgrid_flux_surface_max_bn_over_b
        ),
        "settings": _settings_policy_payload(settings),
        "keepout": _keepout_policy_payload(keepout_config, loaded_keepout),
        "device": _device_spec_payload(device),
        "alm_controls": _alm_controls_payload(controls),
    }


def _resume_policy_digest(payload: Mapping[str, object]) -> str:
    """sha256 of the canonical JSON resume-policy payload under its prefix.

    Args:
        payload (Mapping[str, object]): Resume-policy fields from
            :func:`_resume_policy_payload`.

    Returns:
        str: 64-character lowercase hexadecimal sha256 digest of the policy
        prefix plus sorted-key compact JSON (Python float ``repr``).
    """
    return hashlib.sha256(
        _RESUME_POLICY_DIGEST_PREFIX + _canonical_json_bytes(payload)
    ).hexdigest()


class _TraceWriter:
    """Append-only JSONL trace of objective evaluations with acceptance marking.

    Each line is appended and flushed immediately with a zero-based ``index``
    continuing across a resume. ALM acceptance can mark the matching earlier
    evaluation as accepted by atomically rewriting the trace from the retained
    lines; penalty acceptance is decided when the evaluation returns and never
    rewrites a line.

    Attributes:
        next_index (int): Index the next appended record will carry.
        lines (tuple[Mapping[str, object], ...]): All trace entries currently
            stored, including resumed history.
        has_complete_history (bool): Whether the file contains every line from
            index zero, which allows a full-file counter cross-check.
    """

    def __init__(
        self,
        path: Path,
        *,
        start_index: int,
        resume_existing: bool,
    ) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        existing: list[dict[str, object]] = []
        if self._path.is_file():
            for line_number, text in enumerate(
                self._path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                if not text.strip():
                    continue
                try:
                    entry = json.loads(text)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"evaluation_trace.jsonl line {line_number} is not valid JSON"
                    ) from error
                if not isinstance(entry, dict):
                    raise ValueError(
                        f"evaluation_trace.jsonl line {line_number} is not a JSON object"
                    )
                existing.append(entry)
        if resume_existing:
            checkpoint_index = int(start_index)
            if existing:
                origin = existing[0].get("index")
                if type(origin) is not int or origin < 0 or origin > checkpoint_index:
                    raise ValueError(
                        "evaluation_trace.jsonl line 1 carries invalid starting index "
                        f"{origin!r} for checkpoint index {checkpoint_index}"
                    )
                expected_count = checkpoint_index - origin
                if len(existing) < expected_count:
                    raise ValueError(
                        "trace_next_index exceeds the existing evaluation_trace.jsonl "
                        f"line count ({len(existing)} lines starting at {origin}, checkpoint index {checkpoint_index})"
                    )
                for position, entry in enumerate(existing[:expected_count]):
                    line_index = entry.get("index")
                    expected_index = origin + position
                    if type(line_index) is not int or line_index != expected_index:
                        raise ValueError(
                            "evaluation_trace.jsonl line "
                            f"{position + 1} carries index {line_index!r}; expected {expected_index}"
                        )
                if len(existing) > expected_count:
                    existing = existing[:expected_count]
                    self._write_jsonl_atomic(existing)
                self._origin_index = origin
            else:
                self._origin_index = checkpoint_index
            # An empty trace may resume from a checkpoint written into another
            # folder; indices continue from trace_next_index without old lines.
        else:
            existing = []
            self._origin_index = 0
        self._lines: list[dict[str, object]] = existing
        self._process_start_position = len(existing)
        self._has_complete_history = (
            self._origin_index == 0 and len(existing) == int(start_index)
        )
        self._next_index = int(start_index) if existing or resume_existing else 0
        if existing:
            last_index = existing[-1].get("index")
            if type(last_index) is not int or last_index + 1 != self._next_index:
                raise ValueError(
                    "evaluation_trace.jsonl does not end at trace_next_index - 1"
                )
        if not resume_existing and self._path.exists():
            self._path.write_text("", encoding="utf-8")
        if not self._path.exists():
            self._path.touch()

    @property
    def next_index(self) -> int:
        """Index the next appended trace line will carry."""
        return self._next_index

    @property
    def lines(self) -> tuple[Mapping[str, object], ...]:
        """Read-only view of all trace entries currently on disk."""
        return tuple(self._lines)

    @property
    def has_complete_history(self) -> bool:
        """Whether the trace file carries every evaluation since trace index zero."""
        return bool(self._has_complete_history)

    def process_lines(self) -> tuple[Mapping[str, object], ...]:
        """Trace entries appended by this process, excluding resumed history."""
        return tuple(self._lines[self._process_start_position :])

    def write_entry(
        self,
        *,
        accepted: bool,
        rejection_reason: str | None,
        surface_solve_success: bool | None,
        chord_hits: int,
        lbfgs_fallbacks: int,
        abort_reasons: Mapping[str, int],
    ) -> int:
        """Append and flush one evaluation trace record; return its index."""
        index = self._next_index
        record: dict[str, object] = {
            "index": int(index),
            "accepted": bool(accepted),
            "rejection_reason": rejection_reason,
            "surface_solve_success": surface_solve_success,
            "chord_hits": int(chord_hits),
            "lbfgs_fallbacks": int(lbfgs_fallbacks),
            "abort_reasons": {
                str(reason): int(count)
                for reason, count in sorted(abort_reasons.items())
                if int(count) != 0
            },
        }
        line = json.dumps(record, sort_keys=True, allow_nan=False, ensure_ascii=True)
        with self._path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line + "\n")
            handle.flush()
        self._lines.append(record)
        self._next_index += 1
        return index

    def mark_accepted(self, index: int) -> None:
        """Mark one previously written ALM evaluation line as accepted."""
        if not isinstance(index, int) or index < 0:
            raise ValueError(f"trace index must be a nonnegative int; got {index!r}")
        found = False
        for entry in self._lines:
            if entry.get("index") == index:
                entry["accepted"] = True
                found = True
                break
        if not found:
            raise ValueError(f"trace index {index} is not present in the trace")
        self._rewrite()

    def _write_jsonl_atomic(self, entries: Sequence[Mapping[str, object]]) -> None:
        """Atomically rewrite the trace file from ``entries``."""
        text = "".join(
            json.dumps(entry, sort_keys=True, allow_nan=False, ensure_ascii=True) + "\n"
            for entry in entries
        )
        descriptor, temporary_name = tempfile.mkstemp(
            dir=str(self._path.parent), prefix=f".{self._path.name}.", suffix=".tmp"
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self._path)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise

    def _rewrite(self) -> None:
        """Atomically rewrite the trace file from the in-memory line records."""
        self._write_jsonl_atomic(self._lines)

    def sums(self, entries: Sequence[Mapping[str, object]]) -> tuple[int, int, dict[str, int]]:
        """Sum chord deltas over ``entries``."""
        chord_hits = 0
        lbfgs_fallbacks = 0
        abort: dict[str, int] = {reason: 0 for reason in CHORD_NEWTON_ABORT_REASONS}
        for entry in entries:
            chord_hits += int(entry["chord_hits"])
            lbfgs_fallbacks += int(entry["lbfgs_fallbacks"])
            reasons = entry.get("abort_reasons", {})
            if not isinstance(reasons, Mapping):
                raise ValueError("trace abort_reasons must be a mapping")
            for reason, count in reasons.items():
                if reason not in abort:
                    raise ValueError(f"trace has unknown chord abort reason {reason!r}")
                abort[str(reason)] += int(count)
        return chord_hits, lbfgs_fallbacks, abort


def _stats_snapshot(boozer_surface: object) -> tuple[int, int, dict[str, int]]:
    """Snapshot the native chord-Newton counters of a Boozer surface."""
    stats = boozer_surface.chord_newton_stats
    return (
        int(stats.chord_hits),
        int(stats.lbfgs_fallbacks),
        {reason: int(stats.abort_reasons[reason]) for reason in CHORD_NEWTON_ABORT_REASONS},
    )


def _stats_delta(
    before: tuple[int, int, dict[str, int]],
    after: tuple[int, int, dict[str, int]],
) -> tuple[int, int, dict[str, int]]:
    """Difference of two native chord-Newton counter snapshots."""
    return (
        after[0] - before[0],
        after[1] - before[1],
        {
            reason: after[2][reason] - before[2][reason]
            for reason in CHORD_NEWTON_ABORT_REASONS
        },
    )


def _verify_trace_and_counters(
    *,
    trace: _TraceWriter,
    counters: Mapping[str, object],
    restored_counters: Mapping[str, object],
    boozer_surface: object,
    stats_start: tuple[int, int, dict[str, int]],
) -> None:
    """Cross-check per-evaluation trace deltas, counters and native chord statistics.

    The sums of this process's trace deltas must equal both the change in the
    native ``chord_newton_stats`` since the set-up baseline and the increase in
    the cumulative run counters. When the trace has complete history from index
    zero, the full trace sums must also equal the cumulative counters.

    Args:
        trace (_TraceWriter): Evaluation trace writer for this run.
        counters (Mapping[str, object]): Cumulative run counters.
        restored_counters (Mapping[str, object]): Counters restored at run start.
        boozer_surface (object): Live Boozer surface with chord-Newton stats.
        stats_start (tuple[int, int, dict[str, int]]): Native counter baseline
            captured after all set-up solves.

    Raises:
        RuntimeError: If any counter discrepancy is found.
    """
    process_entries = trace.process_lines()
    trace_hits, trace_fallbacks, trace_abort = trace.sums(process_entries)
    stats_end = _stats_snapshot(boozer_surface)
    delta_hits, delta_fallbacks, delta_abort = _stats_delta(stats_start, stats_end)
    if (
        trace_hits != delta_hits
        or trace_fallbacks != delta_fallbacks
        or trace_abort != delta_abort
    ):
        raise RuntimeError(
            "fast-path trace deltas disagree with native chord_newton_stats: "
            f"trace ({trace_hits}, {trace_fallbacks}, {trace_abort}) vs native "
            f"({delta_hits}, {delta_fallbacks}, {delta_abort})"
        )
    new_hits = int(counters["boozer_chord_hits"]) - int(restored_counters["boozer_chord_hits"])
    new_fallbacks = int(counters["boozer_lbfgs_fallbacks"]) - int(
        restored_counters["boozer_lbfgs_fallbacks"]
    )
    new_abort = {
        reason: int(counters["boozer_chord_abort_reasons"][reason])
        - int(restored_counters["boozer_chord_abort_reasons"][reason])
        for reason in CHORD_NEWTON_ABORT_REASONS
    }
    if (
        trace_hits != new_hits
        or trace_fallbacks != new_fallbacks
        or trace_abort != new_abort
    ):
        raise RuntimeError(
            "fast-path trace deltas disagree with the run counters: "
            f"trace ({trace_hits}, {trace_fallbacks}, {trace_abort}) vs counters "
            f"({new_hits}, {new_fallbacks}, {new_abort})"
        )
    if trace.has_complete_history:
        total_hits, total_fallbacks, total_abort = trace.sums(trace.lines)
        if (
            total_hits != int(counters["boozer_chord_hits"])
            or total_fallbacks != int(counters["boozer_lbfgs_fallbacks"])
            or total_abort != counters["boozer_chord_abort_reasons"]
        ):
            raise RuntimeError(
                "full evaluation trace does not sum to the cumulative run counters"
            )


@dataclasses.dataclass
class _BestFeasibleIncumbent:
    """Best hard-feasible accepted incumbent retained for artifact writing."""

    x: np.ndarray
    objective_J: float
    metric: float
    snapshot: object
    row_values: Mapping[str, float] | None
    hard_values: Mapping[str, float]
    checks: Mapping[str, bool]
    optional_checks: Mapping[str, bool]
    accepted_iteration: int


@dataclasses.dataclass(frozen=True)
class _AcceptedTrial:
    """Successful trial retained for exact L-BFGS-B acceptance matching."""

    x: np.ndarray
    snapshot: object
    J: float
    dJ: np.ndarray
    row_values: Mapping[str, float] | None
    hard_values: Mapping[str, float]
    thresholds: Mapping[str, float]
    raw: alm_adapter.RawEvaluation | None = None


@dataclasses.dataclass(frozen=True)
class _TrialOutcome:
    """One search-step trial outcome shared by the penalty and ALM paths."""

    x: np.ndarray
    accepted: bool
    rejection_reason: str | None
    report: single_stage_objectives.SurfaceSolveReport | None
    surface_solve_success: bool | None
    evaluation: single_stage_objectives.LastEvaluation | None
    raw: alm_adapter.RawEvaluation | None
    value: float
    grad: np.ndarray
    full_value: float
    full_grad: np.ndarray
    row_values: Mapping[str, float] | None
    hard_values: Mapping[str, float] | None
    thresholds: Mapping[str, float]
    snapshot: object | None
    trace_index: int


@dataclasses.dataclass(frozen=True)
class _AlmPoint:
    """One ALM evaluation kept for acceptance and checkpoint bookkeeping."""

    x: np.ndarray
    raw: alm_adapter.RawEvaluation
    report: single_stage_objectives.SurfaceSolveReport | None
    snapshot: object
    full_value: float
    full_grad: np.ndarray
    row_values: Mapping[str, float]
    hard_values: Mapping[str, float]
    thresholds: Mapping[str, float]
    trace_index: int


class _SearchStep:
    """Penalty-mode search policy around one single-stage problem.

    Accepted state lives only in fields changed by ``accept_callback``; trial
    state lives in separate fields. A rejected or failed trial returns an
    elevated value with the accepted gradient and restores the accepted
    snapshot, so the L-BFGS-B curvature approximation is never corrupted by a
    rejected point.

    The search exposes ``dof_names`` and ``term_values()`` so the module-level
    ``minimize`` interception seam can identify the problem from the bound
    method's ``__self__``.
    """

    def __init__(
        self,
        *,
        problem: single_stage_objectives.SingleStageProblem,
        packet: handoff.ResumePacket,
        settings: single_stage_objectives.SingleStageSettings,
        args: argparse.Namespace,
        counters: dict[str, object],
        trace: _TraceWriter,
        accepted_x: np.ndarray,
        accepted_snapshot: object,
        accepted_J: float,
        accepted_dJ: np.ndarray,
        on_accepted: Callable[..., None],
        active_step_norm_limit: float | None = None,
    ) -> None:
        self.problem = problem
        self.packet = packet
        self.settings = settings
        self.args = args
        self._is_alm = str(args.constraint_method) == "alm"
        self._last_successful_raw: alm_adapter.RawEvaluation | None = None
        self.counters = counters
        self.trace = trace
        self.accepted_x = np.array(accepted_x, dtype=np.float64, copy=True)
        self.accepted_snapshot = accepted_snapshot
        self.accepted_J = float(accepted_J)
        self.accepted_dJ = np.array(accepted_dJ, dtype=np.float64, copy=True)
        self.accepted_iterations = int(counters["accepted_iterations"])
        self._on_accepted = on_accepted
        self._active_step_norm_limit = (
            None if active_step_norm_limit is None else _positive_value(
                "active_step_norm_limit", active_step_norm_limit
            )
        )
        self._last_successful_trial: _AcceptedTrial | None = None
        self._last_trial_x: np.ndarray | None = None
        self._last_trial_success = False
        self._curvature_overcap_budget_used = 0
        self._step_cap_chunks: list[dict[str, object]] = []

    @property
    def dof_names(self) -> tuple[str, ...]:
        """Free DOF names in optimizer order, delegated to the problem."""
        return tuple(self.problem.dof_names)

    def term_values(self) -> Mapping[str, float]:
        """Weighted penalty term values at the last evaluated trial."""
        return self.problem.term_values()

    def _record_trace(
        self,
        *,
        accepted: bool,
        rejection_reason: str | None,
        surface_solve_success: bool | None,
        report: single_stage_objectives.SurfaceSolveReport | None,
    ) -> int:
        """Record one evaluation's chord deltas in counters and the trace."""
        chord_hits, lbfgs_fallbacks, abort = _record_chord_counters(
            self.counters, report
        )
        return self.trace.write_entry(
            accepted=accepted,
            rejection_reason=rejection_reason,
            surface_solve_success=surface_solve_success,
            chord_hits=chord_hits,
            lbfgs_fallbacks=lbfgs_fallbacks,
            abort_reasons=abort,
        )

    def _rejection_barrier_factor(self, *, sloped: bool, trial_x: np.ndarray) -> float:
        """Return the dimensionless multiplier on ``max(|J|, 1)`` for a rejected trial."""
        if not sloped:
            return 1.0
        reference = max(float(self._active_step_norm_limit or 0.0), _REJECTION_BARRIER_FLOOR)
        excursion = float(np.linalg.norm(trial_x - self.accepted_x))
        return float(1.0 + excursion / reference)

    def _rejection_value(self, *, sloped: bool, trial_x: np.ndarray) -> tuple[float, np.ndarray]:
        """Return ``(value, gradient)`` for a rejected trial."""
        increment = _hardware_rejection_increment(self.accepted_J) * self._rejection_barrier_factor(
            sloped=sloped, trial_x=trial_x
        )
        return float(self.accepted_J + increment), self.accepted_dJ.copy()

    def _rejection_thresholds(self) -> dict[str, float]:
        """Thresholds to report on an unevaluated rejection."""
        if self._last_successful_raw is not None:
            return {
                str(name): float(value)
                for name, value in self._last_successful_raw.thresholds.items()
            }
        evaluation = self.problem.last_evaluation()
        if evaluation is not None:
            return {
                str(name): float(value)
                for name, value in evaluation.thresholds.items()
            }
        return {
            str(name): float(value)
            for name, value in self.settings.thresholds.items()
        }

    def _rejected_alm_raw(
        self,
        reason: str,
        *,
        fallback: alm_adapter.RawEvaluation | None,
    ) -> alm_adapter.RawEvaluation:
        """A rejected RawEvaluation carrying the donor's fallback row fields."""
        if fallback is not None:
            diagnostics = dict(fallback.diagnostics)
            diagnostics["rejected_reason"] = reason
            return dataclasses.replace(
                fallback, rejected=True, diagnostics=diagnostics
            )
        n = len(self.dof_names)
        m = len(self.problem.alm_row_names())
        return alm_adapter.RawEvaluation(
            base_value=float("nan"),
            base_grad=np.full(n, float("nan")),
            row_names=self.problem.alm_row_names(),
            values=np.full(m, float("nan")),
            grads=np.full((m, n), float("nan")),
            hard_values=np.full(m, float("nan")),
            dual_update_values=np.full(m, float("nan")),
            thresholds=self._rejection_thresholds(),
            rejected=True,
            diagnostics={"rejected_reason": reason},
        )

    def _record_rejection(
        self,
        *,
        trial_x: np.ndarray,
        reason: str,
        post_solve: bool,
        counter_name: str | None,
        report: single_stage_objectives.SurfaceSolveReport | None,
        raw: alm_adapter.RawEvaluation | None = None,
        evaluation: single_stage_objectives.LastEvaluation | None = None,
    ) -> _TrialOutcome:
        """Count, trace, restore and package one rejected trial."""
        if post_solve:
            if counter_name is not None:
                _increment_counter(self.counters, counter_name)
            surface_success = (
                None if report is None else _surface_solve_ok(report)
            )
        else:
            surface_success = None
            if counter_name is not None:
                _increment_counter(self.counters, counter_name)
        _increment_counter(self.counters, "invalid_state_rejects_total")
        self._last_trial_x = trial_x.copy()
        self._last_trial_success = False
        value, gradient = self._rejection_value(
            sloped=post_solve, trial_x=trial_x
        )
        trace_index = self._record_trace(
            accepted=False,
            rejection_reason=reason,
            surface_solve_success=surface_success,
            report=report if post_solve else None,
        )
        thresholds = self._rejection_thresholds()
        if self._is_alm:
            barrier_factor = (
                None
                if reason == "nonfinite_evaluation"
                else self._rejection_barrier_factor(sloped=post_solve, trial_x=trial_x)
            )
            if raw is None:
                raw = self._rejected_alm_raw(
                    reason, fallback=self._last_successful_raw
                )
            diagnostics = dict(raw.diagnostics)
            diagnostics["rejected_reason"] = reason
            raw = dataclasses.replace(
                raw,
                rejected=True,
                diagnostics=diagnostics,
                rejection_barrier_factor=barrier_factor,
            )
            thresholds = {
                str(name): float(value)
                for name, value in raw.thresholds.items()
            }
        elif evaluation is not None:
            thresholds = {
                str(name): float(value)
                for name, value in evaluation.thresholds.items()
            }
        if evaluation is None:
            full_value = float("nan")
            full_grad = np.full(len(self.dof_names), float("nan"))
        else:
            full_value = float(evaluation.value)
            full_grad = np.asarray(evaluation.grad, dtype=np.float64).copy()
        return _TrialOutcome(
            x=trial_x.copy(),
            accepted=False,
            rejection_reason=reason,
            report=report,
            surface_solve_success=surface_success,
            evaluation=evaluation,
            raw=raw,
            value=float(value),
            grad=np.asarray(gradient, dtype=np.float64).copy(),
            full_value=full_value,
            full_grad=full_grad,
            row_values=None,
            hard_values=None,
            thresholds=thresholds,
            snapshot=None,
            trace_index=trace_index,
        )

    def _max_curvature_without_solve(self, trial_x: np.ndarray) -> float:
        """Compute the packet banana curves' max curvature at ``trial_x`` without a solve."""
        snapshot = (
            self.accepted_snapshot
            if self.accepted_snapshot is not None
            else self.problem.snapshot()
        )
        try:
            self.problem.biot_savart.x = np.asarray(trial_x, dtype=np.float64)
            return _max_banana_curvature(self.problem, self.packet)
        finally:
            self.problem.restore(snapshot)

    def _evaluate_trial(self, x: np.ndarray) -> _TrialOutcome:
        """Run one trial through the shared search-step policy."""
        trial_x = _checked_dof_vector("x", x, len(self.dof_names))
        accepted = False
        try:
            if self.accepted_snapshot is not None:
                self.problem.restore(self.accepted_snapshot)
            step_norm = float(np.linalg.norm(trial_x - self.accepted_x))
            if (
                self._active_step_norm_limit is not None
                and step_norm > float(self._active_step_norm_limit) + _STEP_NORM_EPSILON
            ):
                return self._record_rejection(
                    trial_x=trial_x,
                    reason="step_norm_limit",
                    post_solve=False,
                    counter_name="step_norm_rejects",
                    report=None,
                )

            if (
                _CURVATURE_TRAVERSAL_BAND_RATIO > 0.0
                or _CURVATURE_TRAVERSAL_EVAL_BUDGET > 0
            ):
                max_curvature = self._max_curvature_without_solve(trial_x)
                curvature_threshold = float(self.settings.thresholds["max_curvature"])
                decision = _decide_curvature_traversal(
                    max_curvature=max_curvature,
                    curvature_threshold=curvature_threshold,
                    band_ratio=float(_CURVATURE_TRAVERSAL_BAND_RATIO),
                    eval_budget=int(_CURVATURE_TRAVERSAL_EVAL_BUDGET),
                    used_budget=self._curvature_overcap_budget_used,
                )
                if not decision.allow_boozer_eval:
                    return self._record_rejection(
                        trial_x=trial_x,
                        reason="curvature_precheck",
                        post_solve=False,
                        counter_name="curvature_precheck_rejects",
                        report=None,
                    )
                if decision.over_threshold:
                    _increment_counter(
                        self.counters, "curvature_overcap_boozer_evals"
                    )
                    self._curvature_overcap_budget_used += 1

            accepted_x = self.accepted_x

            def reject_solved(candidate: np.ndarray) -> str | None:
                step = float(np.linalg.norm(candidate - accepted_x))
                if step > _RUNAWAY_TRIAL_STEP_NORM:
                    return "runaway_trial_step"
                return None

            raw: alm_adapter.RawEvaluation | None = None
            if self._is_alm:
                raw = self.problem.evaluate_alm_raw(
                    trial_x, reject_solved=reject_solved
                )
                evaluation = self.problem.last_evaluation()
                if evaluation is None:
                    raise RuntimeError(
                        "the problem did not record its last evaluation"
                    )
                report = evaluation.report
                rejection_reason = evaluation.rejection_reason
                if rejection_reason is not None:
                    _record_surface_attempt(
                        self.counters, success=_surface_solve_ok(report)
                    )
                    return self._record_rejection(
                        trial_x=trial_x,
                        reason=str(rejection_reason),
                        post_solve=True,
                        counter_name=None,
                        report=report,
                        raw=raw,
                        evaluation=evaluation,
                    )
                if not _surface_solve_ok(report):
                    _record_surface_attempt(self.counters, success=False)
                    return self._record_rejection(
                        trial_x=trial_x,
                        reason="surface_solve",
                        post_solve=True,
                        counter_name="surface_solve_rejects",
                        report=report,
                        raw=raw,
                        evaluation=evaluation,
                    )
                if raw.rejected:
                    _record_surface_attempt(self.counters, success=True)
                    return self._record_rejection(
                        trial_x=trial_x,
                        reason="nonfinite_evaluation",
                        post_solve=True,
                        counter_name="nonfinite_evaluation_rejects",
                        report=report,
                        raw=raw,
                        evaluation=evaluation,
                    )
                _record_surface_attempt(self.counters, success=True)
                row_values, hard_map = _row_dicts_from_raw(raw)
                thresholds = {
                    str(name): float(value)
                    for name, value in raw.thresholds.items()
                }
            else:
                J, dJ = self.problem.value_and_grad(
                    trial_x,
                    reject_solved=reject_solved,
                    with_hard_rows=True,
                )
                evaluation = self.problem.last_evaluation()
                if evaluation is None:
                    raise RuntimeError(
                        "the problem did not record its last evaluation"
                    )
                report = evaluation.report
                rejection_reason = evaluation.rejection_reason
                if rejection_reason is not None:
                    _record_surface_attempt(
                        self.counters, success=_surface_solve_ok(report)
                    )
                    return self._record_rejection(
                        trial_x=trial_x,
                        reason=str(rejection_reason),
                        post_solve=True,
                        counter_name=None,
                        report=report,
                        evaluation=evaluation,
                    )
                solve_ok = _surface_solve_ok(report)
                _record_surface_attempt(self.counters, success=solve_ok)
                if not solve_ok:
                    return self._record_rejection(
                        trial_x=trial_x,
                        reason="surface_solve",
                        post_solve=True,
                        counter_name="surface_solve_rejects",
                        report=report,
                        evaluation=evaluation,
                    )
                if evaluation.hard_row_values is None:
                    raise RuntimeError(
                        "penalty evaluation did not return hard row values"
                    )
                thresholds = {
                    str(name): float(value)
                    for name, value in evaluation.thresholds.items()
                }
                hard_map = {
                    str(name): float(value)
                    for name, value in evaluation.hard_row_values.items()
                }
                if (
                    not math.isfinite(float(J))
                    or not np.all(np.isfinite(np.asarray(dJ, dtype=np.float64)))
                    or any(not math.isfinite(value) for value in thresholds.values())
                    or any(not math.isfinite(value) for value in hard_map.values())
                ):
                    return self._record_rejection(
                        trial_x=trial_x,
                        reason="nonfinite_evaluation",
                        post_solve=True,
                        counter_name="nonfinite_evaluation_rejects",
                        report=report,
                        evaluation=evaluation,
                    )
                row_values = None

            if self._is_alm:
                hardware_ok = _alm_search_hardware_ok(
                    hard_map, thresholds, self.problem.alm_row_names()
                )
            else:
                _checks, _optional, hardware_ok = _hard_row_checks(hard_map)
            action = _decide_hardware_search_action(
                str(self.args.hardware_search_mode),
                hardware_ok=hardware_ok,
                accepted_iterations=int(self.counters["accepted_iterations"]),
                gate_scale=_POSITIVE_SCALE_SINGLE_SURFACE,
                previous_objective=self.accepted_J,
            )
            if action.reject:
                rejected_raw = raw
                if self._is_alm and raw is not None:
                    diagnostics = dict(raw.diagnostics)
                    diagnostics["rejected_reason"] = "hardware"
                    rejected_raw = dataclasses.replace(
                        raw, rejected=True, diagnostics=diagnostics
                    )
                return self._record_rejection(
                    trial_x=trial_x,
                    reason="hardware",
                    post_solve=True,
                    counter_name="hardware_rejects",
                    report=report,
                    raw=rejected_raw,
                    evaluation=evaluation,
                )
            if action.warning_only:
                print(
                    "Hardware constraints violated (warning only, "
                    f"mode={action.reason}); accepting trial",
                    flush=True,
                )

            snapshot = self.problem.snapshot()
            trace_index = self._record_trace(
                accepted=not self._is_alm,
                rejection_reason=None,
                surface_solve_success=True,
                report=report,
            )
            if self._is_alm and raw is not None:
                self._last_successful_raw = raw
            full_value = float(evaluation.value)
            full_grad = np.asarray(
                evaluation.grad, dtype=np.float64
            ).copy()
            accepted = True
            return _TrialOutcome(
                x=trial_x.copy(),
                accepted=True,
                rejection_reason=None,
                report=report,
                surface_solve_success=True,
                evaluation=evaluation,
                raw=raw,
                value=full_value,
                grad=full_grad.copy(),
                full_value=full_value,
                full_grad=full_grad,
                row_values=row_values,
                hard_values=dict(hard_map),
                thresholds=dict(thresholds),
                snapshot=snapshot,
                trace_index=trace_index,
            )
        finally:
            if not accepted and self.accepted_snapshot is not None:
                self.problem.restore(self.accepted_snapshot)

    def _bookkeep_outcome(self, outcome: _TrialOutcome) -> None:
        """Record the trial's last-state flags and successful trial."""
        self._last_trial_x = outcome.x.copy()
        self._last_trial_success = bool(outcome.accepted)
        if outcome.accepted:
            if outcome.hard_values is None:
                raise RuntimeError("accepted trial has no hard row values")
            self._last_successful_trial = _AcceptedTrial(
                x=outcome.x.copy(),
                snapshot=outcome.snapshot,
                J=float(outcome.value),
                dJ=np.asarray(outcome.grad, dtype=np.float64).copy(),
                row_values=outcome.row_values,
                hard_values=dict(outcome.hard_values),
                thresholds=dict(outcome.thresholds),
                raw=outcome.raw,
            )

    def value_and_grad(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        """Penalty objective and gradient for one trial with rejection policy.

        The shared trial evaluation applies the active step-norm gate when
        configured, the cheap curvature precheck when enabled, restores the accepted state
        before the surface solve, applies the runaway-step guard before any
        term is scored, and applies the hard-hardware decision. Every rejection
        returns ``(accepted_J + increment, accepted_dJ)``; only a successful
        scorable trial returns its own objective and gradient.

        Args:
            x (np.ndarray): Trial DOF vector shaped ``(n_dof,)``.

        Returns:
            tuple[float, np.ndarray]: Objective value and gradient shaped
            ``(n_dof,)``.
        """
        outcome = self._evaluate_trial(x)
        self._bookkeep_outcome(outcome)
        return float(outcome.value), outcome.grad.copy()

    def evaluate_alm_outcome(self, x: np.ndarray) -> _TrialOutcome:
        """Run one ALM trial through the shared search-step policy."""
        if not self._is_alm:
            raise RuntimeError("ALM evaluation requires constraint_method 'alm'")
        outcome = self._evaluate_trial(x)
        self._bookkeep_outcome(outcome)
        if outcome.raw is None:
            raise RuntimeError("ALM trial outcome lacks a RawEvaluation")
        return outcome

    def evaluate_alm(self, x: np.ndarray) -> alm_adapter.RawEvaluation:
        """Raw ALM evaluation for one trial through the shared search step."""
        return self.evaluate_alm_outcome(x).raw

    def adopt_accepted_state(
        self,
        *,
        x: np.ndarray,
        snapshot: object,
        J: float,
        dJ: np.ndarray,
    ) -> None:
        """Synchronize the search accepted state after an ALM acceptance."""
        self.accepted_x = np.array(x, dtype=np.float64, copy=True)
        self.accepted_snapshot = snapshot
        self.accepted_J = float(J)
        self.accepted_dJ = np.array(dJ, dtype=np.float64, copy=True)
        self.accepted_iterations = int(self.counters["accepted_iterations"])
        self._curvature_overcap_budget_used = 0

    def accept_callback(self, xk: np.ndarray) -> None:
        """L-BFGS-B callback promoting the exact last successful trial to accepted.

        ``xk`` must match the last successful trial's DOF vector bit for bit;
        otherwise the optimizer has committed a rejected candidate, so the
        counters are incremented, the accepted state is restored, and an
        explicit failure is raised. A callback before any successful trial
        cannot promote a rejected point and is counted as an invalid accept.

        Args:
            xk (np.ndarray): Accepted iterate supplied by the optimizer callback.

        Raises:
            StopIteration: If ``xk`` differs from the last successful trial
                or no successful trial exists yet, which SciPy turns into
                optimizer status 99.
        """
        x_array = _checked_dof_vector("xk", xk, len(self.dof_names))
        trial = self._last_successful_trial
        if trial is None:
            _increment_counter(self.counters, "optimizer_invalid_accepts_total")
            _increment_counter(self.counters, "invalid_state_rejects_total")
            self._last_trial_success = False
            self.problem.restore(self.accepted_snapshot)
            raise StopIteration(
                "optimizer accepted a candidate before any successful trial"
            )
        if x_array.tobytes() != trial.x.tobytes():
            _increment_counter(self.counters, "optimizer_invalid_accepts_total")
            _increment_counter(self.counters, "invalid_state_rejects_total")
            self._last_trial_success = False
            self.problem.restore(self.accepted_snapshot)
            raise StopIteration(
                "optimizer accepted a candidate that was not the last successful trial"
            )
        self.problem.restore(trial.snapshot)
        self.accepted_x = trial.x.copy()
        self.accepted_snapshot = self.problem.snapshot()
        self.accepted_J = float(trial.J)
        self.accepted_dJ = trial.dJ.copy()
        self.accepted_iterations = int(self.counters["accepted_iterations"]) + 1
        self.counters["accepted_iterations"] = self.accepted_iterations
        self._curvature_overcap_budget_used = 0
        self._on_accepted(
            x=self.accepted_x.copy(),
            J=self.accepted_J,
            dJ=self.accepted_dJ.copy(),
            snapshot=self.accepted_snapshot,
            row_values=(
                None
                if trial.row_values is None
                else dict(trial.row_values)
            ),
            hard_values=dict(trial.hard_values),
            thresholds=dict(trial.thresholds),
            metric=self.accepted_J,
        )


@dataclasses.dataclass(frozen=True)
class _PenaltyMinimizeResult:
    """Minimal scipy-like result returned by the capped penalty driver."""

    x: np.ndarray
    fun: float
    nit: int
    success: bool
    status: int | None
    message: str


def _penalty_options(args: argparse.Namespace, maxiter: int) -> dict[str, object]:
    """L-BFGS-B options shared by the capped and uncapped penalty paths."""
    return {
        "maxiter": int(maxiter),
        "maxcor": int(args.maxcor),
        "ftol": float(args.ftol),
        "gtol": float(args.gtol),
    }


def _run_capped_penalty_minimize(
    *,
    search: _SearchStep,
    x0: np.ndarray,
    maxiter: int,
    radius_mm: float,
    scaling: _SingleStageDofScaling,
    callback: Callable[[np.ndarray], None],
    options: Mapping[str, object],
) -> _PenaltyMinimizeResult:
    """Chunked L-BFGS-B in a raw-coordinate box re-centred after every chunk.

    Each chunk starts at the latest accepted raw DOF vector and runs at most one
    L-BFGS-B iteration inside the box ``centre - radius_mm * scale <= x <=
    centre + radius_mm * scale`` intersected with the device limits.
    The module-level ``minimize`` seam receives
    the search's bound ``value_and_grad`` method directly, so the caller's
    callback sees raw iterates and its ``__self__`` exposes ``dof_names`` and
    ``term_values()``.

    Args:
        search (_SearchStep): Search policy with accepted state and snapshot.
        x0 (np.ndarray): Initial raw DOF vector shaped ``(n_dof,)``.
        maxiter (int): Total L-BFGS-B iteration budget across chunks.
        radius_mm (float): First-order centreline displacement radius in mm.
        scaling (_SingleStageDofScaling): Millimetre-unit per-DOF scale.
        callback (Callable[[np.ndarray], None]): Acceptance callback for each chunk.
        options (Mapping[str, object]): Base L-BFGS-B options.

    Returns:
        _PenaltyMinimizeResult: Accumulated iteration result in raw coordinates.
    """
    scale = np.asarray(scaling.scale, dtype=np.float64)
    radius = float(radius_mm)
    if not math.isfinite(radius) or radius <= 0.0:
        raise ValueError(f"step-cap radius must be finite and positive; got {radius_mm!r}")
    remaining = int(maxiter)
    total_iterations = 0
    chunks: list[dict[str, object]] = []
    last_result: object | None = None
    centre = np.asarray(x0, dtype=np.float64).copy()
    while True:
        search.problem.restore(search.accepted_snapshot)
        lower = centre - radius * scale
        upper = centre + radius * scale
        chunk_options = dict(options)
        chunk_options["maxiter"] = min(
            remaining, _PENALTY_STEP_CAP_CHUNK_MAXITER
        )
        result = minimize(
            search.value_and_grad,
            centre,
            jac=True,
            method="L-BFGS-B",
            bounds=search.problem.optimizer_bounds((lower, upper)),
            callback=callback,
            options=chunk_options,
        )
        last_result = result
        chunk_iterations = int(getattr(result, "nit", 0))
        total_iterations += chunk_iterations
        remaining -= chunk_iterations
        end = np.asarray(getattr(result, "x", centre), dtype=np.float64)
        # Recentring can relax a displacement limit, never a device limit.
        on_box_face = bool(np.any((end <= lower) | (end >= upper)))
        displacement_mm = scaling.first_order_displacement_bound_mm(end - centre)
        chunk = {
            "iterations": chunk_iterations,
            "status": getattr(result, "status", None),
            "success": bool(getattr(result, "success", False)),
            "first_order_displacement_mm": float(displacement_mm),
            "on_box_face": on_box_face,
        }
        chunks.append(chunk)
        status = getattr(result, "status", None)
        if (
            remaining <= 0
            or chunk_iterations == 0
            or status == 99
            or (bool(getattr(result, "success", False)) and not on_box_face)
        ):
            break
        centre = end.copy()
    final_result = last_result
    # The accepted state is the only live state after the capped solve; record
    # its raw coordinates in the result object.
    raw_x = np.asarray(search.accepted_x, dtype=np.float64).copy()
    message = str(getattr(final_result, "message", "displacement_capped_penalty"))
    status = getattr(final_result, "status", None)
    result = _PenaltyMinimizeResult(
        x=raw_x,
        fun=float(search.accepted_J),
        nit=int(total_iterations),
        success=bool(getattr(final_result, "success", False)),
        status=None if status is None else int(status),
        message=message,
    )
    search._step_cap_chunks = chunks
    return result


def _run_penalty_minimize(
    *,
    search: _SearchStep,
    x0: np.ndarray,
    maxiter: int,
    args: argparse.Namespace,
    scaling: _SingleStageDofScaling | None,
    callback: Callable[[np.ndarray], None],
) -> object:
    """Run the penalty optimizer, using the module-level ``minimize`` seam."""
    options = _penalty_options(args, maxiter)
    if scaling is None:
        return minimize(
            search.value_and_grad,
            x0,
            jac=True,
            method="L-BFGS-B",
            bounds=search.problem.optimizer_bounds(),
            callback=callback,
            options=options,
        )
    return _run_capped_penalty_minimize(
        search=search,
        x0=x0,
        maxiter=maxiter,
        radius_mm=float(args.penalty_max_step_displacement_mm),
        scaling=scaling,
        callback=callback,
        options=options,
    )


def _build_parser_core() -> argparse.ArgumentParser:
    """Create the CLI parser with all single-stage flags and defaults."""
    parser = argparse.ArgumentParser(
        prog="run_single_stage.py",
        description="Single-stage coil-clearance optimization driver",
    )
    parser.add_argument(
        "--device-spec",
        type=Path,
        default=None,
        metavar="PATH",
        help="JSON file holding the device limits (constraint_table.DeviceSpec)",
    )
    parser.add_argument(
        "--equilibrium-path",
        type=Path,
        required=True,
        metavar="PATH",
        help="VMEC wout netCDF equilibrium whose convention is classified",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=_DEFAULT_OUTPUT_ROOT,
        metavar="PATH",
        help="output folder for traces, checkpoints, packets and results.json",
    )
    parser.add_argument(
        "--resume-bs-path",
        type=Path,
        required=True,
        metavar="PATH",
        help="resume packet biot_savart_opt.json",
    )
    parser.add_argument(
        "--resume-surface-path",
        type=Path,
        required=True,
        metavar="PATH",
        help="resume packet Boozer surface JSON with its state sidecar sibling",
    )
    parser.add_argument(
        "--resume-solver-checkpoint",
        type=Path,
        default=None,
        metavar="PATH",
        help="solver_state_checkpoint.json written by this driver",
    )
    parser.add_argument(
        "--resume-solver-continuation-maxiter",
        type=int,
        default=None,
        metavar="N",
        help="accepted-iteration budget for this resumed process (>= 1)",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=0,
        metavar="N",
        help="save checkpoint_<accepted_iterations> every N accepted iterations (0 off)",
    )
    parser.add_argument(
        "--init-only",
        action="store_true",
        default=False,
        help="evaluate once at the packet state and write results.json only",
    )
    parser.add_argument(
        "--allow-off-spec",
        action="store_true",
        default=False,
        help="allow a documented off-spec condition and record it in results.json",
    )
    parser.add_argument("--nphi", type=int, default=255, help="toroidal quadrature count")
    parser.add_argument("--ntheta", type=int, default=64, help="poloidal quadrature count")
    parser.add_argument("--mpol", type=int, default=8, help="poloidal Fourier modes")
    parser.add_argument("--ntor", type=int, default=6, help="toroidal Fourier modes")
    parser.add_argument(
        "--vol-target",
        type=float,
        default=None,
        metavar="M3",
        help="plasma volume target in cubic metres (default: DeviceSpec volume_target_m3)",
    )
    parser.add_argument(
        "--constraint-weight",
        type=float,
        default=1.0,
        help="Boozer volume-label constraint weight",
    )
    parser.add_argument(
        "--iota-target",
        type=float,
        default=None,
        help="target rotational transform; default: the resume packet's iota",
    )
    parser.add_argument(
        "--boozer-stage",
        choices=("initial", "final"),
        default="initial",
        help="least-squares residual stage (initial or refined final)",
    )
    parser.add_argument(
        "--boozer-chord-newton-warmstart",
        action="store_true",
        default=False,
        help="enable the Chord-Newton warm start on least-squares Boozer re-solves",
    )
    parser.add_argument(
        "--offgrid-flux-surface-max-bn-over-b",
        type=float,
        default=1.0e-2,
        metavar="RATIO",
        help="maximum allowed 4x off-grid max |B.n| / |B| gate value",
    )
    parser.add_argument(
        "--banana-surf-radius",
        type=float,
        default=None,
        metavar="M",
        help="banana winding surface radius in metres (must equal the packet value)",
    )
    parser.add_argument(
        "--banana-surf-major-radius",
        type=float,
        default=None,
        metavar="M",
        help="banana winding surface major radius in metres (default: DeviceSpec winding radius)",
    )
    parser.add_argument(
        "--winding-surface-free-mpol",
        type=int,
        default=0,
        help="free winding-surface shape modes with poloidal index <= this value",
    )
    parser.add_argument(
        "--winding-surface-free-ntor",
        type=int,
        default=0,
        help="free winding-surface shape modes with |toroidal index| <= this value",
    )
    parser.add_argument(
        "--winding-surface-free-r0",
        action="store_true",
        default=False,
        help="free the winding-surface rc(0,0) mode",
    )
    parser.add_argument(
        "--winding-surface-free-minor",
        action="store_true",
        default=False,
        help="free the winding-surface rc(1,0) and zs(1,0) modes",
    )
    parser.add_argument(
        "--maxiter",
        type=int,
        default=300,
        metavar="N",
        help="optimizer iteration budget (>= 0)",
    )
    parser.add_argument(
        "--constraint-method",
        choices=("penalty", "alm"),
        default="penalty",
        help="optimization method (soft penalty or augmented Lagrangian)",
    )
    parser.add_argument(
        "--hardware-search-mode",
        choices=("hard", "warn", "adaptive"),
        default="hard",
        help="search action on hard-hardware row violations",
    )
    parser.add_argument(
        "--penalty-max-step-displacement-mm",
        type=float,
        default=0.0,
        metavar="MM",
        help="penalty-mode displacement cap radius in millimetres (0 off)",
    )
    parser.add_argument(
        "--lcfs-constraint-mode",
        choices=("centered", "edge_envelope"),
        default="centered",
        help="LCFS surface constraint formulation",
    )
    parser.add_argument(
        "--cc-dist",
        type=float,
        default=None,
        metavar="M",
        help="coil-coil minimum distance threshold in metres (default: DeviceSpec)",
    )
    parser.add_argument(
        "--cs-dist",
        type=float,
        default=None,
        metavar="M",
        help="coil-plasma minimum distance threshold in metres (default: DeviceSpec)",
    )
    parser.add_argument(
        "--curvature-threshold",
        type=float,
        default=None,
        metavar="1/M",
        help="max curvature threshold in inverse metres (default: DeviceSpec channel cap)",
    )
    parser.add_argument(
        "--length-target",
        type=float,
        default=None,
        metavar="M",
        help="coil length target in metres (default: DeviceSpec coil_length_target_m)",
    )
    parser.add_argument(
        "--single-stage-poloidal-threshold-rad",
        type=float,
        default=None,
        metavar="RAD",
        help="poloidal half-width threshold in radians (default: DeviceSpec)",
    )
    parser.add_argument(
        "--single-stage-width-min-threshold",
        type=float,
        default=None,
        metavar="M",
        help="minimum coil width threshold in metres (default: DeviceSpec)",
    )
    parser.add_argument(
        "--single-stage-width-max-threshold",
        type=float,
        default=None,
        metavar="M",
        help="maximum coil width threshold in metres (default: DeviceSpec)",
    )
    parser.add_argument(
        "--banana-current-max-A",
        type=float,
        default=None,
        metavar="A",
        help="maximum banana coil current magnitude in amperes (default: DeviceSpec)",
    )
    parser.add_argument(
        "--single-stage-hold-banana-current",
        action="store_true",
        default=False,
        help="hold the shared banana current fixed during the search",
    )
    parser.add_argument("--res-weight", type=float, default=1000.0, help="Boozer residual weight")
    parser.add_argument("--iotas-weight", type=float, default=100.0, help="iota penalty weight")
    parser.add_argument("--length-weight", type=float, default=1.0, help="coil length penalty weight")
    parser.add_argument("--cc-weight", type=float, default=100.0, help="coil-coil spacing weight")
    parser.add_argument("--cs-weight", type=float, default=1.0, help="coil-surface spacing weight")
    parser.add_argument("--curvature-weight", type=float, default=0.1, help="curvature penalty weight")
    parser.add_argument(
        "--curvature-p-norm",
        type=int,
        default=4,
        help="Lp curvature penalty exponent",
    )
    parser.add_argument(
        "--single-stage-self-envelope-weight",
        type=float,
        default=0.0,
        help="self-envelope penalty weight",
    )
    parser.add_argument(
        "--single-stage-poloidal-weight",
        type=float,
        default=1.0,
        help="poloidal-extent penalty weight",
    )
    parser.add_argument(
        "--single-stage-width-weight",
        type=float,
        default=1.0,
        help="coil-width penalty weight",
    )
    parser.add_argument(
        "--single-stage-selfint-weight",
        type=float,
        default=1.0,
        help="self-intersection penalty weight",
    )
    parser.add_argument(
        "--single-stage-qs-weight",
        type=float,
        default=1.0,
        help="quasi-symmetry penalty weight",
    )
    return parser


def build_parser() -> argparse.ArgumentParser:
    """Return the complete single-stage CLI parser.

    The parser combines the driver's own flags with the ALM adapter's
    single-stage controls and the keep-out flags. Every flag
    keeps argparse's default destination; defaults are plain constants and no
    default reads the environment or names an external data folder.

    Returns:
        argparse.ArgumentParser: Parser exposing the 85 single-stage option
        strings (the table's 86 flags without the removed QS-fresh flag) plus
        argparse's ``-h``/``--help``.
    """
    parser = _build_parser_core()
    alm_adapter.add_alm_arguments(parser, stage="single_stage")
    keepout.add_keepout_arguments(parser, stage="single_stage")
    return parser


def _checked_writable_output_root(value: object) -> Path:
    """Validate that ``value`` names (or can create) a writable output folder.

    No directory is created here; the check inspects the existing folder or its
    nearest existing ancestor so invalid input raises before optimization and
    before any output write.

    Args:
        value (object): Output folder path from ``--output-root``.

    Returns:
        Path: Checked output folder path.

    Raises:
        ValueError: If the path is not a path, names a file, or cannot be
            written by the current process.
    """
    if not isinstance(value, (str, os.PathLike)):
        raise ValueError(f"--output-root must be a path; got {value!r}")
    path = Path(value)
    if path.exists():
        if not path.is_dir():
            raise ValueError(f"--output-root must name a directory; got {str(path)!r}")
        if not os.access(path, os.W_OK | os.X_OK):
            raise ValueError(f"--output-root is not writable; got {str(path)!r}")
        return path
    ancestor = path.parent
    while not ancestor.exists() and ancestor != ancestor.parent:
        ancestor = ancestor.parent
    if not ancestor.exists() or not ancestor.is_dir():
        raise ValueError(
            f"--output-root has no existing parent directory; got {str(path)!r}"
        )
    if not os.access(ancestor, os.W_OK | os.X_OK):
        raise ValueError(
            f"--output-root parent directory is not writable; got {str(ancestor)!r}"
        )
    return path


def _validate_driver_flags(args: argparse.Namespace) -> None:
    """Validate flags owned by the driver before any output-folder write."""
    constraint_method = args.constraint_method
    if constraint_method not in ("penalty", "alm"):
        raise ValueError(
            f"--constraint-method must be 'penalty' or 'alm'; got {constraint_method!r}"
        )
    mode = args.hardware_search_mode
    if mode not in ("hard", "warn", "adaptive"):
        raise ValueError(
            f"--hardware-search-mode must be 'hard', 'warn' or 'adaptive'; got {mode!r}"
        )
    _int_value("--maxiter", args.maxiter, 0, None)
    _int_value("--checkpoint-every", args.checkpoint_every, 0, None)
    if args.resume_solver_continuation_maxiter is not None:
        _int_value(
            "--resume-solver-continuation-maxiter",
            args.resume_solver_continuation_maxiter,
            1,
            None,
        )
        if args.resume_solver_checkpoint is None:
            raise ValueError(
                "--resume-solver-continuation-maxiter needs --resume-solver-checkpoint"
            )
    penalty_cap = _real_value(
        "--penalty-max-step-displacement-mm",
        args.penalty_max_step_displacement_mm,
    )
    if penalty_cap < 0.0:
        raise ValueError(
            "--penalty-max-step-displacement-mm must be >= 0; got "
            f"{args.penalty_max_step_displacement_mm!r}"
        )
    if penalty_cap > 0.0 and constraint_method != "penalty":
        raise ValueError(
            "--penalty-max-step-displacement-mm > 0 needs --constraint-method penalty"
        )
    if constraint_method != "alm":
        if int(args.alm_inner_chunk_maxiter) > 0:
            raise ValueError(
                "--alm-inner-chunk-maxiter > 0 needs --constraint-method alm"
            )
        if bool(args.alm_dual_update_every_round):
            raise ValueError(
                "--alm-dual-update-every-round needs --constraint-method alm"
            )
        if bool(args.alm_fresh_rejection_reference):
            raise ValueError(
                "--alm-fresh-rejection-reference needs --constraint-method alm"
            )
    _checked_writable_output_root(args.output_root)


def _validate_alm_controls(
    args: argparse.Namespace,
) -> alm_adapter.AlmControls:
    """Validate all ALM-owned flags through the adapter's flag owner."""
    if args.constraint_method == "alm":
        return alm_adapter.alm_controls_from_args(args, stage="single_stage")
    # Penalty mode allows --maxiter 0 (a skipped optimizer call); the adapter's
    # control validation requires a positive maxiter, so validate its remaining
    # controls on a copy with maxiter 1 after the driver checked the real value.
    penalty_args = argparse.Namespace(**vars(args))
    penalty_args.maxiter = max(1, int(args.maxiter))
    return alm_adapter.alm_controls_from_args(penalty_args, stage="single_stage")


@dataclasses.dataclass
class _PreparedRun:
    """Validated inputs and policy identity shared by fresh and resumed runs."""

    args: argparse.Namespace
    device: constraint_table.DeviceSpec
    keepout_config: keepout.KeepoutConfig
    loaded_keepout: keepout.LoadedKeepout | None
    packet: handoff.ResumePacket
    settings: single_stage_objectives.SingleStageSettings
    controls: alm_adapter.AlmControls
    wout_convention: str
    wout_off_spec: bool
    off_spec_reasons: tuple[str, ...]
    resume_policy_digest: str
    resume_checkpoint: Mapping[str, object] | None
    sibling_alm_payload: Mapping[str, object] | None = None


def _strict_json_equal(left: object, right: object) -> bool:
    """Recursive JSON equality that rejects Python bool/int conflation (True == 1)."""
    if type(left) is not type(right):
        return False
    if isinstance(left, Mapping):
        if len(left) != len(right) or set(left) != set(right):
            return False
        return all(_strict_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(
            _strict_json_equal(a, b) for a, b in zip(left, right)
        )
    return left == right


def _classify_run_wout(
    args: argparse.Namespace,
    packet: handoff.ResumePacket,
) -> tuple[str, bool]:
    """Classify the run's own equilibrium and compare its lane with the packet TF sign."""
    _checked_existing_file("--equilibrium-path", args.equilibrium_path)
    convention = handoff.classify_wout(args.equilibrium_path)
    expected_lane = handoff.expected_wout_lane(packet.tf_current_A)
    off_spec = convention.lane != expected_lane
    if off_spec and not bool(args.allow_off_spec):
        raise ValueError(
            "--allow-off-spec is required because the equilibrium WOUT convention "
            f"{convention.lane!r} disagrees with the expected lane {expected_lane!r}"
        )
    return str(convention.lane), bool(off_spec)


def _off_spec_reasons(
    *,
    settings: single_stage_objectives.SingleStageSettings,
    keepout_config: keepout.KeepoutConfig,
    packet: handoff.ResumePacket,
    wout_off_spec: bool,
    device: constraint_table.DeviceSpec,
) -> tuple[str, ...]:
    """Sorted off-spec reason list for the validated run inputs."""
    reasons: list[str] = []
    if wout_off_spec:
        reasons.append("wout_convention")
    if float(settings.banana_current_max_A) > float(device.banana_current_hard_limit_a):
        reasons.append("banana_current_max_above_limit")
    if str(keepout_config.clearance_policy) == "measured_correction":
        reasons.append("sdf_measured_correction")
    if packet.wout_off_spec is True:
        reasons.append("packet_wout_off_spec")
    return tuple(sorted(reasons))


def _validate_resume_checkpoint_payload(
    *,
    payload: object,
    args: argparse.Namespace,
    packet: handoff.ResumePacket,
    expected_policy_digest: str,
) -> dict[str, object]:
    """Validate a solver checkpoint's schema, identity, digests and static fields.

    This runs before any problem is built or output folder is written. It
    rejects donor or unknown schema strings, constraint-method changes, missing
    or unknown keys, packet-identity drift, scale-rules or resume-policy digest
    mismatches, malformed counters, incumbent vectors or scales.

    Args:
        payload (object): JSON value read from ``solver_state_checkpoint.json``.
        args (argparse.Namespace): Current validated run arguments.
        packet (handoff.ResumePacket): Current resume packet.
        expected_policy_digest (str): Digest recomputed for this run.

    Returns:
        dict[str, object]: Owned validated checkpoint fields.

    Raises:
        ValueError: At the first invalid field, naming it in the message.
    """
    if not isinstance(payload, Mapping):
        raise ValueError("solver checkpoint must hold a JSON object")
    if "schema_version" not in payload:
        raise ValueError("schema_version is missing from the solver checkpoint")
    schema = payload["schema_version"]
    if schema != _SOLVER_CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(
            f"schema_version {schema!r} is not supported; expected "
            f"{_SOLVER_CHECKPOINT_SCHEMA_VERSION!r}"
        )
    constraint_method = payload.get("constraint_method")
    if constraint_method not in ("penalty", "alm"):
        raise ValueError(
            f"constraint_method must be 'penalty' or 'alm'; got {constraint_method!r}"
        )
    if constraint_method != args.constraint_method:
        raise ValueError(
            "constraint_method differs from the checkpoint: "
            f"stored {constraint_method!r}, requested {args.constraint_method!r}"
        )
    expected_keys = set(_SOLVER_CHECKPOINT_COMMON_KEYS)
    if constraint_method == "alm":
        expected_keys.add("alm")
    stored_keys = set(payload)
    unknown = sorted(stored_keys - expected_keys)
    if unknown:
        raise ValueError(
            f"solver checkpoint has unknown key(s): {', '.join(unknown)}"
        )
    missing = sorted(expected_keys - stored_keys)
    if missing:
        raise ValueError(
            f"solver checkpoint is missing field(s): {', '.join(missing)}"
        )
    identity = payload["resume_packet_identity"]
    if not isinstance(identity, Mapping):
        raise ValueError("resume_packet_identity must be a mapping")
    if set(identity) != set(_PACKET_IDENTITY_KEYS):
        raise ValueError(
            "resume_packet_identity keys must be "
            f"{list(_PACKET_IDENTITY_KEYS)}; got {sorted(identity)}"
        )
    stored_identity = {
        key: _checked_sha256(f"resume_packet_identity[{key!r}]", identity[key])
        for key in _PACKET_IDENTITY_KEYS
    }
    current_identity = _packet_identity(packet)
    if stored_identity != current_identity:
        differing = sorted(
            key
            for key in _PACKET_IDENTITY_KEYS
            if stored_identity[key] != current_identity[key]
        )
        raise ValueError(
            "resume_packet_identity differs from the current resume packet in "
            + ", ".join(differing)
        )

    scale_rules_digest = _checked_sha256(
        "scale_rules_digest", payload["scale_rules_digest"]
    )
    current_scale_rules_digest = constraint_table.scale_rules_digest("single_stage")
    if scale_rules_digest != current_scale_rules_digest:
        raise ValueError(
            "scale_rules_digest differs from constraint_table.scale_rules_digest('single_stage')"
        )

    stored_policy_digest = _checked_sha256(
        "resume_policy_digest", payload["resume_policy_digest"]
    )
    if stored_policy_digest != expected_policy_digest:
        raise ValueError(
            "resume_policy_digest differs from the recomputed policy for this run "
            "(a threshold, weight, keepout, device or ALM-control flag changed)"
        )

    requested_maxiter = _int_value(
        "requested_maxiter", payload["requested_maxiter"], 0, None
    )
    runtime_maxiter = _int_value(
        "runtime_maxiter", payload["runtime_maxiter"], 0, None
    )
    remaining_maxiter = _int_value(
        "remaining_maxiter", payload["remaining_maxiter"], 0, None
    )
    runtime_inner_maxiter = _int_value(
        "runtime_inner_maxiter", payload["runtime_inner_maxiter"], 0, None
    )
    remaining_inner_maxiter = _int_value(
        "remaining_inner_maxiter", payload["remaining_inner_maxiter"], 0, None
    )
    accepted_iterations = _int_value(
        "accepted_iterations", payload["accepted_iterations"], 0, None
    )
    trace_next_index = _int_value(
        "trace_next_index", payload["trace_next_index"], 0, None
    )
    accepted_boozer_stage = payload["accepted_boozer_stage"]
    if accepted_boozer_stage not in ("initial", "final"):
        raise ValueError(
            "accepted_boozer_stage must be 'initial' or 'final'; got "
            f"{accepted_boozer_stage!r}"
        )
    out_dir_iter = payload["out_dir_iter"]
    if not isinstance(out_dir_iter, str):
        raise ValueError(f"out_dir_iter must be a string; got {out_dir_iter!r}")
    if os.path.isabs(out_dir_iter):
        raise ValueError(
            f"out_dir_iter must not be an absolute path; got {out_dir_iter!r}"
        )
    incumbent = payload["accepted_incumbent"]
    if not isinstance(incumbent, Mapping):
        raise ValueError("accepted_incumbent must be a mapping")
    if set(incumbent) != {"x", "J"}:
        raise ValueError(
            f"accepted_incumbent keys must be ['J', 'x']; got {sorted(incumbent)}"
        )
    raw_x = incumbent["x"]
    if not isinstance(raw_x, list):
        raise ValueError("accepted_incumbent.x must be a list of floats")
    if any(isinstance(item, (bool, np.bool_)) for item in raw_x):
        raise ValueError("accepted_incumbent.x must hold real numbers, not booleans")
    raw_x_array = np.asarray(raw_x)
    if raw_x_array.dtype.kind not in "fiu":
        raise ValueError(
            "accepted_incumbent.x must hold real numbers; got "
            f"dtype {raw_x_array.dtype}"
        )
    accepted_x = np.asarray(raw_x_array, dtype=np.float64)
    if accepted_x.ndim != 1 or accepted_x.size == 0 or not np.all(np.isfinite(accepted_x)):
        raise ValueError("accepted_incumbent.x must be a finite non-empty vector")
    accepted_J = _real_value("accepted_incumbent.J", incumbent["J"])
    best_feasible_raw = payload["best_feasible"]
    best_feasible_validated: dict[str, object] | None
    if best_feasible_raw is None:
        best_feasible_validated = None
    else:
        if not isinstance(best_feasible_raw, Mapping):
            raise ValueError("best_feasible must be null or a mapping")
        expected_bf_keys = {
            "x",
            "objective_J",
            "metric",
            "accepted_iteration",
            "row_values",
            "hard_values",
        }
        if set(best_feasible_raw) != expected_bf_keys:
            raise ValueError(
                f"best_feasible keys must be {sorted(expected_bf_keys)}; "
                f"got {sorted(best_feasible_raw)}"
            )
        bf_x_raw = best_feasible_raw["x"]
        if not isinstance(bf_x_raw, list):
            raise ValueError("best_feasible.x must be a list of floats")
        if any(isinstance(item, (bool, np.bool_)) for item in bf_x_raw):
            raise ValueError("best_feasible.x must hold real numbers, not booleans")
        bf_x_arr = np.asarray(bf_x_raw)
        if bf_x_arr.dtype.kind not in "fiu":
            raise ValueError(
                f"best_feasible.x must hold real numbers; got dtype {bf_x_arr.dtype}"
            )
        bf_x = np.asarray(bf_x_arr, dtype=np.float64)
        if bf_x.ndim != 1 or bf_x.size != accepted_x.size or not np.all(np.isfinite(bf_x)):
            raise ValueError(
                "best_feasible.x must be a finite vector matching accepted_incumbent.x"
            )
        bf_obj = _real_value("best_feasible.objective_J", best_feasible_raw["objective_J"])
        bf_metric = _real_value("best_feasible.metric", best_feasible_raw["metric"])
        bf_iter = _int_value(
            "best_feasible.accepted_iteration",
            best_feasible_raw["accepted_iteration"],
            0,
            accepted_iterations,
        )
        bf_rows_raw = best_feasible_raw["row_values"]
        if bf_rows_raw is None:
            bf_rows_clean = None
        else:
            if not isinstance(bf_rows_raw, Mapping):
                raise ValueError("best_feasible.row_values must be null or a mapping")
            bf_rows_clean = {
                str(k): _real_value(f"best_feasible.row_values[{k!r}]", v)
                for k, v in bf_rows_raw.items()
            }
        bf_hard_raw = best_feasible_raw["hard_values"]
        if not isinstance(bf_hard_raw, Mapping):
            raise ValueError("best_feasible.hard_values must be a mapping")
        bf_hard_clean = {
            str(k): _real_value(f"best_feasible.hard_values[{k!r}]", v)
            for k, v in bf_hard_raw.items()
        }
        best_feasible_validated = {
            "x": bf_x.tolist(),
            "objective_J": bf_obj,
            "metric": bf_metric,
            "accepted_iteration": bf_iter,
            "row_values": bf_rows_clean,
            "hard_values": bf_hard_clean,
        }
    counters = _validate_run_counters(payload["run_counters"])
    if int(counters["accepted_iterations"]) != accepted_iterations:
        raise ValueError(
            "run_counters.accepted_iterations differs from accepted_iterations"
        )
    realized_raw = payload["realized_scales"]
    if not isinstance(realized_raw, Mapping):
        raise ValueError("realized_scales must be a mapping")
    realized_scales = {
        str(key): _positive_value(f"realized_scales[{key!r}]", value)
        for key, value in realized_raw.items()
    }
    if accepted_iterations > runtime_maxiter:
        raise ValueError(
            "checkpoint accepted_iterations exceeds runtime_maxiter"
        )
    if remaining_maxiter != max(runtime_maxiter - accepted_iterations, 0):
        raise ValueError(
            "checkpoint remaining_maxiter disagrees with runtime_maxiter - accepted_iterations"
        )
    if constraint_method == "alm":
        alm_payload = _checked_mapping("alm", payload["alm"])
        alm_policy_raw = alm_payload.get("resume_policy")
        if not isinstance(alm_policy_raw, Mapping) or "total_inner_iterations" not in alm_policy_raw:
            raise ValueError("checkpoint alm.resume_policy must include total_inner_iterations")
        spent_inner_static = _int_value(
            "alm.resume_policy.total_inner_iterations",
            alm_policy_raw["total_inner_iterations"],
            0,
            None,
        )
        if spent_inner_static > runtime_inner_maxiter:
            raise ValueError(
                "checkpoint alm.resume_policy.total_inner_iterations exceeds runtime_inner_maxiter"
            )
        if remaining_inner_maxiter != max(runtime_inner_maxiter - spent_inner_static, 0):
            raise ValueError(
                "checkpoint remaining_inner_maxiter disagrees with "
                "runtime_inner_maxiter - total_inner_iterations"
            )
        alm_history_raw = alm_payload.get("history")
        if isinstance(alm_history_raw, list):
            hist_inner_sum = 0
            chunk_static = int(args.alm_inner_chunk_maxiter)
            max_attempts_static = int(args.alm_max_inner_attempts)
            for hist_idx, hist_entry in enumerate(alm_history_raw):
                if isinstance(hist_entry, Mapping) and "inner_iterations" in hist_entry:
                    entry_iters_static = _int_value(
                        f"alm.history[{hist_idx}].inner_iterations",
                        hist_entry["inner_iterations"],
                        0,
                        None,
                    )
                    hist_inner_sum += entry_iters_static
                    if "inner_attempts" in hist_entry:
                        entry_attempts_static = _int_value(
                            f"alm.history[{hist_idx}].inner_attempts",
                            hist_entry["inner_attempts"],
                            0,
                            None,
                        )
                        if entry_attempts_static > max_attempts_static:
                            raise ValueError(
                                f"checkpoint alm.history[{hist_idx}].inner_attempts "
                                f"({entry_attempts_static}) exceeds --alm-max-inner-attempts "
                                f"({max_attempts_static})"
                            )
                        if chunk_static > 0 and entry_iters_static > entry_attempts_static * chunk_static:
                            raise ValueError(
                                f"checkpoint alm.history[{hist_idx}].inner_iterations "
                                f"({entry_iters_static}) exceeds inner_attempts * "
                                f"inner_chunk_maxiter ({entry_attempts_static * chunk_static})"
                            )
            if spent_inner_static < hist_inner_sum:
                raise ValueError(
                    "checkpoint alm.resume_policy.total_inner_iterations is less than "
                    "the sum of alm.history inner_iterations"
                )
            if "completed_outer_iterations" in alm_policy_raw:
                completed_outer_static = _int_value(
                    "alm.resume_policy.completed_outer_iterations",
                    alm_policy_raw["completed_outer_iterations"],
                    0,
                    None,
                )
                if completed_outer_static == 0 and alm_history_raw:
                    raise ValueError(
                        "checkpoint alm.history must be empty when completed_outer_iterations is 0"
                    )
                if completed_outer_static >= 1 and not alm_history_raw:
                    raise ValueError(
                        "checkpoint alm.history must not be empty when completed_outer_iterations >= 1"
                    )
                if (
                    completed_outer_static >= 1
                    and alm_history_raw
                    and isinstance(alm_history_raw[-1], Mapping)
                    and alm_history_raw[-1].get("outer_iteration") != completed_outer_static
                ):
                    raise ValueError(
                        "checkpoint alm.history last outer_iteration disagrees with "
                        "completed_outer_iterations"
                    )
                history_cap_static = alm_adapter.history_max_entries()
                max_per_outer_static = int(args.alm_max_subproblem_continuations) + 1
                if alm_history_raw and isinstance(alm_history_raw[0], Mapping):
                    first_outer_static = alm_history_raw[0].get("outer_iteration")
                    if type(first_outer_static) is int and first_outer_static >= 1:
                        first_outer_count_static = sum(
                            1
                            for e in alm_history_raw
                            if isinstance(e, Mapping)
                            and e.get("outer_iteration") == first_outer_static
                        )
                        max_evicted_static = (
                            0
                            if (
                                history_cap_static is None
                                or len(alm_history_raw) < int(history_cap_static)
                            )
                            else (
                                first_outer_static * max_per_outer_static
                                - first_outer_count_static
                            )
                        )
                        if max_evicted_static == 0 and spent_inner_static != hist_inner_sum:
                            raise ValueError(
                                "checkpoint alm.resume_policy.total_inner_iterations disagrees with "
                                "complete alm.history inner_iterations"
                            )
                        chunk_static = int(args.alm_inner_chunk_maxiter)
                        if max_evicted_static > 0 and chunk_static > 0:
                            max_total_static = (
                                hist_inner_sum
                                + max_evicted_static
                                * chunk_static
                                * int(args.alm_max_inner_attempts)
                            )
                            if spent_inner_static > max_total_static:
                                raise ValueError(
                                    "checkpoint alm.resume_policy.total_inner_iterations exceeds "
                                    "maximum possible work bound"
                                )
            if spent_inner_static < accepted_iterations:
                raise ValueError(
                    "checkpoint alm.resume_policy.total_inner_iterations cannot be less than "
                    "accepted_iterations"
                )
        alm_payload_copy: Mapping[str, object] | None = dict(alm_payload)
    else:
        if remaining_inner_maxiter != max(runtime_inner_maxiter - accepted_iterations, 0):
            raise ValueError(
                "checkpoint remaining_inner_maxiter disagrees with "
                "runtime_inner_maxiter - accepted_iterations"
            )
        alm_payload_copy = None
    return {
        "schema_version": schema,
        "constraint_method": constraint_method,
        "resume_packet_identity": stored_identity,
        "requested_maxiter": requested_maxiter,
        "runtime_maxiter": runtime_maxiter,
        "remaining_maxiter": remaining_maxiter,
        "runtime_inner_maxiter": runtime_inner_maxiter,
        "remaining_inner_maxiter": remaining_inner_maxiter,
        "accepted_iterations": accepted_iterations,
        "accepted_boozer_stage": accepted_boozer_stage,
        "accepted_incumbent": {"x": accepted_x, "J": accepted_J},
        "best_feasible": best_feasible_validated,
        "run_counters": counters,
        "out_dir_iter": out_dir_iter,
        "scale_rules_digest": scale_rules_digest,
        "realized_scales": realized_scales,
        "resume_policy_digest": stored_policy_digest,
        "trace_next_index": trace_next_index,
        "alm": alm_payload_copy,
    }


def _load_solver_checkpoint_file(path: Path) -> object:
    """Read JSON from an existing solver checkpoint file."""
    checked = _checked_existing_file("--resume-solver-checkpoint", path)
    try:
        return json.loads(checked.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(
            f"--resume-solver-checkpoint must hold valid JSON; got {str(path)!r}"
        ) from error


def _prepare_run(args: argparse.Namespace) -> _PreparedRun:
    """Validate every input and resolve owners' derived settings before output writes.

    All driver-owned flags, paths, keep-out arguments, packet files, problem
    settings, ALM controls, WOUT classification and off-spec triggers are
    validated here through their owning modules. A static solver checkpoint is
    also validated against packet identity, policy digest and scale-rules digest
    before any output folder is created.

    Args:
        args (argparse.Namespace): Parsed command-line arguments.

    Returns:
        _PreparedRun: Validated inputs and policy digest shared by the run.

    Raises:
        ValueError: If any input violates its contract.
    """
    _validate_driver_flags(args)
    if args.device_spec is None:
        raise ValueError("--device-spec is required for a single-stage run")
    _checked_existing_file("--device-spec", args.device_spec)
    device = constraint_table.load_device_spec(args.device_spec)
    _checked_existing_file("--equilibrium-path", args.equilibrium_path)
    _checked_existing_file("--resume-bs-path", args.resume_bs_path)
    _checked_existing_file("--resume-surface-path", args.resume_surface_path)
    if args.resume_solver_checkpoint is not None:
        _checked_existing_file("--resume-solver-checkpoint", args.resume_solver_checkpoint)

    for flag, attribute in (
        ("--hardware-keepout-json", "hardware_keepout_json"),
        ("--hardware-keepout-sdf-manifest", "hardware_keepout_sdf_manifest"),
        ("--hardware-keepout-glb", "hardware_keepout_glb"),
        ("--hardware-keepout-agreement-file", "hardware_keepout_agreement_file"),
    ):
        path_value = getattr(args, attribute, None)
        if path_value is not None:
            _checked_existing_file(flag, path_value)
    _bool_value("--allow-off-spec", args.allow_off_spec)
    keepout_config = keepout.keepout_config_from_args(
        args, stage="single_stage", device=device
    )
    loaded_keepout = keepout.load_keepout(keepout_config, device=device)
    packet = handoff.load_resume_packet(
        args.resume_bs_path,
        args.resume_surface_path,
        allow_off_spec=bool(args.allow_off_spec),
        device=device,
    )
    settings = single_stage_objectives.single_stage_settings_from_args(
        args, packet, loaded_keepout, device=device
    )
    if args.constraint_method == "alm":
        if float(settings.weights["length"]) != 0.0:
            raise ValueError(
                "--length-weight must be 0.0 with --constraint-method alm: coil length "
                "limits are ALM rows"
            )
        alm_adapter.require_alm_available()
    controls = _validate_alm_controls(args)
    wout_convention, wout_off_spec = _classify_run_wout(args, packet)
    off_spec_reasons = _off_spec_reasons(
        settings=settings,
        keepout_config=keepout_config,
        packet=packet,
        wout_off_spec=wout_off_spec,
        device=device,
    )
    policy_payload = _resume_policy_payload(
        args=args,
        settings=settings,
        controls=controls,
        keepout_config=keepout_config,
        loaded_keepout=loaded_keepout,
        device=device,
        wout_convention=wout_convention,
        off_spec_reasons=off_spec_reasons,
    )
    policy_digest = _resume_policy_digest(policy_payload)
    resume_checkpoint: Mapping[str, object] | None = None
    sibling_alm_payload: Mapping[str, object] | None = None
    if args.resume_solver_checkpoint is not None:
        ckpt_path = Path(args.resume_solver_checkpoint)
        raw_payload = _load_solver_checkpoint_file(ckpt_path)
        resume_checkpoint = _validate_resume_checkpoint_payload(
            payload=raw_payload,
            args=args,
            packet=packet,
            expected_policy_digest=policy_digest,
        )
        if str(resume_checkpoint["constraint_method"]) == "alm":
            sibling_alm_path = ckpt_path.parent / "alm_state.partial.json"
            if sibling_alm_path.is_file():
                try:
                    sibling_alm = json.loads(sibling_alm_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as error:
                    raise ValueError(
                        "sibling alm_state.partial.json could not be parsed as JSON"
                    ) from error
                if not isinstance(sibling_alm, Mapping):
                    raise ValueError(
                        "sibling alm_state.partial.json must hold a JSON object"
                    )
                sibling_alm_payload = dict(sibling_alm)
                primary_alm = resume_checkpoint.get("alm")
                if not isinstance(primary_alm, Mapping):
                    raise ValueError("alm must be a mapping for an ALM resume")
                primary_rp = primary_alm.get("resume_policy")
                if not isinstance(primary_rp, Mapping):
                    raise ValueError("alm.resume_policy must be a mapping")
                sibling_rp = sibling_alm.get("resume_policy")
                if not isinstance(sibling_rp, Mapping):
                    raise ValueError(
                        "sibling alm_state.partial.json is missing a valid resume_policy mapping"
                    )
                for req_key in (
                    "completed_outer_iterations",
                    "completed_action",
                    "total_inner_iterations",
                    "resume_eligible",
                    "termination_reason",
                ):
                    if req_key not in primary_rp:
                        raise ValueError(
                            f"alm.resume_policy is missing required key {req_key!r}"
                        )
                    if req_key not in sibling_rp:
                        raise ValueError(
                            "sibling alm_state.partial.json resume_policy is missing "
                            f"required key {req_key!r}"
                        )
                if not isinstance(sibling_rp["completed_action"], str) or not sibling_rp["completed_action"]:
                    raise ValueError(
                        "sibling alm_state.partial.json completed_action must be a non-empty string"
                    )
                sibling_x_raw = sibling_alm.get("x")
                if not isinstance(sibling_x_raw, list) or not sibling_x_raw or not all(
                    isinstance(item, (int, float, np.integer, np.floating))
                    and not isinstance(item, (bool, np.bool_))
                    and math.isfinite(float(item))
                    for item in sibling_x_raw
                ):
                    raise ValueError(
                        "sibling alm_state.partial.json x must be a non-empty list of finite real numbers"
                    )
                sibling_penalty = _real_value(
                    "sibling alm_state.partial.json penalty",
                    sibling_alm.get("penalty"),
                )
                if sibling_penalty <= 0.0:
                    raise ValueError(
                        "sibling alm_state.partial.json penalty must be positive"
                    )
                primary_penalty = _real_value("alm.penalty", primary_alm.get("penalty"))
                if primary_penalty <= 0.0:
                    raise ValueError("alm.penalty must be positive")
                primary_outer = _int_value(
                    "alm.resume_policy.completed_outer_iterations",
                    primary_rp["completed_outer_iterations"],
                    0,
                    None,
                )
                primary_inner = _int_value(
                    "alm.resume_policy.total_inner_iterations",
                    primary_rp["total_inner_iterations"],
                    0,
                    None,
                )
                sibling_outer = _int_value(
                    "sibling alm_state.partial.json completed_outer_iterations",
                    sibling_rp["completed_outer_iterations"],
                    0,
                    None,
                )
                sibling_inner = _int_value(
                    "sibling alm_state.partial.json total_inner_iterations",
                    sibling_rp["total_inner_iterations"],
                    0,
                    None,
                )
                if type(sibling_rp["resume_eligible"]) is not bool:
                    raise ValueError(
                        "sibling alm_state.partial.json resume_eligible must be a bool"
                    )
                if sibling_rp["termination_reason"] is not None and not isinstance(
                    sibling_rp["termination_reason"], str
                ):
                    raise ValueError(
                        "sibling alm_state.partial.json termination_reason must be a string or None"
                    )
                if primary_outer < sibling_outer:
                    raise ValueError(
                        "checkpoint completed_outer_iterations is behind sibling "
                        "alm_state.partial.json"
                    )
                if primary_inner < sibling_inner:
                    raise ValueError(
                        "checkpoint total_inner_iterations is less than sibling "
                        "alm_state.partial.json"
                    )
                if primary_outer == sibling_outer:
                    if not _strict_json_equal(primary_alm, sibling_alm):
                        raise ValueError(
                            "checkpoint ALM state disagrees with sibling "
                            "alm_state.partial.json at the same outer iteration"
                        )
                else:
                    if (
                        not sibling_rp["resume_eligible"]
                        or sibling_rp["termination_reason"] is not None
                    ):
                        raise ValueError(
                            "sibling alm_state.partial.json is terminal; primary checkpoint "
                            "cannot advance past a terminal state"
                        )
                    for shared_key in (
                        "stage",
                        "constraint_names",
                        "scale_rules_digest",
                        "initial_x0",
                        "projected_initial_x0",
                    ):
                        if not _strict_json_equal(
                            primary_alm.get(shared_key), sibling_alm.get(shared_key)
                        ):
                            raise ValueError(
                                f"checkpoint ALM {shared_key} disagrees with sibling "
                                "alm_state.partial.json"
                            )
                    if primary_penalty < sibling_penalty:
                        raise ValueError(
                            "checkpoint ALM penalty is less than sibling "
                            "alm_state.partial.json penalty"
                        )
                    pri_hist = primary_alm.get("history")
                    sib_hist = sibling_alm.get("history")
                    if (
                        not isinstance(pri_hist, list)
                        or not all(isinstance(e, Mapping) for e in pri_hist)
                        or not isinstance(sib_hist, list)
                        or not all(isinstance(e, Mapping) for e in sib_hist)
                    ):
                        raise ValueError(
                            "checkpoint and sibling alm_state.partial.json histories "
                            "must be lists of mappings"
                        )
                    overlap_entries = []
                    new_entries = []
                    seen_new = False
                    for idx, entry in enumerate(pri_hist):
                        e_outer = _int_value(
                            f"alm.history[{idx}].outer_iteration",
                            entry.get("outer_iteration"),
                            1,
                            None,
                        )
                        _int_value(
                            f"alm.history[{idx}].inner_iterations",
                            entry.get("inner_iterations"),
                            0,
                            None,
                        )
                        if e_outer <= sibling_outer:
                            if seen_new:
                                raise ValueError(
                                    "checkpoint ALM history outer_iteration is not non-decreasing"
                                )
                            overlap_entries.append(entry)
                        else:
                            seen_new = True
                            new_entries.append(entry)
                    if len(overlap_entries) > len(sib_hist):
                        raise ValueError(
                            "checkpoint ALM history has more entries through sibling outer "
                            "iteration than sibling alm_state.partial.json"
                        )
                    if overlap_entries and not _strict_json_equal(
                        sib_hist[len(sib_hist) - len(overlap_entries) :],
                        overlap_entries,
                    ):
                        raise ValueError(
                            "checkpoint ALM overlapping history disagrees with sibling "
                            "alm_state.partial.json"
                        )
                    new_inner_sum = sum(int(e["inner_iterations"]) for e in new_entries)
                    history_cap = alm_adapter.history_max_entries()
                    untruncated = history_cap is None or len(pri_hist) < int(history_cap)
                    if untruncated:
                        if len(overlap_entries) != len(sib_hist):
                            raise ValueError(
                                "checkpoint ALM untruncated history omits entries from "
                                "sibling alm_state.partial.json"
                            )
                    max_per_outer_sib = int(args.alm_max_subproblem_continuations) + 1
                    if untruncated or overlap_entries:
                        max_evicted_after_sibling = 0
                    elif new_entries:
                        first_new_outer = int(new_entries[0]["outer_iteration"])
                        first_new_count = sum(
                            1
                            for e in new_entries
                            if int(e["outer_iteration"]) == first_new_outer
                        )
                        max_evicted_after_sibling = max(
                            0,
                            (first_new_outer - sibling_outer) * max_per_outer_sib
                            - first_new_count,
                        )
                    else:
                        max_evicted_after_sibling = 0
                    if max_evicted_after_sibling == 0:
                        if primary_inner != sibling_inner + new_inner_sum:
                            raise ValueError(
                                "checkpoint total_inner_iterations disagrees with sibling "
                                "alm_state.partial.json plus subsequent history entries"
                            )
                    else:
                        if primary_inner < sibling_inner + new_inner_sum:
                            raise ValueError(
                                "checkpoint total_inner_iterations is less than sibling "
                                "alm_state.partial.json plus subsequent history entries"
                            )
                        chunk_sib = int(args.alm_inner_chunk_maxiter)
                        if chunk_sib > 0:
                            max_sib_total = (
                                sibling_inner
                                + new_inner_sum
                                + max_evicted_after_sibling
                                * chunk_sib
                                * int(args.alm_max_inner_attempts)
                            )
                            if primary_inner > max_sib_total:
                                raise ValueError(
                                    "checkpoint total_inner_iterations exceeds sibling "
                                    "incremental maximum possible work bound"
                                )
                    # Evicted same-outer subproblem_continue entries in (sibling_outer + 1)
                    # cannot change penalty or multipliers, so whenever new_entries starts at
                    # sibling_outer + 1 we can anchor both penalty and multipliers to sibling.
                    if new_entries and int(new_entries[0]["outer_iteration"]) == sibling_outer + 1:
                        prev_sib_pen = float(sibling_penalty)
                        pen_scale_sib = float(controls.penalty_scale)
                        pen_max_sib = float(controls.penalty_max)
                        for n_idx, n_entry in enumerate(new_entries):
                            n_pen = _real_value(
                                f"alm.history(new[{n_idx}]).penalty",
                                n_entry.get("penalty"),
                            )
                            n_act = str(n_entry.get("action"))
                            n_req = prev_sib_pen * pen_scale_sib
                            n_can_raise = math.isfinite(n_req) and n_req <= pen_max_sib
                            if n_act in ("subproblem_continue", "sufficient_decrease_hold"):
                                if n_pen != prev_sib_pen:
                                    raise ValueError(
                                        f"checkpoint ALM new history[{n_idx}].penalty ({n_pen}) "
                                        f"disagrees with sibling predecessor penalty ({prev_sib_pen})"
                                    )
                            elif n_act == "dual_update":
                                same_np = n_pen == prev_sib_pen
                                raised_np = n_can_raise and n_pen == n_req
                                if not (same_np or raised_np):
                                    raise ValueError(
                                        f"checkpoint ALM new history[{n_idx}].penalty ({n_pen}) "
                                        f"disagrees with non-terminal sibling dual_update transition from {prev_sib_pen}"
                                    )
                            else:
                                if not n_can_raise:
                                    raise ValueError(
                                        f"checkpoint ALM new history[{n_idx}] {n_act!r} from {prev_sib_pen} "
                                        f"exceeds penalty_max ({pen_max_sib}) and cannot be resumable"
                                    )
                                if n_pen != n_req:
                                    raise ValueError(
                                        f"checkpoint ALM new history[{n_idx}].penalty ({n_pen}) "
                                        f"disagrees with sibling penalty increase ({n_req})"
                                    )
                            prev_sib_pen = n_pen
                        earlier_new_has_dual = any(
                            e.get("action") == "dual_update" for e in new_entries[:-1]
                        )
                        if not earlier_new_has_dual:
                            pri_sd_mult = primary_rp.get("sufficient_decrease_multipliers")
                            if not _strict_json_equal(
                                pri_sd_mult, sibling_alm.get("multipliers")
                            ):
                                raise ValueError(
                                    "checkpoint ALM sufficient_decrease_multipliers disagrees "
                                    "with sibling alm_state.partial.json multipliers when no "
                                    "earlier intervening dual_update occurred"
                                )
                            if new_entries[-1].get("action") != "dual_update":
                                if not _strict_json_equal(
                                    primary_alm.get("multipliers"),
                                    sibling_alm.get("multipliers"),
                                ):
                                    raise ValueError(
                                        "checkpoint ALM multipliers changed from sibling "
                                        "alm_state.partial.json without a dual_update"
                                    )
    return _PreparedRun(
        args=args,
        device=device,
        keepout_config=keepout_config,
        loaded_keepout=loaded_keepout,
        packet=packet,
        settings=settings,
        controls=controls,
        wout_convention=wout_convention,
        wout_off_spec=wout_off_spec,
        off_spec_reasons=off_spec_reasons,
        resume_policy_digest=policy_digest,
        resume_checkpoint=resume_checkpoint,
        sibling_alm_payload=sibling_alm_payload,
    )


def _output_dir_label(output_root: Path) -> str:
    """Relative folder label stored in checkpoints without exposing an absolute path."""
    name = Path(output_root).name
    if name in ("", ".", ".."):
        return "."
    return name


def _seed_runtime_fields(prepared: _PreparedRun) -> dict[str, object]:
    """No-path runtime provenance variants written into checkpoint seed sidecars."""
    return {
        "CONSTRAINT_METHOD": str(prepared.args.constraint_method),
        "WOUT_CONVENTION": str(prepared.wout_convention),
        "WOUT_OFF_SPEC": bool(prepared.wout_off_spec),
        "OFF_SPEC_RUN": bool(prepared.off_spec_reasons),
        "OFF_SPEC_REASONS": list(prepared.off_spec_reasons),
        "BOOZER_CHORD_NEWTON_WARMSTART": bool(
            prepared.settings.chord_newton_warmstart
        ),
        "BOOZER_STAGE": str(prepared.settings.boozer_stage),
    }


def _packet_fields_for_write(
    prepared: _PreparedRun,
    problem: single_stage_objectives.SingleStageProblem | None = None,
) -> handoff.ResumePacketFields:
    """Resume-packet metadata fields reflecting live winding geometry when present."""
    packet = prepared.packet
    settings = prepared.settings
    live_radii = None if problem is None else problem.winding_geometry_radii()
    if live_radii is not None:
        winding_major_radius_m, winding_minor_radius_m, winding_r0_coefficient_m = live_radii
        banana_surf_radius_m = winding_minor_radius_m
    else:
        winding_major_radius_m = float(settings.banana_surf_major_radius_m)
        winding_minor_radius_m = float(packet.winding_minor_radius_m)
        winding_r0_coefficient_m = float(settings.banana_surf_major_radius_m)
        banana_surf_radius_m = float(settings.banana_surf_radius_m)
    return handoff.ResumePacketFields(
        tf_current_A=float(packet.tf_current_A),
        major_radius_m=float(packet.major_radius_m),
        toroidal_flux_s=float(packet.toroidal_flux_s),
        banana_surf_radius_m=float(banana_surf_radius_m),
        order=int(packet.order),
        banana_init_current_A=float(packet.banana_init_current_A),
        flip_banana=bool(packet.flip_banana),
        coil_groups=packet.coil_groups,
        winding_major_radius_m=float(winding_major_radius_m),
        winding_minor_radius_m=float(winding_minor_radius_m),
        winding_r0_coefficient_m=float(winding_r0_coefficient_m),
        wout_path=Path(prepared.args.equilibrium_path),
        cc_threshold_m=float(settings.thresholds["coil_coil_spacing"]),
        curvature_threshold_inv_m=float(settings.thresholds["max_curvature"]),
    )


@dataclasses.dataclass
class _RunContext:
    """Mutable run state shared by the search/ALM callbacks and finalization."""

    prepared: _PreparedRun
    problem: single_stage_objectives.SingleStageProblem
    packet_x: np.ndarray
    counters: dict[str, object]
    restored_counters: dict[str, object]
    trace: _TraceWriter
    stats_start: tuple[int, int, dict[str, int]]
    initial_report: single_stage_objectives.SurfaceSolveReport
    output_root: Path
    requested_maxiter: int
    runtime_maxiter: int
    process_budget: int
    runtime_inner_maxiter: int
    alm_inner_process_budget: int
    accepted_x: np.ndarray
    accepted_snapshot: object
    accepted_J: float
    accepted_dJ: np.ndarray
    accepted_rows: tuple[Mapping[str, float] | None, Mapping[str, float]] | None
    accepted_thresholds: dict[str, float]
    accepted_scales: dict[str, float]
    initial_objective_J: float
    initial_volume: float
    best_feasible: _BestFeasibleIncumbent | None
    latest_alm_payload: Mapping[str, object] | None
    step_cap_chunks: list[dict[str, object]]
    init_only: bool

    def write_checkpoint_packet(self, target_directory: Path) -> handoff.ResumePacket:
        """Write a schema-1 packet of the problem's current (accepted) state."""
        target = Path(target_directory)
        target.mkdir(parents=True, exist_ok=True)
        result = self.problem.boozer_surface.res or {}
        iota = result["iota"]
        G = result["G"]
        iota_value = _real_value("surface iota", iota)
        G_value = _real_value("surface G", G)
        if iota_value == 0.0 or G_value == 0.0:
            raise ValueError("checkpoint surface state needs nonzero finite iota and G")
        return handoff.write_resume_packet(
            target,
            biot_savart=self.problem.biot_savart,
            boozer_surface=self.problem.boozer_surface,
            iota=iota_value,
            G=G_value,
            fields=_packet_fields_for_write(self.prepared, self.problem),
            stem="single_stage",
            device=self.prepared.device,
        )

    def write_checkpoint_folder(self, accepted_iteration: int) -> None:
        """Write ``checkpoint_<iteration>/`` live packet and input-seed provenance sidecar.

        ``checkpoint_<iteration>/results.json`` carries the live accepted
        checkpoint's winding geometry and field hash, whereas
        ``checkpoint_seed_sidecar.json`` records the immutable input seed packet
        provenance (``self.prepared.packet``) for lineage traceability.
        """
        folder = self.output_root / f"checkpoint_{int(accepted_iteration)}"
        folder.mkdir(parents=True, exist_ok=True)
        self.write_checkpoint_packet(folder)
        sidecar = handoff.build_checkpoint_seed_sidecar(
            self.prepared.packet,
            checkpoint_iteration=int(accepted_iteration),
            runtime_fields=_seed_runtime_fields(self.prepared),
        )
        _write_json_atomic(
            folder / handoff.CHECKPOINT_SEED_SIDECAR_FILENAME,
            sidecar,
        )

    def _realized_scales_payload(self) -> dict[str, float]:
        """Current realized row scales keyed by row name for the solver checkpoint."""
        if self.accepted_scales:
            return {
                row: float(self.accepted_scales[row])
                for row in sorted(self.accepted_scales)
            }
        thresholds = _thresholds_at_current_state(self.problem)
        scales = _scales_from_thresholds(self.problem, thresholds)
        self.accepted_thresholds = thresholds
        self.accepted_scales = scales
        return {row: float(scales[row]) for row in sorted(scales)}

    def write_solver_checkpoint(self) -> None:
        """Write ``solver_state_checkpoint.json`` atomically."""
        method = str(self.prepared.args.constraint_method)
        if method == "alm" and self.latest_alm_payload is None:
            return
        spent_inner = (
            int(self.latest_alm_payload["resume_policy"]["total_inner_iterations"])
            if method == "alm" and isinstance(self.latest_alm_payload, Mapping)
            else int(self.counters["accepted_iterations"])
        )
        best_payload: dict[str, object] | None
        if self.best_feasible is None:
            best_payload = None
        else:
            best_payload = {
                "x": [float(v) for v in self.best_feasible.x],
                "objective_J": float(self.best_feasible.objective_J),
                "metric": float(self.best_feasible.metric),
                "accepted_iteration": int(self.best_feasible.accepted_iteration),
                "row_values": (
                    None
                    if self.best_feasible.row_values is None
                    else {
                        str(k): float(v)
                        for k, v in sorted(self.best_feasible.row_values.items())
                    }
                ),
                "hard_values": {
                    str(k): float(v)
                    for k, v in sorted(self.best_feasible.hard_values.items())
                },
            }
        payload: dict[str, object] = {
            "schema_version": _SOLVER_CHECKPOINT_SCHEMA_VERSION,
            "constraint_method": method,
            "resume_packet_identity": _packet_identity(self.prepared.packet),
            "requested_maxiter": int(self.requested_maxiter),
            "runtime_maxiter": int(self.runtime_maxiter),
            "remaining_maxiter": max(
                int(self.runtime_maxiter) - int(self.counters["accepted_iterations"]),
                0,
            ),
            "runtime_inner_maxiter": int(self.runtime_inner_maxiter),
            "remaining_inner_maxiter": max(
                int(self.runtime_inner_maxiter) - spent_inner,
                0,
            ),
            "accepted_iterations": int(self.counters["accepted_iterations"]),
            "accepted_boozer_stage": str(self.prepared.settings.boozer_stage),
            "accepted_incumbent": {
                "x": [float(value) for value in self.accepted_x],
                "J": float(self.accepted_J),
            },
            "best_feasible": best_payload,
            "run_counters": _copy_run_counters(self.counters),
            "out_dir_iter": _output_dir_label(self.output_root),
            "scale_rules_digest": constraint_table.scale_rules_digest("single_stage"),
            "realized_scales": self._realized_scales_payload(),
            "resume_policy_digest": str(self.prepared.resume_policy_digest),
            "trace_next_index": int(self.trace.next_index),
        }
        if method == "alm":
            payload["alm"] = _jsonable(self.latest_alm_payload)
        _write_json_atomic(self.output_root / "solver_state_checkpoint.json", payload)


def _record_acceptance(
    context: _RunContext,
    *,
    x: np.ndarray,
    J: float,
    dJ: np.ndarray,
    snapshot: object,
    row_values: Mapping[str, float] | None,
    hard_values: Mapping[str, float],
    thresholds: Mapping[str, float],
    metric: float | None = None,
) -> None:
    """Promote one accepted state, update incumbents and optionally checkpoint.

    The accepted state, realized row scales and best hard-feasible incumbent
    are updated from the exact successful trial. A periodic checkpoint packet,
    seed sidecar and solver checkpoint are written when the acceptance count is
    divisible by ``--checkpoint-every``. Reporting never changes the optimizer's
    inputs because the accepted snapshot is restored before those writes.

    Args:
        context (_RunContext): Mutable run context.
        x (np.ndarray): Accepted DOF vector shaped ``(n_dof,)``.
        J (float): Accepted objective value.
        dJ (np.ndarray): Accepted gradient shaped ``(n_dof,)``.
        snapshot (object): Problem snapshot at the accepted state.
        row_values (Mapping[str, float] | None): Signed surrogate row values
            keyed by row name, or None when the method has no signed row map.
        hard_values (Mapping[str, float]): Hard signed row values keyed by row name.
        thresholds (Mapping[str, float]): Live thresholds keyed by row name.
        metric (float | None): Optional incumbent ranking metric; defaults to ``J``.
    """
    accepted_x = np.asarray(x, dtype=np.float64).copy()
    context.accepted_x = accepted_x
    context.accepted_snapshot = snapshot
    context.accepted_J = float(J)
    context.accepted_dJ = np.asarray(dJ, dtype=np.float64).copy()
    context.accepted_rows = (
        (
            None
            if row_values is None
            else {str(key): float(value) for key, value in row_values.items()}
        ),
        {str(key): float(value) for key, value in hard_values.items()},
    )
    context.accepted_thresholds = {
        str(key): float(value) for key, value in thresholds.items()
    }
    context.accepted_scales = _scales_from_thresholds(
        context.problem, context.accepted_thresholds
    )
    checks, optional_checks, _hardware_ok, feasible = _all_active_hard_rows_feasible(
        hard_values, context.problem.alm_row_names()
    )
    if feasible:
        candidate_metric = float(context.accepted_J if metric is None else metric)
        if (
            context.best_feasible is None
            or candidate_metric < context.best_feasible.metric
        ):
            context.best_feasible = _BestFeasibleIncumbent(
                x=accepted_x.copy(),
                objective_J=float(context.accepted_J),
                metric=candidate_metric,
                snapshot=snapshot,
                row_values=(
                    None
                    if row_values is None
                    else {
                        str(key): float(value)
                        for key, value in row_values.items()
                    }
                ),
                hard_values={
                    str(key): float(value) for key, value in hard_values.items()
                },
                checks=dict(checks),
                optional_checks=dict(optional_checks),
                accepted_iteration=int(context.counters["accepted_iterations"]),
            )
    accepted_iteration = int(context.counters["accepted_iterations"])
    grad_norm = float(
        np.linalg.norm(np.asarray(context.accepted_dJ, dtype=np.float64))
    )
    print(
        f"Accepted iteration {accepted_iteration}: J={float(context.accepted_J):.6e} "
        f"|dJ|={grad_norm:.6e}",
        flush=True,
    )
    checkpoint_every = int(context.prepared.args.checkpoint_every)
    if checkpoint_every > 0 and accepted_iteration % checkpoint_every == 0:
        context.problem.restore(context.accepted_snapshot)
        context.write_checkpoint_folder(accepted_iteration)
        # The ALM adapter's boundary payload advances only at an outer boundary;
        # an inner acceptance must not pair fresh counters with a stale payload.
        if str(context.prepared.args.constraint_method) != "alm":
            context.write_solver_checkpoint()


def _update_accepted_from_point(
    context: _RunContext,
    point: _AlmPoint,
) -> None:
    """Set the live accepted state and problem state from one evaluated ALM point."""
    context.problem.restore(point.snapshot)
    context.accepted_x = np.array(point.x, dtype=np.float64, copy=True)
    context.accepted_snapshot = context.problem.snapshot()
    context.accepted_J = float(point.full_value)
    context.accepted_dJ = np.array(point.full_grad, dtype=np.float64, copy=True)
    context.accepted_rows = (
        {
            str(key): float(value)
            for key, value in point.row_values.items()
        },
        {
            str(key): float(value)
            for key, value in point.hard_values.items()
        },
    )
    context.accepted_thresholds = {
        str(key): float(value) for key, value in point.thresholds.items()
    }
    context.accepted_scales = _scales_from_thresholds(
        context.problem, context.accepted_thresholds
    )


def _alm_point_from_outcome(
    *,
    problem: single_stage_objectives.SingleStageProblem,
    outcome: _TrialOutcome,
) -> _AlmPoint:
    """Build one cached ALM point from a search-step trial outcome."""
    raw = outcome.raw
    if raw is None:
        raise RuntimeError("ALM trial outcome lacks a RawEvaluation")
    if outcome.accepted and outcome.row_values is not None and outcome.hard_values is not None:
        value_map = dict(outcome.row_values)
        hard_map = dict(outcome.hard_values)
    else:
        value_map, hard_map = _row_dicts_from_raw(raw)
    snapshot = (
        outcome.snapshot
        if outcome.snapshot is not None
        else problem.snapshot()
    )
    return _AlmPoint(
        x=outcome.x.copy(),
        raw=raw,
        report=outcome.report,
        snapshot=snapshot,
        full_value=float(outcome.full_value),
        full_grad=np.asarray(outcome.full_grad, dtype=np.float64).copy(),
        row_values=value_map,
        hard_values=hard_map,
        thresholds={
            str(key): float(value) for key, value in outcome.thresholds.items()
        },
        trace_index=int(outcome.trace_index),
    )


def _initial_context(
    *,
    prepared: _PreparedRun,
    problem: single_stage_objectives.SingleStageProblem,
    resume_checkpoint: Mapping[str, object] | None,
) -> tuple[_RunContext, object | None]:
    """Create the run context and restore/validate a resumed accepted incumbent.

    For a penalty resume, the stored accepted DOFs are evaluated once at the
    accepted state to recompute every realized row scale bit for bit and to
    initialize the accepted objective, gradient and snapshot. For an ALM resume
    the adapter owns the live scale check from its stored payload; the driver
    verifies that the top-level realized scales agree with that payload before
    creating the output folder. Trace and counters resume from the checkpoint's
    next index and cumulative values.

    Args:
        prepared (_PreparedRun): Validated run inputs.
        problem (SingleStageProblem): Freshly built problem at the packet state.
        resume_checkpoint (Mapping[str, object] | None): Validated checkpoint
            fields, or None for a fresh run.

    Returns:
        tuple[_RunContext, object | None]: Run context and, for an ALM resume,
        the stored adapter boundary DOF vector to pass as ``AlmProblem.x0``.

    Raises:
        ValueError: If the accepted incumbent does not solve or its realized
            scales differ from the checkpoint.
    """
    args = prepared.args
    output_root = Path(args.output_root)
    initial_x = problem.x.copy()
    initial_snapshot = problem.snapshot()
    initial_report = problem.last_surface_solve
    initial_evaluation = problem.last_evaluation()
    if initial_evaluation is not None:
        initial_J = float(initial_evaluation.value)
    else:
        initial_J = float(
            sum(float(value) for value in problem.term_values().values())
        )
    initial_volume = float(problem.boozer_surface.surface.volume())
    accepted_thresholds: dict[str, float] = {}
    accepted_scales: dict[str, float] = {}
    counters = _new_run_counters()
    restored_counters = _copy_run_counters(counters)
    resumed_accepted_x = initial_x
    resumed_snapshot = initial_snapshot
    resumed_J = initial_J
    resumed_dJ = np.zeros(len(problem.dof_names), dtype=np.float64)
    resumed_rows: tuple[dict[str, float], dict[str, float]] | None = None
    resume_x0_override: np.ndarray | None = None

    if resume_checkpoint is not None:
        stored_scales = resume_checkpoint["realized_scales"]
        if not isinstance(stored_scales, Mapping):
            raise ValueError("realized_scales must be a mapping")
        accepted_x_value = resume_checkpoint["accepted_incumbent"]
        if not isinstance(accepted_x_value, Mapping):
            raise ValueError("accepted_incumbent must be a mapping")
        stored_x = np.asarray(accepted_x_value["x"])
        if stored_x.dtype.kind not in "fiu":
            raise ValueError(
                "accepted_incumbent.x must hold real numbers; got "
                f"dtype {stored_x.dtype}"
            )
        resumed_accepted_x = _checked_dof_vector(
            "accepted_incumbent.x",
            np.asarray(stored_x, dtype=np.float64),
            len(problem.dof_names),
        )
        resumed_J = _real_value(
            "accepted_incumbent.J", accepted_x_value["J"]
        )
        row_names = tuple(problem.alm_row_names())
        stored_keys = set(stored_scales)
        expected_keys = set(row_names)
        if stored_keys != expected_keys:
            missing = sorted(expected_keys - stored_keys)
            extra = sorted(stored_keys - expected_keys)
            if missing:
                raise ValueError(
                    f"realized_scales is missing row {missing[0]!r} (missing {missing}, extra {extra})"
                )
            raise ValueError(
                f"realized_scales has unknown row {extra[0]!r} (missing {missing}, extra {extra})"
            )
        stored_scale_values = {
            str(row): _real_value(f"realized_scales[{row!r}]", stored_scales[row])
            for row in row_names
        }
        counters = _copy_run_counters(resume_checkpoint["run_counters"])
        restored_counters = _copy_run_counters(counters)
        if str(resume_checkpoint["constraint_method"]) == "alm":
            alm_payload = resume_checkpoint.get("alm")
            if not isinstance(alm_payload, Mapping):
                raise ValueError("alm must be a mapping for an ALM resume")
            alm_x = alm_payload.get("x")
            if not isinstance(alm_x, list):
                raise ValueError("alm.x must be a list of floats")
            if not all(
                isinstance(item, (int, float, np.integer, np.floating))
                and not isinstance(item, (bool, np.bool_))
                for item in alm_x
            ):
                raise ValueError("alm.x must hold real numbers, not booleans or non-numeric entries")
            resume_x0_override = _checked_dof_vector(
                "alm.x",
                np.asarray(alm_x, dtype=np.float64),
                len(problem.dof_names),
            )
            alm_init_raw = alm_payload.get("initial_x0")
            if not isinstance(alm_init_raw, list):
                raise ValueError("alm.initial_x0 must be a list of floats")
            if not all(
                isinstance(item, (int, float, np.integer, np.floating))
                and not isinstance(item, (bool, np.bool_))
                for item in alm_init_raw
            ):
                raise ValueError(
                    "alm.initial_x0 must hold real numbers, not booleans or non-numeric entries"
                )
            alm_init_x0 = _checked_dof_vector(
                "alm.initial_x0",
                np.asarray(alm_init_raw, dtype=np.float64),
                len(problem.dof_names),
            )
            if alm_init_x0.tobytes() != initial_x.tobytes():
                raise ValueError(
                    "alm.initial_x0 disagrees with the resume packet starting DOFs"
                )
            alm_names = alm_payload.get("constraint_names")
            alm_scales = alm_payload.get("constraint_scales")
            if not isinstance(alm_names, list) or not isinstance(alm_scales, list):
                raise ValueError("alm must carry constraint_names and constraint_scales lists")
            if tuple(str(name) for name in alm_names) != row_names:
                raise ValueError(
                    "alm.constraint_names differ from the problem row names"
                )
            if len(alm_scales) != len(row_names):
                raise ValueError(
                    "alm.constraint_scales must have one scale per row"
                )
            for row, alm_scale in zip(row_names, alm_scales):
                stored_value = stored_scale_values[row]
                alm_value = _real_value(f"alm.constraint_scales[{row!r}]", alm_scale)
                if (
                    np.float64(stored_value).tobytes()
                    != np.float64(alm_value).tobytes()
                ):
                    raise ValueError(
                        f"realized_scales differs from alm.constraint_scales for row {row!r}"
                    )
            if (
                float(np.linalg.norm(resume_x0_override - resumed_accepted_x))
                > _RUNAWAY_TRIAL_STEP_NORM
            ):
                raise ValueError(
                    "alm.x exceeds the runaway trial step limit relative to "
                    "accepted_incumbent.x"
                )
            preflight_inner_budget = (
                int(args.resume_solver_continuation_maxiter)
                if args.resume_solver_continuation_maxiter is not None
                else int(resume_checkpoint["remaining_inner_maxiter"])
            )
            validation_controls = dataclasses.replace(
                prepared.controls,
                maxiter=max(preflight_inner_budget, 1),
            )
            validation_dof_scale = (
                np.array(
                    _build_problem_dof_scaling(problem, initial_x.copy()).scale,
                    dtype=np.float64,
                    copy=True,
                )
                if float(prepared.controls.max_step_displacement_mm) > 0.0
                else None
            )
            validation_problem = alm_adapter.AlmProblem(
                stage="single_stage",
                x0=resume_x0_override.copy(),
                dof_names=problem.dof_names,
                row_names=row_names,
                evaluate=problem.evaluate_alm_raw,
                snapshot_state=problem.snapshot,
                restore_state=problem.restore,
                base_bounds=problem.optimizer_bounds(),
                dof_scale=validation_dof_scale,
            )
            alm_adapter.validate_resume(
                validation_problem,
                validation_controls,
                alm_payload,
            )
            if prepared.sibling_alm_payload is not None:
                alm_adapter.validate_sibling_state(
                    validation_problem,
                    validation_controls,
                    prepared.sibling_alm_payload,
                )
            preflight_snap = problem.snapshot()
            try:
                preflight_raw = problem.evaluate_alm_raw(resume_x0_override)
                if preflight_raw.rejected:
                    raise ValueError(
                        "alm.x does not evaluate cleanly for the resumed problem"
                    )
                preflight_rows, preflight_hard = _row_dicts_from_raw(preflight_raw)
                preflight_thresholds = {
                    str(name): float(val)
                    for name, val in preflight_raw.thresholds.items()
                }
                preflight_hw_ok = _alm_search_hardware_ok(
                    preflight_hard, preflight_thresholds, row_names
                )
                preflight_action = _decide_hardware_search_action(
                    str(args.hardware_search_mode),
                    hardware_ok=preflight_hw_ok,
                    accepted_iterations=int(counters["accepted_iterations"]),
                    gate_scale=_POSITIVE_SCALE_SINGLE_SURFACE,
                    previous_objective=resumed_J,
                )
                if preflight_action.reject:
                    raise ValueError(
                        "alm.x violates the active hardware-search policy for the resumed run"
                    )
                preflight_solved_snap = problem.snapshot()
                preflight_last_eval = problem.last_evaluation()
            finally:
                problem.restore(preflight_snap)
            if resume_x0_override.tobytes() == resumed_accepted_x.tobytes():
                resumed_snapshot = preflight_solved_snap
                resumed_rows = (preflight_rows, preflight_hard)
                accepted_thresholds = preflight_thresholds
                if preflight_last_eval is not None and math.isfinite(
                    float(preflight_last_eval.value)
                ):
                    resumed_J = float(preflight_last_eval.value)
            else:
                accepted_snap_before = problem.snapshot()
                try:
                    accepted_raw = problem.evaluate_alm_raw(resumed_accepted_x)
                    if accepted_raw.rejected:
                        raise ValueError(
                            "accepted_incumbent.x does not evaluate cleanly for the resumed problem"
                        )
                    accepted_rows_dict, accepted_hard_dict = _row_dicts_from_raw(accepted_raw)
                    accepted_thresholds = {
                        str(name): float(val) for name, val in accepted_raw.thresholds.items()
                    }
                    accepted_hw_ok = _alm_search_hardware_ok(
                        accepted_hard_dict, accepted_thresholds, row_names
                    )
                    accepted_action = _decide_hardware_search_action(
                        str(args.hardware_search_mode),
                        hardware_ok=accepted_hw_ok,
                        accepted_iterations=int(counters["accepted_iterations"]),
                        gate_scale=_POSITIVE_SCALE_SINGLE_SURFACE,
                        previous_objective=resumed_J,
                    )
                    if accepted_action.reject:
                        raise ValueError(
                            "accepted_incumbent.x violates the active hardware-search policy "
                            "for the resumed run"
                        )
                    accepted_last_eval = problem.last_evaluation()
                    if accepted_last_eval is None or not math.isfinite(
                        float(accepted_last_eval.value)
                    ):
                        raise ValueError(
                            "accepted_incumbent.x did not produce a finite objective evaluation"
                        )
                    resumed_J = float(accepted_last_eval.value)
                    resumed_rows = (accepted_rows_dict, accepted_hard_dict)
                    resumed_snapshot = problem.snapshot()
                finally:
                    problem.restore(accepted_snap_before)
            alm_bf_nested = alm_payload.get("best_feasible")
            if alm_bf_nested is not None:
                if not isinstance(alm_bf_nested, Mapping) or "x" not in alm_bf_nested:
                    raise ValueError("alm.best_feasible must be null or a mapping with 'x'")
                alm_bf_x = _checked_dof_vector(
                    "alm.best_feasible.x",
                    np.asarray(alm_bf_nested["x"], dtype=np.float64),
                    len(problem.dof_names),
                )
                alm_bf_snap = problem.snapshot()
                try:
                    alm_bf_raw = problem.evaluate_alm_raw(alm_bf_x)
                    if alm_bf_raw.rejected:
                        raise ValueError(
                            "alm.best_feasible.x does not evaluate cleanly for the resumed problem"
                        )
                    alm_bf_thresholds = {
                        str(k): float(v) for k, v in alm_bf_raw.thresholds.items()
                    }
                    alm_bf_resolved = constraint_table.resolve_rows(
                        "single_stage", alm_bf_raw.row_names, alm_bf_thresholds
                    )
                    alm_bf_hard_arr = np.asarray(alm_bf_raw.hard_values, dtype=np.float64)
                    alm_bf_scales_arr = np.asarray(alm_bf_resolved.scales, dtype=np.float64)
                    if not (
                        np.all(np.isfinite(alm_bf_hard_arr))
                        and np.all(np.isfinite(alm_bf_scales_arr))
                        and np.all(alm_bf_scales_arr > 0.0)
                    ):
                        raise ValueError(
                            "alm.best_feasible.x produced non-finite constraints or scales"
                        )
                    alm_bf_hard_max_norm = float(
                        np.max(
                            np.maximum(alm_bf_hard_arr / alm_bf_scales_arr, 0.0),
                            initial=0.0,
                        )
                    )
                    if alm_bf_hard_max_norm > float(prepared.controls.feasibility_tol):
                        raise ValueError(
                            "alm.best_feasible.x violates feasibility_tol "
                            f"({alm_bf_hard_max_norm:.3e} > {float(prepared.controls.feasibility_tol):.3e}) "
                            "for the resumed problem"
                        )
                finally:
                    problem.restore(alm_bf_snap)
            accepted_scales = _scales_from_thresholds(problem, accepted_thresholds)
            resumed_dJ = np.zeros(len(problem.dof_names), dtype=np.float64)
        else:
            raw = problem.evaluate_alm_raw(resumed_accepted_x)
            if raw.rejected:
                raise ValueError(
                    "accepted_incumbent.x does not solve for the resumed problem"
                )
            resumed_snapshot = problem.snapshot()
            thresholds_from_raw = {
                str(key): float(value) for key, value in raw.thresholds.items()
            }
            current_scales = _scales_from_thresholds(problem, thresholds_from_raw)
            for row in row_names:
                stored_value = stored_scale_values[row]
                current_value = float(current_scales[row])
                if (
                    np.float64(stored_value).tobytes()
                    != np.float64(current_value).tobytes()
                ):
                    raise ValueError(
                        f"realized_scales differs for row {row!r}: stored "
                        f"{stored_value!r}, now {current_value!r}"
                    )
            _row_values, hard_values = _row_dicts_from_raw(raw)
            resumed_rows = (None, hard_values)
            resumed_evaluation = problem.last_evaluation()
            if resumed_evaluation is None:
                raise ValueError("the resumed problem has no evaluation to read")
            resumed_J = float(resumed_evaluation.value)
            resumed_dJ = np.asarray(
                resumed_evaluation.grad, dtype=np.float64
            ).copy()
            accepted_thresholds = thresholds_from_raw
            accepted_scales = current_scales
    else:
        fresh_evaluation = problem.last_evaluation()
        if fresh_evaluation is None or fresh_evaluation.hard_row_values is None:
            problem.value_and_grad(initial_x, with_hard_rows=True)
            fresh_evaluation = problem.last_evaluation()
        if fresh_evaluation is None:
            raise ValueError("the built problem has no initial evaluation")
        if fresh_evaluation.hard_row_values is None:
            raise RuntimeError("the initial evaluation did not record hard row values")
        if (
            not math.isfinite(float(fresh_evaluation.value))
            or not np.all(
                np.isfinite(np.asarray(fresh_evaluation.grad, dtype=np.float64))
            )
            or any(
                not math.isfinite(float(value))
                for value in fresh_evaluation.hard_row_values.values()
            )
            or any(
                not math.isfinite(float(value))
                for value in fresh_evaluation.thresholds.values()
            )
        ):
            raise ValueError("the initial evaluation is not finite")
        resumed_rows = (
            None,
            {
                str(name): float(value)
                for name, value in fresh_evaluation.hard_row_values.items()
            },
        )
        resumed_snapshot = problem.snapshot()
        initial_report = problem.last_surface_solve
        resumed_J = float(fresh_evaluation.value)
        resumed_dJ = np.asarray(
            fresh_evaluation.grad, dtype=np.float64
        ).copy()
        initial_J = resumed_J
        accepted_thresholds = {
            str(name): float(value)
            for name, value in fresh_evaluation.thresholds.items()
        }
        accepted_scales = _scales_from_thresholds(problem, accepted_thresholds)

    resumed_best_feasible: _BestFeasibleIncumbent | None = None
    if resume_checkpoint is not None and resume_checkpoint.get("best_feasible") is not None:
        bf_payload = resume_checkpoint["best_feasible"]
        bf_x = _checked_dof_vector(
            "best_feasible.x",
            np.asarray(bf_payload["x"], dtype=np.float64),
            len(problem.dof_names),
        )
        bf_row_names = tuple(problem.alm_row_names())
        bf_before_snap = problem.snapshot()
        try:
            bf_raw = problem.evaluate_alm_raw(bf_x)
            if bf_raw.rejected:
                raise ValueError(
                    "checkpoint best_feasible.x does not evaluate cleanly for the resumed problem"
                )
            bf_live_rows, bf_live_hard = _row_dicts_from_raw(bf_raw)
            bf_checks, bf_opt_checks, _bf_hw_ok, bf_all_ok = (
                _all_active_hard_rows_feasible(bf_live_hard, bf_row_names)
            )
            if not bf_all_ok:
                raise ValueError(
                    "checkpoint best_feasible.x violates an active hard constraint "
                    "for the resumed problem"
                )
            bf_live_snap = problem.snapshot()
            bf_last_eval = problem.last_evaluation()
            if bf_last_eval is None or not math.isfinite(float(bf_last_eval.value)):
                raise ValueError(
                    "checkpoint best_feasible.x did not produce a finite objective evaluation"
                )
            bf_live_obj_J = float(bf_last_eval.value)
            bf_live_metric = (
                float(bf_raw.base_value)
                if str(resume_checkpoint["constraint_method"]) == "alm"
                else bf_live_obj_J
            )
            bf_stored_obj_J = float(bf_payload["objective_J"])
            bf_stored_metric = float(bf_payload["metric"])
            if not math.isclose(bf_stored_obj_J, bf_live_obj_J, rel_tol=1e-6, abs_tol=1e-8):
                raise ValueError(
                    "checkpoint best_feasible.objective_J disagrees with recomputed evaluation"
                )
            if not math.isclose(bf_stored_metric, bf_live_metric, rel_tol=1e-6, abs_tol=1e-8):
                raise ValueError(
                    "checkpoint best_feasible.metric disagrees with recomputed evaluation"
                )
        finally:
            problem.restore(bf_before_snap)
        resumed_best_feasible = _BestFeasibleIncumbent(
            x=bf_x.copy(),
            objective_J=bf_live_obj_J,
            metric=bf_live_metric,
            snapshot=bf_live_snap,
            row_values=(
                bf_live_rows
                if str(resume_checkpoint["constraint_method"]) == "alm"
                else None
            ),
            hard_values=bf_live_hard,
            checks=dict(bf_checks),
            optional_checks=dict(bf_opt_checks),
            accepted_iteration=int(bf_payload["accepted_iteration"]),
        )

    accepted_iterations = int(counters["accepted_iterations"])
    if resume_checkpoint is None:
        requested_maxiter = int(args.maxiter)
        runtime_maxiter = int(args.maxiter)
        process_budget = int(args.maxiter)
        runtime_inner_maxiter = int(args.maxiter)
        alm_inner_process_budget = int(args.maxiter)
        trace_start_index = 0
        resume_existing = False
    else:
        requested_maxiter = int(args.maxiter)
        continuation = args.resume_solver_continuation_maxiter
        prior_inner = (
            int(resume_checkpoint["alm"]["resume_policy"]["total_inner_iterations"])
            if str(resume_checkpoint["constraint_method"]) == "alm"
            else accepted_iterations
        )
        if continuation is not None:
            process_budget = _int_value(
                "--resume-solver-continuation-maxiter", continuation, 1, None
            )
            alm_inner_process_budget = process_budget
        else:
            if int(resume_checkpoint["runtime_maxiter"]) > requested_maxiter:
                raise ValueError(
                    "checkpoint runtime_maxiter exceeds --maxiter without "
                    "--resume-solver-continuation-maxiter"
                )
            if int(resume_checkpoint["runtime_inner_maxiter"]) > requested_maxiter:
                raise ValueError(
                    "checkpoint runtime_inner_maxiter exceeds --maxiter without "
                    "--resume-solver-continuation-maxiter"
                )
            process_budget = int(resume_checkpoint["remaining_maxiter"])
            alm_inner_process_budget = int(resume_checkpoint["remaining_inner_maxiter"])
        runtime_maxiter = accepted_iterations + process_budget
        runtime_inner_maxiter = prior_inner + alm_inner_process_budget
        trace_start_index = int(resume_checkpoint["trace_next_index"])
        resume_existing = True

    output_root.mkdir(parents=True, exist_ok=True)
    trace = _TraceWriter(
        output_root / "evaluation_trace.jsonl",
        start_index=trace_start_index,
        resume_existing=resume_existing,
    )
    # Re-evaluate the native statistics baseline after all set-up solves.  For a
    # resumed run, the preflight evaluate_alm_raw above is a set-up solve.
    stats_start = _stats_snapshot(problem.boozer_surface)
    context = _RunContext(
        prepared=prepared,
        problem=problem,
        packet_x=initial_x.copy(),
        counters=counters,
        restored_counters=restored_counters,
        trace=trace,
        stats_start=stats_start,
        initial_report=initial_report,
        output_root=output_root,
        requested_maxiter=requested_maxiter,
        runtime_maxiter=runtime_maxiter,
        process_budget=process_budget,
        runtime_inner_maxiter=runtime_inner_maxiter,
        alm_inner_process_budget=alm_inner_process_budget,
        accepted_x=resumed_accepted_x.copy(),
        accepted_snapshot=resumed_snapshot,
        accepted_J=float(resumed_J),
        accepted_dJ=resumed_dJ,
        accepted_rows=resumed_rows,
        accepted_thresholds=accepted_thresholds,
        accepted_scales=accepted_scales,
        initial_objective_J=float(initial_J),
        initial_volume=float(initial_volume),
        best_feasible=resumed_best_feasible,
        latest_alm_payload=(
            None
            if resume_checkpoint is None or resume_checkpoint.get("alm") is None
            else dict(resume_checkpoint["alm"])
        ),
        step_cap_chunks=[],
        init_only=bool(args.init_only),
    )
    return context, resume_x0_override


def _write_best_feasible_artifacts(context: _RunContext) -> None:
    """Write ``best_feasible/`` packet and its row/check summary if an incumbent exists.

    The problem is temporarily restored to the best hard-feasible incumbent to
    serialize its exact coils and solved Boozer surface as a schema-1 resume
    packet, then restored to the final state. ``best_feasible_results.json``
    records the hard row values and the eight core check booleans plus any
    optional keep-out/vessel checks; ALM runs also record the signed surrogate
    row values in ``row_values`` (penalty runs omit them, as the donor writes
    no signed row map for penalty).

    Args:
        context (_RunContext): Run context holding the incumbent and live problem.
    """
    incumbent = context.best_feasible
    if incumbent is None:
        return
    final_snapshot = context.problem.snapshot()
    try:
        context.problem.restore(incumbent.snapshot)
        target = context.output_root / "best_feasible"
        target.mkdir(parents=True, exist_ok=True)
        result = context.problem.boozer_surface.res or {}
        iota = _real_value("best feasible surface iota", result["iota"])
        G = _real_value("best feasible surface G", result["G"])
        handoff.write_resume_packet(
            target,
            biot_savart=context.problem.biot_savart,
            boozer_surface=context.problem.boozer_surface,
            iota=iota,
            G=G,
            fields=_packet_fields_for_write(context.prepared, context.problem),
            stem="single_stage",
            device=context.prepared.device,
        )
        summary: dict[str, object] = {
            "accepted_iteration": int(incumbent.accepted_iteration),
            "objective_J": float(incumbent.objective_J),
        }
        if incumbent.row_values is not None:
            summary["row_values"] = {
                str(key): float(incumbent.row_values[key])
                for key in sorted(incumbent.row_values)
            }
        summary.update(
            {
                "hard_row_values": {
                    str(key): float(incumbent.hard_values[key])
                    for key in sorted(incumbent.hard_values)
                },
                "checks": {
                    str(key): bool(incumbent.checks[key])
                    for key in sorted(incumbent.checks)
                },
                "optional_checks": {
                    str(key): bool(incumbent.optional_checks[key])
                    for key in sorted(incumbent.optional_checks)
                },
                "hard_feasible": True,
            }
        )
        _write_json_atomic(target / "best_feasible_results.json", summary)
    finally:
        context.problem.restore(final_snapshot)


def _finalize_results(
    context: _RunContext,
    *,
    optimizer_success: bool,
    termination_message: str,
    optimizer_status: object,
    extra_results: Mapping[str, object],
    write_artifacts: bool,
) -> None:
    """Restore the final state, run the off-grid gate, write artifacts and results.

    The off-grid flux-surface gate is fail-closed: a failed or non-finite gate
    makes ``FINAL_FEASIBILITY_OK`` false. Final artifacts are the root
    ``biot_savart_opt.json``, ``final_packet/`` schema-1 resume packet,
    ``best_feasible/`` when an incumbent exists, and the atomic ``results.json``
    combining driver keys, counters, keep-out fields, resume-packet fields and
    method-specific ALM fields. For ``--init-only`` only ``results.json`` is
    written after the evaluation trace.

    Args:
        context (_RunContext): Mutable run context at the final accepted state.
        optimizer_success (bool): Raw optimizer success flag.
        termination_message (str): Explicit termination reason or message.
        optimizer_status (object): Optional optimizer status code.
        extra_results (Mapping[str, object]): ALM or penalty-specific results keys.
        write_artifacts (bool): Whether to write packets, coils and best-feasible
            artifacts in addition to ``results.json``.
    """
    prepared = context.prepared
    args = prepared.args
    context.problem.restore(context.accepted_snapshot)
    gate = single_stage_objectives.offgrid_flux_surface_gate(
        context.problem, args.offgrid_flux_surface_max_bn_over_b
    )
    if context.accepted_rows is None:
        context.accepted_rows = (None, {})
    _row_values, hard_values = context.accepted_rows
    checks, optional_checks, hardware_ok, all_rows_ok = _all_active_hard_rows_feasible(
        hard_values, context.problem.alm_row_names()
    )
    final_result = context.problem.boozer_surface.res or {}
    final_iota = float(final_result["iota"])
    final_volume = float(context.problem.boozer_surface.surface.volume())
    final_max_curvature = _max_banana_curvature(context.problem, prepared.packet)
    keepout_fields = keepout.keepout_results_fields(
        prepared.loaded_keepout, context.problem.hardware_keepout_objective()
    )
    gate_value = gate.max_bn_over_b
    results: dict[str, object] = {
        "INIT_ONLY": bool(context.init_only),
        "CONSTRAINT_METHOD": str(args.constraint_method),
        "WOUT_CONVENTION": str(prepared.wout_convention),
        "WOUT_OFF_SPEC": bool(prepared.wout_off_spec),
        "OFF_SPEC_RUN": bool(prepared.off_spec_reasons),
        "OFF_SPEC_REASONS": list(prepared.off_spec_reasons),
        "OPTIMIZER_SUCCESS": bool(optimizer_success),
        "TERMINATION_MESSAGE": str(termination_message),
        "OPTIMIZER_STATUS": _jsonable(optimizer_status),
        "INITIAL_OBJECTIVE_J": float(context.initial_objective_J),
        "FINAL_OBJECTIVE_J": float(context.accepted_J),
        "INITIAL_IOTA": float(prepared.packet.iota),
        "FINAL_IOTA": float(final_iota),
        "INITIAL_VOLUME": float(context.initial_volume),
        "FINAL_VOLUME": float(final_volume),
        "FINAL_MAX_CURVATURE": float(final_max_curvature),
        "HARDWARE_CONSTRAINTS_OK": bool(hardware_ok),
        "HARD_CHECK_VALUES": {
            str(name): bool(checks[name]) for name in sorted(checks)
        },
        "OPTIONAL_HARD_CHECK_VALUES": {
            str(name): bool(optional_checks[name]) for name in sorted(optional_checks)
        },
        "OFFGRID_FLUX_SURFACE_GATE_PASSED": bool(gate.passed),
        "OFFGRID_FLUX_SURFACE_MAX_BN_OVER_B": (
            float(gate_value) if math.isfinite(float(gate_value)) else None
        ),
        "FINAL_FEASIBILITY_OK": bool(all_rows_ok and gate.passed),
        "BEST_FEASIBLE_AVAILABLE": bool(context.best_feasible is not None),
        "BOOZER_CHORD_NEWTON_WARMSTART": bool(
            prepared.settings.chord_newton_warmstart
        ),
        "BOOZER_CHORD_ABORT_REASONS": {
            reason: int(context.counters["boozer_chord_abort_reasons"][reason])
            for reason in CHORD_NEWTON_ABORT_REASONS
        },
    }
    for counter_name, result_key in _COUNTER_RESULT_KEYS:
        results[result_key] = int(context.counters[counter_name])
    results.update(keepout_fields)
    results.update(handoff.resume_packet_results_fields(prepared.packet))
    results.update(extra_results)
    results = _jsonable(results)
    if not isinstance(results, dict):
        raise ValueError("results payload must be a JSON object")

    if write_artifacts:
        _write_optimizable_atomic(
            context.problem.biot_savart, context.output_root / "biot_savart_opt.json"
        )
        context.write_checkpoint_packet(context.output_root / "final_packet")
        _write_best_feasible_artifacts(context)
    _write_json_atomic(context.output_root / "results.json", results)


def _run_init_only(context: _RunContext) -> int:
    """Evaluate once at the packet state, write trace and results, and return.

    The single evaluation records row values, chord-Newton deltas, counters and
    one evaluation-trace line. The off-grid gate is still measured for the
    result record, but no optimization packet or best-feasible artifact is
    created.

    Args:
        context (_RunContext): Run context initialised at the packet state.

    Returns:
        int: Always 0 for a completed init-only run.
    """
    problem = context.problem
    x = problem.x.copy()
    raw = problem.evaluate_alm_raw(x)
    report = problem.last_surface_solve
    solve_ok = _surface_solve_ok(report)
    _record_surface_attempt(context.counters, success=solve_ok)
    if not solve_ok:
        _increment_counter(context.counters, "surface_solve_rejects")
        _increment_counter(context.counters, "invalid_state_rejects_total")
        rejection_reason: str | None = "surface_solve"
    elif raw.rejected:
        rejection_reason = "nonfinite_evaluation"
        _increment_counter(context.counters, "nonfinite_evaluation_rejects")
        _increment_counter(context.counters, "invalid_state_rejects_total")
    else:
        rejection_reason = None
    chord_hits, lbfgs_fallbacks, abort = _record_chord_counters(
        context.counters, report
    )
    context.trace.write_entry(
        accepted=bool(solve_ok and not raw.rejected),
        rejection_reason=rejection_reason,
        surface_solve_success=solve_ok,
        chord_hits=chord_hits,
        lbfgs_fallbacks=lbfgs_fallbacks,
        abort_reasons=abort,
    )
    if solve_ok and not raw.rejected:
        evaluation = problem.last_evaluation()
        if evaluation is None:
            raise RuntimeError("the init-only evaluation has no public readout")
        context.accepted_x = x.copy()
        context.accepted_snapshot = problem.snapshot()
        context.accepted_J = float(evaluation.value)
        context.accepted_dJ = np.asarray(
            evaluation.grad, dtype=np.float64
        ).copy()
        context.accepted_rows = _row_dicts_from_raw(raw)
        context.accepted_thresholds = {
            str(key): float(value) for key, value in raw.thresholds.items()
        }
        context.accepted_scales = _scales_from_thresholds(
            problem, context.accepted_thresholds
        )
    _verify_trace_and_counters(
        trace=context.trace,
        counters=context.counters,
        restored_counters=context.restored_counters,
        boozer_surface=problem.boozer_surface,
        stats_start=context.stats_start,
    )
    optimizer_success = bool(solve_ok and not raw.rejected)
    _finalize_results(
        context,
        optimizer_success=optimizer_success,
        termination_message="init_only",
        optimizer_status=None,
        extra_results={},
        write_artifacts=False,
    )
    return 0


def _run_penalty(context: _RunContext) -> int:
    """Run the soft-penalty L-BFGS-B search and finalize the run.

    The search policy wraps the problem, optional displacement-capped chunks
    call the module-level ``minimize`` with the search (or coordinate map)
    bound method, and each accepted callback updates incumbents and checkpoints.
    A zero process budget skips ``minimize`` and records an exhausted budget.
    If every attempted surface solve failed, the run finishes with the explicit
    ``surface_solve_failed`` termination message and the packet state accepted.

    Args:
        context (_RunContext): Mutable run context.

    Returns:
        int: 0 for a completed run.
    """
    prepared = context.prepared
    args = prepared.args
    problem = context.problem
    scaling: _SingleStageDofScaling | None = None
    if float(args.penalty_max_step_displacement_mm) > 0.0:
        scaling = _build_problem_dof_scaling(problem, context.packet_x.copy())
    search = _SearchStep(
        problem=problem,
        packet=prepared.packet,
        settings=prepared.settings,
        args=args,
        counters=context.counters,
        trace=context.trace,
        accepted_x=context.accepted_x,
        accepted_snapshot=context.accepted_snapshot,
        accepted_J=context.accepted_J,
        accepted_dJ=context.accepted_dJ,
        on_accepted=lambda **kwargs: _record_acceptance(context, **kwargs),
    )

    def search_accept_callback(xk: np.ndarray) -> None:
        search.accept_callback(xk)
        context.accepted_x = search.accepted_x.copy()
        context.accepted_snapshot = search.accepted_snapshot
        context.accepted_J = search.accepted_J
        context.accepted_dJ = search.accepted_dJ.copy()

    if context.process_budget <= 0:
        optimizer_success = False
        termination_message = "maxiter_zero"
        optimizer_status = None
    else:
        result = _run_penalty_minimize(
            search=search,
            x0=context.accepted_x.copy(),
            maxiter=context.process_budget,
            args=args,
            scaling=scaling,
            callback=search_accept_callback,
        )
        optimizer_status = getattr(result, "status", None)
        optimizer_success = bool(getattr(result, "success", False))
        termination_message = str(getattr(result, "message", "penalty_complete"))
        if getattr(result, "nit", 0) is not None and not int(getattr(result, "nit", 0)):
            if not optimizer_success and str(termination_message).strip() in ("ABNORMAL:", "ABNORMAL"):
                termination_message = "ABNORMAL: empty SciPy L-BFGS-B task"
        restored = context.restored_counters
        invalid_accepts_delta = int(
            context.counters["optimizer_invalid_accepts_total"]
        ) - int(restored["optimizer_invalid_accepts_total"])
        solve_attempts_delta = int(
            context.counters["surface_solve_attempts"]
        ) - int(restored["surface_solve_attempts"])
        solve_successes_delta = int(
            context.counters["surface_solve_successes"]
        ) - int(restored["surface_solve_successes"])
        nonfinite_rejects_delta = int(
            context.counters["nonfinite_evaluation_rejects"]
        ) - int(restored["nonfinite_evaluation_rejects"])
        accepted_delta = int(context.counters["accepted_iterations"]) - int(
            restored["accepted_iterations"]
        )
        if optimizer_status == 99 and invalid_accepts_delta > 0:
            optimizer_success = False
            termination_message = (
                "optimizer_invalid_accept: optimizer accepted a candidate "
                "that was not the last successful trial"
            )
        if solve_attempts_delta > 0 and solve_successes_delta == 0:
            optimizer_success = False
            termination_message = "surface_solve_failed: every trial failed the surface solve"
        elif (
            nonfinite_rejects_delta > 0
            and accepted_delta == 0
            and (
                nonfinite_rejects_delta >= solve_successes_delta
                or (
                    not optimizer_success
                    and nonfinite_rejects_delta >= max(solve_successes_delta - 1, 1)
                )
            )
        ):
            optimizer_success = False
            termination_message = (
                "nonfinite_evaluation: every solved trial produced non-finite values"
            )
        if accepted_delta == 0:
            context.accepted_x = search.accepted_x.copy()
            context.accepted_snapshot = search.accepted_snapshot
            context.accepted_J = search.accepted_J
            context.accepted_dJ = search.accepted_dJ.copy()
        if scaling is not None:
            context.step_cap_chunks = list(search._step_cap_chunks)
    context.problem.restore(context.accepted_snapshot)
    _verify_trace_and_counters(
        trace=context.trace,
        counters=context.counters,
        restored_counters=context.restored_counters,
        boozer_surface=problem.boozer_surface,
        stats_start=context.stats_start,
    )
    context.write_solver_checkpoint()
    extra_results: dict[str, object] = {}
    if scaling is not None:
        extra_results["PENALTY_STEP_CAP"] = {
            "radius_mm": float(args.penalty_max_step_displacement_mm),
            "chunk_maxiter": int(_PENALTY_STEP_CAP_CHUNK_MAXITER),
            "chunks": _jsonable(context.step_cap_chunks),
        }
    _finalize_results(
        context,
        optimizer_success=optimizer_success,
        termination_message=termination_message,
        optimizer_status=optimizer_status,
        extra_results=extra_results,
        write_artifacts=True,
    )
    return 0


def _alm_controls_for_resume(
    controls: alm_adapter.AlmControls,
    context: _RunContext,
) -> alm_adapter.AlmControls:
    """Return controls carrying this process's unspent (or extended) inner budget."""
    return dataclasses.replace(controls, maxiter=int(context.alm_inner_process_budget))


def _run_alm(
    context: _RunContext,
    resume_x0_override: np.ndarray | None,
) -> int:
    """Run the ALM adapter and finalize the run.

    Every adapter evaluation is wrapped to count the surface solve, chord
    deltas and one trace line; adapter acceptance marks the matching line and
    promotes the accepted state. Outer-boundary checkpoints write the atomic
    solver checkpoint and the adapter partial state, and resume passes the
    stored ``alm`` payload back to ``alm_adapter.run_alm``. The geometric DOF
    scale is built once at the packet start state when the mesh step limit is
    positive, reproducing the same coordinate system across a resume.

    Args:
        context (_RunContext): Mutable run context.
        resume_x0_override (np.ndarray | None): Stored adapter boundary DOF
            vector for an ALM resume, or None for a fresh run.

    Returns:
        int: 0 for a completed run.
    """
    prepared = context.prepared
    problem = context.problem
    counters = context.counters
    trace = context.trace
    dof_scale: np.ndarray | None = None
    if float(prepared.controls.max_step_displacement_mm) > 0.0:
        scaling = _build_problem_dof_scaling(problem, context.packet_x.copy())
        dof_scale = np.array(scaling.scale, dtype=np.float64, copy=True)

    if resume_x0_override is not None:
        x0 = resume_x0_override.copy()
    else:
        x0 = context.accepted_x.copy()

    search = _SearchStep(
        problem=problem,
        packet=prepared.packet,
        settings=prepared.settings,
        args=prepared.args,
        counters=counters,
        trace=trace,
        accepted_x=context.accepted_x,
        accepted_snapshot=context.accepted_snapshot,
        accepted_J=context.accepted_J,
        accepted_dJ=context.accepted_dJ,
        on_accepted=lambda **kwargs: None,
    )
    cache: OrderedDict[bytes, _AlmPoint] = OrderedDict()
    last_successful_point: _AlmPoint | None = None
    pending_resume_snapshot = resume_x0_override is not None

    def sync_search_accepted() -> None:
        search.adopt_accepted_state(
            x=context.accepted_x,
            snapshot=context.accepted_snapshot,
            J=context.accepted_J,
            dJ=context.accepted_dJ,
        )

    def remember_point(point: _AlmPoint) -> None:
        nonlocal last_successful_point
        key = point.x.tobytes()
        cache[key] = point
        cache.move_to_end(key)
        while len(cache) > _ALM_EVALUATION_CACHE_LIMIT:
            cache.popitem(last=False)
        if not point.raw.rejected and _surface_solve_ok(point.report):
            last_successful_point = point

    def lookup_point(key: bytes) -> _AlmPoint | None:
        point = cache.get(key)
        if point is not None:
            cache.move_to_end(key)
            return point
        if (
            last_successful_point is not None
            and last_successful_point.x.tobytes() == key
        ):
            return last_successful_point
        return None

    def evaluate_alm(x: np.ndarray) -> alm_adapter.RawEvaluation:
        nonlocal pending_resume_snapshot
        checked = _checked_dof_vector("x", x, len(problem.dof_names))
        outcome = search.evaluate_alm_outcome(checked)
        raw = outcome.raw
        if raw is None:
            raise RuntimeError("ALM trial outcome lacks a RawEvaluation")
        if (
            pending_resume_snapshot
            and outcome.accepted
            and outcome.x.tobytes() == context.accepted_x.tobytes()
        ):
            context.accepted_snapshot = outcome.snapshot
            if (
                outcome.row_values is not None
                and outcome.hard_values is not None
            ):
                context.accepted_rows = (
                    dict(outcome.row_values),
                    dict(outcome.hard_values),
                )
            context.accepted_thresholds = dict(outcome.thresholds)
            pending_resume_snapshot = False
            sync_search_accepted()
        remember_point(_alm_point_from_outcome(problem=problem, outcome=outcome))
        return raw

    def alm_accepted(x: np.ndarray, terms: alm_adapter.AugmentedTerms) -> None:
        del terms
        x_array = _checked_dof_vector("x", x, len(problem.dof_names))
        point = lookup_point(x_array.tobytes())
        if point is None:
            raise RuntimeError("ALM accepted a point that has no recorded evaluation")
        trace.mark_accepted(point.trace_index)
        _update_accepted_from_point(context, point)
        _increment_counter(counters, "accepted_iterations")
        context.accepted_x = x_array.copy()
        _record_acceptance(
            context,
            x=x_array,
            J=point.full_value,
            dJ=point.full_grad,
            snapshot=context.accepted_snapshot,
            row_values=point.row_values,
            hard_values=point.hard_values,
            thresholds=point.thresholds,
            metric=point.raw.base_value,
        )
        sync_search_accepted()
        if int(counters["accepted_iterations"]) >= int(context.runtime_maxiter):
            raise alm_adapter.ProcessBudgetExhausted(
                "accepted_iterations reached runtime_maxiter"
            )

    def alm_outer_boundary(checkpoint: alm_adapter.AlmCheckpoint) -> None:
        payload = _jsonable(checkpoint.payload)
        if not isinstance(payload, Mapping):
            raise ValueError("ALM checkpoint payload must be a mapping")
        context.latest_alm_payload = dict(payload)
        boundary_x_value = payload.get("x")
        if isinstance(boundary_x_value, list):
            boundary_x = np.asarray(boundary_x_value, dtype=np.float64)
            if boundary_x.size == len(problem.dof_names) and np.all(
                np.isfinite(boundary_x)
            ):
                point = lookup_point(boundary_x.tobytes())
                if point is not None and not point.raw.rejected and _surface_solve_ok(point.report):
                    _update_accepted_from_point(context, point)
                    sync_search_accepted()
        context.write_solver_checkpoint()
        alm_adapter.write_alm_partial_state(context.output_root, checkpoint)

    def restore_alm_state(state: object) -> None:
        problem.restore(state)
        search.adopt_accepted_state(
            x=problem.x,
            snapshot=state,
            J=search.accepted_J,
            dJ=search.accepted_dJ,
        )

    if context.alm_inner_process_budget <= 0 or context.process_budget <= 0:
        context.problem.restore(context.accepted_snapshot)
        _verify_trace_and_counters(
            trace=trace,
            counters=counters,
            restored_counters=context.restored_counters,
            boozer_surface=problem.boozer_surface,
            stats_start=context.stats_start,
        )
        zero_snap_before = problem.snapshot()
        try:
            zero_raw = problem.evaluate_alm_raw(context.accepted_x)
            if zero_raw.rejected:
                raise RuntimeError(
                    "restored accepted_incumbent.x failed evaluation on zero-budget ALM exit"
                )
            zero_rows_dict, zero_hard_dict = _row_dicts_from_raw(zero_raw)
            zero_thresholds = {
                str(name): float(val) for name, val in zero_raw.thresholds.items()
            }
            zero_resolved = constraint_table.resolve_rows(
                "single_stage", zero_raw.row_names, zero_thresholds
            )
            zero_last_eval = problem.last_evaluation()
            if zero_last_eval is None or not math.isfinite(float(zero_last_eval.value)):
                raise RuntimeError(
                    "restored accepted_incumbent.x did not produce a finite objective on zero-budget ALM exit"
                )
            zero_raw_values = [float(v) for v in np.asarray(zero_raw.values, dtype=np.float64)]
            zero_norm_values = [
                float(v)
                for v in np.asarray(zero_raw.values, dtype=np.float64)
                / np.asarray(zero_resolved.scales, dtype=np.float64)
            ]
            context.accepted_J = float(zero_last_eval.value)
            context.accepted_rows = (zero_rows_dict, zero_hard_dict)
            context.accepted_thresholds = zero_thresholds
            context.accepted_scales = {
                str(name): float(scale)
                for name, scale in zip(zero_raw.row_names, zero_resolved.scales)
            }
            context.accepted_snapshot = problem.snapshot()
        finally:
            problem.restore(zero_snap_before)
        context.problem.restore(context.accepted_snapshot)
        zero_budget_extra: dict[str, object] = {
            "ALM_SCHEMA_VERSION": alm_adapter.ALM_SCHEMA_VERSION,
            "ALM_SCALE_RULES_DIGEST": constraint_table.scale_rules_digest("single_stage"),
            "ALM_SUCCESS": False,
            "ALM_CONVERGED_TO_TOLERANCES": False,
            "ALM_TERMINATION_REASON": "process_budget_exhausted",
            "ALM_SOLVER_TERMINATION_REASON": "process_budget_exhausted",
            "ALM_RESTORED_BEST_FEASIBLE": False,
            "ALM_CONSTRAINT_NAMES": list(zero_raw.row_names),
            "ALM_CONSTRAINT_SCALES": [float(v) for v in zero_resolved.scales],
            "ALM_CONSTRAINT_SCALE_SOURCES": list(zero_resolved.sources),
            "ALM_RAW_CONSTRAINT_VALUES": zero_raw_values,
            "ALM_NORMALIZED_CONSTRAINT_VALUES": zero_norm_values,
            "ALM_BEST_FEASIBLE_X": None,
        }
        payload = context.latest_alm_payload
        if isinstance(payload, Mapping):
            rp = payload.get("resume_policy")
            if isinstance(rp, Mapping):
                zero_budget_extra["ALM_OUTER_ITERATIONS"] = int(
                    rp.get("completed_outer_iterations", 0)
                )
                zero_budget_extra["ALM_NIT"] = int(rp.get("total_inner_iterations", 0))
            zero_budget_extra["ALM_UNUSABLE_EVALUATIONS"] = int(
                payload.get("unusable_evaluations", 0)
            )
            zero_budget_extra["ALM_USABLE_EVALUATIONS_AWAY_FROM_X0"] = int(
                payload.get("usable_evaluations_away_from_x0", 0)
            )
            history_list = payload.get("history")
            zero_budget_extra["ALM_HISTORY_LENGTH"] = (
                len(history_list) if isinstance(history_list, list) else 0
            )
            bf_payload_alm = payload.get("best_feasible")
            if isinstance(bf_payload_alm, Mapping) and isinstance(bf_payload_alm.get("x"), list):
                zero_budget_extra["ALM_BEST_FEASIBLE_X"] = [
                    float(v) for v in bf_payload_alm["x"]
                ]
            for src_key, dst_key in (
                ("multipliers", "ALM_MULTIPLIERS"),
                ("penalty", "ALM_PENALTY"),
            ):
                if src_key in payload:
                    zero_budget_extra[dst_key] = _jsonable(payload[src_key])
        _finalize_results(
            context,
            optimizer_success=False,
            termination_message="process_budget_exhausted",
            optimizer_status=0,
            extra_results=zero_budget_extra,
            write_artifacts=True,
        )
        return 0
    controls = _alm_controls_for_resume(prepared.controls, context)
    alm_problem = alm_adapter.AlmProblem(
        stage="single_stage",
        x0=x0,
        dof_names=problem.dof_names,
        row_names=problem.alm_row_names(),
        evaluate=evaluate_alm,
        snapshot_state=problem.snapshot,
        restore_state=restore_alm_state,
        base_bounds=problem.optimizer_bounds(),
        dof_scale=dof_scale,
    )
    resume_payload = (
        None
        if context.latest_alm_payload is None
        else dict(context.latest_alm_payload)
    )
    callbacks = alm_adapter.AlmCallbacks(
        on_accepted=alm_accepted,
        on_outer_boundary=alm_outer_boundary,
        on_inner_iterate=None,
    )
    outcome = alm_adapter.run_alm(
        alm_problem,
        controls,
        callbacks=callbacks,
        resume=resume_payload,
    )
    final_x = _checked_dof_vector(
        "outcome.x", outcome.x, len(problem.dof_names)
    )
    final_point = lookup_point(final_x.tobytes())
    if final_point is None:
        if final_x.tobytes() == context.accepted_x.tobytes():
            final_point = None
        else:
            evaluate_alm(final_x)
            final_point = lookup_point(final_x.tobytes())
    if final_point is not None:
        _update_accepted_from_point(context, final_point)
        sync_search_accepted()
    best_feasible_x = getattr(outcome, "best_feasible_x", None)
    if context.best_feasible is None and best_feasible_x is not None:
        best_array = np.asarray(best_feasible_x, dtype=np.float64)
        candidate = lookup_point(best_array.tobytes())
        if candidate is not None and not candidate.raw.rejected:
            checks, optional_checks, _hardware_ok, feasible = (
                _all_active_hard_rows_feasible(
                    candidate.hard_values, problem.alm_row_names()
                )
            )
            if feasible:
                context.best_feasible = _BestFeasibleIncumbent(
                    x=best_array.copy(),
                    objective_J=float(candidate.full_value),
                    metric=float(candidate.raw.base_value),
                    snapshot=candidate.snapshot,
                    row_values=dict(candidate.row_values),
                    hard_values=dict(candidate.hard_values),
                    checks=dict(checks),
                    optional_checks=dict(optional_checks),
                    accepted_iteration=int(counters["accepted_iterations"]),
                )
    optimizer_success = bool(outcome.success)
    termination_message = str(outcome.termination_reason)
    results_fields = outcome.results_fields()
    optimizer_status = getattr(outcome, "nit", None)
    context.problem.restore(context.accepted_snapshot)
    _verify_trace_and_counters(
        trace=trace,
        counters=counters,
        restored_counters=context.restored_counters,
        boozer_surface=problem.boozer_surface,
        stats_start=context.stats_start,
    )
    _finalize_results(
        context,
        optimizer_success=optimizer_success,
        termination_message=termination_message,
        optimizer_status=optimizer_status,
        extra_results=results_fields,
        write_artifacts=True,
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the single-stage driver and return 0 on a completed run.

    Parses the full single-stage CLI, validates every input through its owner
    before any optimization or output-folder write, builds the packet problem,
    runs init-only, penalty or ALM mode, verifies the fast-path counters and
    writes the final artifacts. A completed run, whether or not it reaches a
    feasible state, returns 0; invalid input raises ``ValueError`` and a
    programming or process failure raises with its explicit status.

    Args:
        argv (Sequence[str] | None): Optional command-line argument list; None
            reads ``sys.argv`` through argparse.

    Returns:
        int: 0 on a completed run.

    Raises:
        ValueError: If the command line or any input violates its contract.
        RuntimeError: If a counter consistency check fails.
    """
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as error:
        if error.code == 0:
            raise
        raise ValueError(
            f"invalid command-line arguments (parser exit code {error.code})"
        ) from None
    prepared = _prepare_run(args)
    problem = single_stage_objectives.build_single_stage_problem(
        prepared.packet, args.equilibrium_path, prepared.settings
    )
    context, resume_x0_override = _initial_context(
        prepared=prepared,
        problem=problem,
        resume_checkpoint=prepared.resume_checkpoint,
    )
    if args.init_only:
        return _run_init_only(context)
    if args.constraint_method == "penalty":
        return _run_penalty(context)
    return _run_alm(context, resume_x0_override)


if __name__ == "__main__":
    raise SystemExit(main())
