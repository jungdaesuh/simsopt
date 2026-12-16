"""The coil-clearance ALM adapter: input contract, algebra, CLI, policy, run and resume."""

import argparse
import ast
import dataclasses
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest

try:
    import simsopt_alm
    from simsopt_alm import ALMSettings, alm_problem_physics
    from simsopt_alm.errors import UnusableEvaluation
    import simsopt_alm.measurement  # noqa: F401
    from simsopt_alm.policy import ALMInnerPlanView
except ModuleNotFoundError:
    simsopt_alm = None
    ALMSettings = None
    alm_problem_physics = None
    UnusableEvaluation = None
    ALMInnerPlanView = None

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "coil_clearance"))

import alm_adapter  # noqa: E402
import constraint_table  # noqa: E402

pytestmark = pytest.mark.skipif(
    not alm_adapter.alm_available(),
    reason="requires optional simsopt-alm with simsopt_alm.measurement",
)

ROW = "coil_coil_spacing"
LIVE_ROW = "lcfs_major_radius"


class _Boom(Exception):
    pass


class _Dofs:
    """A toy stand-in for a base objective: the DOF vector the run moves."""

    def __init__(self, x):
        self.x = np.array(x, dtype=np.float64)
        self.calls = 0


def _problem(x0=(3.0, 2.0), *, stage="single_stage", rows=(ROW,), limit=1.0, f_scale=1.0,
             nan_if=None, reject_if=None, fail_on_call=None, live=False, **fields):
    """min |x|^2 / f_scale subject to limit - x[0] <= 0 (one row per name)."""
    dofs = _Dofs(x0)

    def evaluate(x):
        dofs.x = np.array(x, dtype=np.float64)
        dofs.calls += 1
        if fail_on_call is not None and dofs.calls == fail_on_call:
            raise _Boom("evaluation failed after the DOFs moved")
        # A live threshold follows the DOFs, as a winding-surface cap does.
        threshold = limit + 0.25 * x[1] ** 2 if live else limit
        values = np.full(len(rows), threshold - x[0])
        base = float(x @ x) / f_scale
        if nan_if is not None and nan_if(x):
            base = float("nan")
        rejected = bool(reject_if(x)) if reject_if is not None else False
        return alm_adapter.RawEvaluation(
            base_value=base, base_grad=2.0 * x / f_scale, row_names=tuple(rows), values=values,
            grads=np.tile([-1.0, 0.5 * x[1] if live else 0.0], (len(rows), 1)), hard_values=values,
            dual_update_values=values, thresholds={name: threshold for name in rows}, rejected=rejected,
            diagnostics={"calls": dofs.calls},
        )

    def restore(state):
        dofs.x = np.array(state, dtype=np.float64)

    problem = alm_adapter.AlmProblem(
        stage=stage, x0=np.array(x0, dtype=np.float64), dof_names=("a", "b"), row_names=tuple(rows),
        evaluate=evaluate, snapshot_state=lambda: dofs.x.copy(), restore_state=restore, **fields)
    return problem, dofs


def _parser(stage):
    parser = argparse.ArgumentParser()
    alm_adapter.add_alm_arguments(parser, stage=stage)
    parser.add_argument("--maxiter", type=int, default=200)
    return parser


def _controls(stage="single_stage", argv=()):
    return alm_adapter.alm_controls_from_args(_parser(stage).parse_args(list(argv)), stage=stage)


def _replace(problem, **fields):
    return alm_adapter.AlmProblem(**{**problem.__dict__, **fields})


def _record_evaluations(problem):
    """Wrap ``problem.evaluate``; record each raw call's x bytes and usability."""
    calls = []
    inner = problem.evaluate

    def evaluate(x):
        raw = inner(x)
        finite = bool(np.isfinite(raw.base_value)) and all(
            bool(np.all(np.isfinite(array)))
            for array in (
                raw.base_grad, raw.values, raw.grads, raw.hard_values, raw.dual_update_values,
            )
        )
        calls.append((np.array(x, dtype=np.float64).tobytes(), not raw.rejected and finite))
        return raw

    return _replace(problem, evaluate=evaluate), calls


def _evaluation_counts(calls, x0, projected_x0=None):
    x0_keys = {np.array(x0, dtype=np.float64).tobytes()}
    if projected_x0 is not None:
        x0_keys.add(np.array(projected_x0, dtype=np.float64).tobytes())
    unusable = sum(1 for _key, usable in calls if not usable)
    usable_away = sum(1 for key, usable in calls if usable and key not in x0_keys)
    return unusable, usable_away


def _spy_solver_termination_reason(monkeypatch):
    original = simsopt_alm.minimize_alm
    reasons = []

    def spy(*args, **kwargs):
        result = original(*args, **kwargs)
        reasons.append(result.termination_reason)
        return result

    monkeypatch.setattr(simsopt_alm, "minimize_alm", spy)
    return reasons


def _assert_rejected_before_dofs(problem, dofs, controls, message, resume=None):
    before = dofs.x.copy()
    with pytest.raises(ValueError, match=message):
        alm_adapter.run_alm(problem, controls, resume=resume)
    assert dofs.x.tobytes() == before.tobytes() and dofs.calls == 0


# --- U1c.6: one test per check, each before any DOF moves ----------------------


def test_stage_check():
    problem, dofs = _problem()
    _assert_rejected_before_dofs(_replace(problem, stage="stage3"), dofs, _controls(), "stage")
    # The stage is the first check: it reports before a bad x0 does.
    bad_both = _replace(problem, stage="stage3", x0=np.array([1.0 + 0j, 2.0]))
    _assert_rejected_before_dofs(bad_both, dofs, _controls(), "^stage")


@pytest.mark.parametrize(
    "x0",
    [
        np.array([1.0 + 0j, 2.0]),
        np.array([True, False]),
        np.array([1.0, None], dtype=object),
        np.array(["1.0", "2.0"]),
        np.ones((1, 2)),
        np.array([], dtype=np.float32),
        np.array([], dtype=bool),
        np.array([1.0, np.nan]),
        np.array([1.0, 2.0, 3.0]),
    ],
)
def test_dof_check(x0):
    problem, dofs = _problem()
    _assert_rejected_before_dofs(_replace(problem, x0=x0), dofs, _controls(), "x0|dof_names")


@pytest.mark.parametrize("rows, message", [((), "at least one row"), (["self_distance"], "names"),
                                           ((ROW, ROW), "names"), ((name for name in (ROW,)), "row_names")])
def test_row_check(rows, message):
    problem, dofs = _problem()
    _assert_rejected_before_dofs(_replace(problem, row_names=rows), dofs, _controls(), message)


def test_generator_rows_are_rejected_not_consumed():
    problem, dofs = _problem()
    consumed = []
    rows = (consumed.append(name) or name for name in (ROW,))
    _assert_rejected_before_dofs(_replace(problem, row_names=rows), dofs, _controls(), "row_names")
    assert consumed == []


@pytest.mark.parametrize("dof_scale", [np.array([1.0, 0.0]), np.array([1.0, np.nan]), np.array([1.0]),
                                       np.array([True, True]), np.array([1.0, 2e6])])
def test_scale_check(dof_scale):
    problem, dofs = _problem()
    _assert_rejected_before_dofs(_replace(problem, dof_scale=dof_scale), dofs, _controls(), "dof_scale")


@pytest.mark.parametrize("argv, flag", [(["--alm-distance-smoothing", "0"], "--alm-distance-smoothing"),
                                        (["--alm-curvature-smoothing", "2e6"], "--alm-curvature-smoothing")])
def test_threshold_and_smoothing_check(argv, flag):
    problem, dofs = _problem()
    controls = _controls()
    widths = dict(controls.smoothing)
    key = flag.removeprefix("--alm-").removesuffix("-smoothing")
    widths[key] = float(argv[1])
    bad = alm_adapter.AlmControls(**{**controls.__dict__, "smoothing": widths})
    _assert_rejected_before_dofs(problem, dofs, bad, flag)
    _assert_rejected_before_dofs(_replace(problem, activity_tolerances={ROW: 0.0}), dofs, controls,
                                 "activity_tolerances")
    with pytest.raises(ValueError, match="width"):
        alm_adapter.require_positive_alm_threshold("width", 1e-13)
    assert alm_adapter.require_positive_alm_threshold("width", 1e6) == 1e6


@pytest.mark.parametrize("stage, rows, tolerances, message", [
    ("single_stage", (ROW,), {"max_curvature": 0.25}, "'max_curvature'"),
    ("single_stage", (ROW,), {"no_such_row": 0.25}, "'no_such_row'"),
    ("single_stage", (ROW,), {ROW: 0.0}, ROW),
    ("single_stage", (ROW,), {ROW: -0.25}, ROW),
    ("single_stage", (ROW,), {ROW: float("nan")}, ROW),
    ("stage2", (ROW, "max_curvature"), {ROW: 0.25}, "'max_curvature'"),
])
def test_activity_tolerance_check(stage, rows, tolerances, message):
    problem, dofs = _problem(stage=stage, rows=rows, activity_tolerances=tolerances)
    _assert_rejected_before_dofs(problem, dofs, _controls(stage), f"activity_tolerances.*{message}")


def test_activity_tolerances_are_a_read_only_copy():
    tolerances = {ROW: 0.25}
    problem, dofs = _problem(activity_tolerances=tolerances)
    tolerances[ROW] = 0.0
    assert dict(problem.activity_tolerances) == {ROW: 0.25}
    with pytest.raises(TypeError):
        problem.activity_tolerances[ROW] = 0.0
    # A single-stage row without a key gets the table's fraction of its scale.
    partial, _ = _problem(rows=(ROW, "max_curvature"), activity_tolerances={ROW: 0.25})
    raw = partial.evaluate(np.array([0.5, 0.0]))
    evaluation = alm_adapter._augmented(raw, "single_stage", np.zeros(2), 1.0, {ROW: 0.25})[1]
    fraction = constraint_table.ACTIVITY_TOLERANCE_FRACTION
    assert np.asarray(evaluation["constraint_activity_tolerances"]).tolist() == [0.25, fraction]


def test_failure_after_dofs_moved_restores_and_reraises():
    for error_type in (_Boom, KeyboardInterrupt):
        problem, dofs = _problem(fail_on_call=3 if error_type is _Boom else None)
        if error_type is KeyboardInterrupt:
            def interrupt(x, inner=problem.evaluate):
                result = inner(x)
                if dofs.calls == 3:
                    raise KeyboardInterrupt
                return result
            problem = _replace(problem, evaluate=interrupt)
        before = dofs.x.copy()
        with pytest.raises(error_type):
            alm_adapter.run_alm(problem, _controls())
        assert dofs.calls >= 3 and dofs.x.tobytes() == before.tobytes()


def test_failing_restore_carries_the_original_as_cause():
    problem, dofs = _problem(fail_on_call=3)

    def broken_restore(state):
        raise OSError("restore failed")

    with pytest.raises(OSError) as caught:
        alm_adapter.run_alm(_replace(problem, restore_state=broken_restore), _controls())
    assert isinstance(caught.value.__cause__, _Boom)


def test_malformed_evaluation_is_a_plain_value_error():
    problem, dofs = _problem()

    def wrong_rows(x):
        raw = problem.evaluate(x)
        return alm_adapter.RawEvaluation(**{**raw.__dict__, "row_names": ("coil_surface_spacing",)})

    before = dofs.x.copy()
    with pytest.raises(ValueError, match="differ from the problem rows") as caught:
        alm_adapter.run_alm(_replace(problem, evaluate=wrong_rows), _controls())
    assert not isinstance(caught.value, UnusableEvaluation)
    assert dofs.x.tobytes() == before.tobytes()


# --- Algebra -----------------------------------------------------------------------


class _Objective:
    """Base objective with simsopt's x / J / dJ surface for alm_problem_physics."""

    def __init__(self):
        self.x = np.zeros(3)

    def J(self):
        return float(self.x @ self.x) + 0.3

    def dJ(self):
        return 2.0 * self.x


def test_valid_input_matches_alm_problem_physics_bitwise():
    rows = ("coil_coil_spacing", "max_curvature", "hardware_keepout")
    thresholds = {"coil_coil_spacing": 0.3, "max_curvature": 6.0, "hardware_keepout": 0.2}
    x = np.array([0.7, -1.3, 0.11])
    values = np.array([0.041, -2.3, 0.013])
    grads = np.array([[0.2, -0.125, 0.9], [1.7, 0.3, -0.4], [-0.6, 0.05, 0.2]])
    multipliers = np.array([0.4, 0.0, 1.3])
    for penalty in (3.7, np.array([3.7, 0.9, 12.0])):
        objective = _Objective()
        inequalities = [lambda base, i=i: (values[i], grads[i]) for i in range(3)]
        scales = constraint_table.resolve_rows("single_stage", rows, thresholds).scales
        expected = alm_problem_physics(x, objective, inequalities, constraint_scales=scales).evaluation(
            multipliers, penalty)
        raw = alm_adapter.RawEvaluation(
            base_value=objective.J(), base_grad=objective.dJ(), row_names=rows, values=values, grads=grads,
            hard_values=values, dual_update_values=values, thresholds=thresholds, rejected=False, diagnostics={})
        terms = alm_adapter.augmented_terms(raw, "single_stage", multipliers, penalty)
        assert terms.total == expected["total"]
        assert terms.grad.tobytes() == expected["grad"].tobytes()
        assert terms.normalized_values.tobytes() == expected["constraint_values"].tobytes()
        assert terms.normalized_grads.tobytes() == np.stack(expected["constraint_grads"]).tobytes()
        assert terms.positive_shift.tobytes() == expected["positive_shift_values"].tobytes()
        assert terms.term_by_row.tobytes() == expected["augmented_term_by_constraint"].tobytes()
        assert terms.scales.tolist() == [0.3, 6.0, 1.0]


def test_augmented_terms_zero_rows_and_validation():
    raw = alm_adapter.RawEvaluation(
        base_value=2.0, base_grad=np.ones(2), row_names=(), values=np.zeros(0), grads=np.zeros((0, 2)),
        hard_values=np.zeros(0), dual_update_values=np.zeros(0), thresholds={}, rejected=False, diagnostics={})
    terms = alm_adapter.augmented_terms(raw, "stage2", np.zeros(0), 1.0)
    assert terms.total == 2.0 and terms.grad.tolist() == [1.0, 1.0]
    problem, dofs = _problem()
    _assert_rejected_before_dofs(_replace(problem, row_names=()), dofs, _controls(), "at least one row")
    with pytest.raises(ValueError, match="penalty"):
        alm_adapter.augmented_terms(raw, "stage2", np.zeros(0), 0.0)
    assert alm_adapter.upper_bound_residual(3.0, 1.0) == 2.0 and alm_adapter.upper_bound_residual(1.0, 3.0) == 0.0
    assert alm_adapter.zero_gradient_like([1, 2]).dtype == np.float64


def test_activity_tolerances_pass_through_to_resolve_rows(monkeypatch):
    seen = []
    original = constraint_table.resolve_rows

    def spy(*args, **kwargs):
        seen.append(kwargs.get("activity_tolerances"))
        return original(*args, **kwargs)

    monkeypatch.setattr(constraint_table, "resolve_rows", spy)
    tolerances = {ROW: 0.004}
    problem, dofs = _problem(stage="stage2", activity_tolerances=tolerances)
    alm_adapter.run_alm(problem, _controls("stage2"))
    assert len(seen) > 2 and all(value == tolerances for value in seen)
    raw = problem.evaluate(np.array([0.5, 0.0]))
    seen.clear()
    alm_adapter.augmented_terms(raw, "stage2", np.zeros(1), 1.0, activity_tolerances=tolerances)
    assert seen == [tolerances]


def test_raw_evaluation_activity_tolerances_are_a_read_only_copy():
    tolerances = {ROW: 0.25}
    raw = alm_adapter.RawEvaluation(
        base_value=1.0, base_grad=np.ones(2), row_names=(ROW,), values=np.zeros(1), grads=np.zeros((1, 2)),
        hard_values=np.zeros(1), dual_update_values=np.zeros(1), thresholds={ROW: 1.0}, rejected=False,
        diagnostics={}, activity_tolerances=tolerances)
    tolerances[ROW] = 0.0
    assert dict(raw.activity_tolerances) == {ROW: 0.25}
    with pytest.raises(TypeError):
        raw.activity_tolerances[ROW] = 0.0
    default = alm_adapter.RawEvaluation(
        base_value=1.0, base_grad=np.ones(2), row_names=(ROW,), values=np.zeros(1), grads=np.zeros((1, 2)),
        hard_values=np.zeros(1), dual_update_values=np.zeros(1), thresholds={ROW: 1.0}, rejected=False,
        diagnostics={})
    assert default.activity_tolerances is None


def test_per_evaluation_activity_tolerances_reach_the_library(monkeypatch):
    rows = (ROW, "max_curvature")
    problem_tolerances = {ROW: 0.004, "max_curvature": 0.05}
    raw_tolerances = {ROW: 0.25, "max_curvature": 0.5}
    problem, dofs = _problem(stage="stage2", rows=rows, activity_tolerances=problem_tolerances)
    inner = problem.evaluate

    def with_tolerances(x):
        raw = inner(x)
        return alm_adapter.RawEvaluation(**{**raw.__dict__, "activity_tolerances": raw_tolerances})

    problem = _replace(problem, evaluate=with_tolerances)
    original = simsopt_alm.minimize_alm
    received = []

    def spy(x0, constraint_names, evaluate_problem, settings, inner_options, *args, **kwargs):
        def recording(x, multipliers, penalty):
            evaluation = evaluate_problem(x, multipliers, penalty)
            received.append(np.asarray(evaluation["constraint_activity_tolerances"]).copy())
            return evaluation

        return original(x0, constraint_names, recording, settings, inner_options, *args, **kwargs)

    monkeypatch.setattr(simsopt_alm, "minimize_alm", spy)
    outcome = alm_adapter.run_alm(problem, _controls("stage2"))
    assert outcome.row_names == rows
    assert received and all(array.tolist() == [0.25, 0.5] for array in received)
    assert all(array.tolist() != [0.004, 0.05] for array in received)


def test_per_evaluation_stage2_activity_tolerances_require_every_row():
    rows = (ROW, "max_curvature")
    problem, dofs = _problem(stage="stage2", rows=rows)
    inner = problem.evaluate

    def missing_row(x):
        raw = inner(x)
        return alm_adapter.RawEvaluation(**{**raw.__dict__, "activity_tolerances": {ROW: 0.25}})

    problem = _replace(problem, evaluate=missing_row)
    before = dofs.x.copy()
    with pytest.raises(ValueError, match="activity_tolerances is missing row 'max_curvature'"):
        alm_adapter.run_alm(problem, _controls("stage2"))
    assert dofs.x.tobytes() == before.tobytes() and dofs.calls == 1


def test_none_raw_activity_tolerances_match_the_problem_mapping_bitwise(monkeypatch):
    rows = (ROW, "max_curvature")
    problem_tolerances = {ROW: 0.004, "max_curvature": 0.05}
    original = simsopt_alm.minimize_alm
    received = []

    def spy(x0, constraint_names, evaluate_problem, settings, inner_options, *args, **kwargs):
        def recording(x, multipliers, penalty):
            evaluation = evaluate_problem(x, multipliers, penalty)
            received.append(np.asarray(evaluation["constraint_activity_tolerances"]).copy())
            return evaluation

        return original(x0, constraint_names, recording, settings, inner_options, *args, **kwargs)

    monkeypatch.setattr(simsopt_alm, "minimize_alm", spy)
    default_problem, _ = _problem(stage="stage2", rows=rows, activity_tolerances=problem_tolerances)
    default_outcome = alm_adapter.run_alm(default_problem, _controls("stage2"))
    default_received = list(received)
    received.clear()
    explicit_problem, _ = _problem(stage="stage2", rows=rows, activity_tolerances=problem_tolerances)
    inner = explicit_problem.evaluate

    def explicit_none(x):
        raw = inner(x)
        return alm_adapter.RawEvaluation(**{**raw.__dict__, "activity_tolerances": None})

    explicit_outcome = alm_adapter.run_alm(
        _replace(explicit_problem, evaluate=explicit_none), _controls("stage2"))
    assert default_received and all(array.tolist() == [0.004, 0.05] for array in default_received)
    assert len(received) == len(default_received)
    assert all(left.tobytes() == right.tobytes() for left, right in zip(default_received, received))
    assert explicit_outcome.x.tobytes() == default_outcome.x.tobytes()
    assert explicit_outcome.results_fields() == default_outcome.results_fields()


# --- CLI ---------------------------------------------------------------------------

STAGE2_DEFAULTS = {
    "maxcor": 40, "ftol": 1e-15, "gtol": 1e-15, "max_outer_iterations": 10, "penalty_init": 0.1,
    "penalty_scale": 2.0, "penalty_max": 1e8, "penalty_sufficient_decrease_tau": 0.5, "feasibility_tol": 1e-6,
    "stationarity_tol": 1e-6, "trust_radius_init": 0.05, "trust_radius_min": 1e-4, "trust_radius_shrink": 0.5,
    "trust_radius_grow": 1.5, "max_inner_attempts": 4, "max_subproblem_continuations": 20,
    "smoothing": {"distance": 0.005, "curvature": 0.25, "self_distance": 0.00025},
    "inner_chunk_maxiter": 0, "dual_update_every_round": False, "fresh_rejection_reference": False,
    "max_step_displacement_mm": 0.0, "max_step_displacement_mm_cap": 0.0, "maxiter": 200,
}
SINGLE_STAGE_DEFAULTS = {
    **STAGE2_DEFAULTS, "penalty_init": 1.0, "penalty_scale": 10.0,
    "smoothing": {"distance": 0.005, "curvature": 0.05}, "max_step_displacement_mm": 1.0,
    "max_step_displacement_mm_cap": 4.0,
}


@pytest.mark.parametrize("stage, expected", [("stage2", STAGE2_DEFAULTS), ("single_stage", SINGLE_STAGE_DEFAULTS)])
def test_cli_defaults_per_stage(stage, expected):
    controls = _controls(stage)
    values = {key: getattr(controls, key) for key in expected}
    values["smoothing"] = dict(controls.smoothing)
    assert values == expected
    assert all(type(values[key]) is type(expected[key]) for key in expected)


@pytest.mark.parametrize("stage, keys", [("stage2", {"distance", "curvature", "self_distance"}),
                                         ("single_stage", {"distance", "curvature"})])
def test_smoothing_keys_are_derived_from_the_flag_table(stage, keys):
    assert set(_controls(stage).smoothing) == keys
    derived = {alm_adapter._smoothing_key(flag.flag) for flag in alm_adapter._FLAGS
               if flag.field == "smoothing" and alm_adapter._stage_default(flag, stage) is not None}
    assert derived == keys


@pytest.mark.parametrize("stage, flag", [
    ("stage2", "--alm-penalty-sufficient-decrease-tau"), ("stage2", "--alm-inner-chunk-maxiter"),
    ("stage2", "--alm-dual-update-every-round"), ("stage2", "--alm-max-step-displacement-mm"),
    ("single_stage", "--alm-self-distance-smoothing"), ("stage2", "--alm-continuation-policy"),
])
def test_cli_flags_absent_from_a_stage(stage, flag):
    with pytest.raises(SystemExit):
        _parser(stage).parse_args([flag, "1"])


@pytest.mark.parametrize("stage, flag, value", [
    ("stage2", "--maxcor", "0"), ("stage2", "--maxcor", "1001"), ("stage2", "--ftol", "-1e-16"),
    ("stage2", "--ftol", "0"), ("single_stage", "--gtol", "0"), ("single_stage", "--gtol", "-1e-16"),
    ("stage2", "--gtol", "nan"), ("stage2", "--alm-max-outer-iters", "0"), ("stage2", "--alm-penalty-init", "0"),
    ("stage2", "--alm-penalty-scale", "1.0"), ("stage2", "--alm-penalty-max", "0.05"),
    ("single_stage", "--alm-penalty-sufficient-decrease-tau", "1.0"), ("stage2", "--alm-feas-tol", "0"),
    ("stage2", "--alm-stationarity-tol", "-1"), ("stage2", "--alm-trust-radius-init", "-0.1"),
    ("stage2", "--alm-trust-radius-min", "0"), ("stage2", "--alm-trust-radius-shrink", "1.0"),
    ("stage2", "--alm-trust-radius-grow", "1.0"), ("stage2", "--alm-max-inner-attempts", "0"),
    ("stage2", "--alm-max-subproblem-continuations", "-1"), ("stage2", "--alm-self-distance-smoothing", "1e-13"),
    ("single_stage", "--alm-inner-chunk-maxiter", "-1"), ("single_stage", "--alm-max-step-displacement-mm", "-1"),
    ("single_stage", "--alm-max-step-displacement-mm-cap", "0.5"), ("stage2", "--maxiter", "0"),
])
def test_cli_out_of_range_names_the_flag(stage, flag, value):
    with pytest.raises(ValueError, match=flag):
        _controls(stage, [f"{flag}={value}"])


def test_cli_range_edges_are_accepted():
    controls = _controls("single_stage", [
        "--maxcor", "1000", "--ftol", "5e-324", "--gtol", "5e-324", "--alm-penalty-max", "1.0", "--alm-trust-radius-init", "0",
        "--alm-max-subproblem-continuations", "0", "--alm-max-step-displacement-mm-cap", "1.0",
        "--alm-distance-smoothing", "1e-12", "--alm-curvature-smoothing", "1e6"])
    assert controls.maxcor == 1000 and controls.penalty_max == 1.0 and controls.trust_radius_init == 0.0
    assert controls.ftol == controls.gtol == 5e-324
    assert alm_adapter._alm_settings(controls, "single_stage", False).trust_radius_init is None


@pytest.mark.parametrize("stage, argv, damping", [
    ("single_stage", ["--alm-dual-update-every-round", "--alm-inner-chunk-maxiter", "5"], 0.5),
    ("single_stage", ["--alm-dual-update-every-round"], None),
    ("single_stage", ["--alm-inner-chunk-maxiter", "5"], None),
    ("single_stage", [], None),
    ("stage2", [], None),
])
def test_derived_damping(stage, argv, damping):
    controls = _controls(stage, argv)
    assert alm_adapter._alm_settings(controls, stage, False).multiplier_decay_damping == damping
    if stage == "stage2":
        forced = alm_adapter.AlmControls(**{**controls.__dict__, "dual_update_every_round": True,
                                            "inner_chunk_maxiter": 5})
        assert alm_adapter._alm_settings(forced, stage, False).multiplier_decay_damping is None


def test_geometric_box_radius_is_in_millimetres():
    controls = _controls("single_stage", ["--alm-max-step-displacement-mm", "2.0",
                                          "--alm-max-step-displacement-mm-cap", "3.0"])
    boxed = alm_adapter._alm_settings(controls, "single_stage", True)
    plain = alm_adapter._alm_settings(controls, "single_stage", False)
    assert (boxed.trust_radius_init, boxed.trust_radius_max) == (2.0, 3.0)
    assert (plain.trust_radius_init, plain.trust_radius_max) == (0.05, None)


# --- Campaign policy ---------------------------------------------------------------


# Frozen reference copy of the donor's staged inner options; do not edit.
def _donor_positive_alm_integer(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f"{name} must be positive")
    return int(value)


def _donor_positive_alm_value(name, value):
    value_f = float(value)
    if not np.isfinite(value_f) or value_f <= 0.0:
        raise ValueError(f"{name} must be positive")
    return value_f


def _donor_staged_inner_options(inner_options, update_stationarity_tol, *, default_maxls=20):
    options = dict(inner_options)
    if "maxiter" in options:
        options["maxiter"] = _donor_positive_alm_integer("inner_options.maxiter", options["maxiter"])
    if "maxfun" in options and options["maxfun"] is not None:
        options["maxfun"] = _donor_positive_alm_integer("inner_options.maxfun", options["maxfun"])
    if "ftol" in options:
        options["ftol"] = _donor_positive_alm_value("inner_options.ftol", options["ftol"])
    if "gtol" in options:
        options["gtol"] = _donor_positive_alm_value("inner_options.gtol", options["gtol"])
    base_gtol = float(options.get("gtol", 1e-12))
    staged_gtol = max(np.finfo(float).eps, min(1e-4, 0.1 * float(update_stationarity_tol)))
    options["gtol"] = max(base_gtol, staged_gtol)
    options["maxls"] = _donor_positive_alm_integer("inner_options.maxls", options.get("maxls", default_maxls))
    return options


def test_staged_inner_options_match_the_donor_on_a_grid():
    profiles = [alm_adapter._UNBOUNDED_PROFILE, *alm_adapter._BOXED_PROFILES.values()]
    option_sets = [{}, {"maxls": 9}, {"maxiter": 33}, {"maxiter": 33, "maxls": 9},
                   {"maxiter": 33, "maxcor": 40, "ftol": 1e-8, "gtol": 1e-7, "maxfun": None},
                   {"maxcor": 40, "ftol": 1e-15, "gtol": 1e-15, "maxfun": 100}]
    compared = 0
    for profile in profiles:
        for options in option_sets:
            for tolerance in (2e-6, 0.5, 1e3):
                for radius in (None, 0.3):
                    view = ALMInnerPlanView(ALMSettings(), options, tolerance, radius, 1, True)
                    expected = _donor_staged_inner_options(options, tolerance, default_maxls=profile.default_maxls)
                    assert alm_adapter._staged_inner_options(view, profile) == expected
                    compared += 1
    assert compared == 5 * 6 * 3 * 2
    assert [profile.default_maxls for profile in profiles] == [20, 50, 50, 40, 40]


# --- Runs ----------------------------------------------------------------------------


def _spy_inner_snapshots(monkeypatch, shift):
    """Run the toy with every inner snapshot taken at x + shift; return the
    outcome, the DOFs and the (x, state) pairs the loop saw."""
    original = simsopt_alm.minimize_alm
    seen = []

    def spy(*args, **kwargs):
        inner = kwargs["snapshot_inner_state_fn"]

        def recorded(x):
            state = inner(np.asarray(x, dtype=np.float64) + shift)
            seen.append((np.array(x, dtype=np.float64), state))
            return state

        return original(*args, **{**kwargs, "snapshot_inner_state_fn": recorded})

    monkeypatch.setattr(simsopt_alm, "minimize_alm", spy)
    problem, dofs = _problem()
    return alm_adapter.run_alm(problem, _controls()), dofs, seen


def test_inner_snapshot_at_the_evaluated_point_returns_the_state(monkeypatch):
    outcome, dofs, seen = _spy_inner_snapshots(monkeypatch, 0.0)
    assert outcome.termination_reason == "converged" and seen
    assert all(state is not None and state.tobytes() == x.tobytes() for x, state in seen)


def test_inner_snapshot_elsewhere_is_skipped_and_the_incumbent_kept(monkeypatch):
    reference = alm_adapter.run_alm(_problem()[0], _controls())
    outcome, dofs, seen = _spy_inner_snapshots(monkeypatch, 2.0 ** -40)
    assert seen and all(state is None for _x, state in seen)
    assert outcome.termination_reason == "converged"
    assert outcome.x.tobytes() == reference.x.tobytes() and dofs.x.tobytes() == outcome.x.tobytes()


def test_converged_outcome_history_and_results_fields():
    problem, dofs = _problem()
    outcome = alm_adapter.run_alm(problem, _controls())
    assert outcome.success and outcome.converged_to_tolerances and outcome.termination_reason == "converged"
    assert outcome.termination_reason == outcome.solver_termination_reason
    assert outcome.usable_evaluations_away_from_x0 > 0
    assert np.allclose(outcome.x, [1.0, 0.0], atol=1e-5) and dofs.x.tobytes() == outcome.x.tobytes()
    required = {"inner_success", "signal_mismatch_active", "multiplier_cap_binding", "hard_positive_shift_zero",
                "meaningful_progress", "infeasible_stall", "inner_iterations", "inner_attempts",
                "active_violation_index", "action", "penalty", "constraint_scales"}
    assert outcome.history and all(required <= set(entry) for entry in outcome.history)
    fields = outcome.results_fields()
    assert fields["ALM_SCALE_RULES_DIGEST"] == constraint_table.scale_rules_digest("single_stage")
    assert fields["ALM_SCHEMA_VERSION"] == alm_adapter.ALM_SCHEMA_VERSION
    assert fields["ALM_CONSTRAINT_SCALES"] == [1.0] and fields["ALM_CONSTRAINT_SCALE_SOURCES"] == [f"threshold:{ROW}"]
    assert fields["ALM_SOLVER_TERMINATION_REASON"] == "converged"
    assert fields["ALM_UNUSABLE_EVALUATIONS"] == outcome.unusable_evaluations
    assert fields["ALM_USABLE_EVALUATIONS_AWAY_FROM_X0"] == outcome.usable_evaluations_away_from_x0
    json.dumps(fields, allow_nan=False)


@pytest.mark.parametrize("stage", ["stage2", "single_stage"])
def test_results_digest_equals_the_state_file_digest(stage):
    problem, dofs = _problem(stage=stage)
    outcome, checkpoints = _run_with_checkpoints(problem, _controls(stage))
    assert outcome.stage == stage and checkpoints
    digests = {checkpoint.payload["scale_rules_digest"] for checkpoint in checkpoints}
    assert digests == {outcome.results_fields()["ALM_SCALE_RULES_DIGEST"]}
    assert digests == {constraint_table.scale_rules_digest(stage)}


def test_scaled_coordinates_stop_on_the_raw_criterion():
    # One dof_scale unit is 1 mm; the toy has a 12.5 mm limit and starts 20 mm out.
    accepted = []
    problem, dofs = _problem((0.02, 0.003), limit=0.0125, f_scale=4e-4, dof_scale=np.array([1e-3, 1e-3]))
    outcome = alm_adapter.run_alm(
        problem, _controls(), callbacks=alm_adapter.AlmCallbacks(on_accepted=lambda x, t: accepted.append(x)))
    assert outcome.termination_reason == "converged" and outcome.converged_to_tolerances
    radii = [entry["trust_radius"] for entry in outcome.history]
    assert max(radii) <= 4.0
    points = [problem.x0, *accepted]
    steps_mm = [np.max(np.abs(b - a)) / 1e-3 for a, b in zip(points, points[1:])]
    assert max(steps_mm) <= 4.0 * (1.0 + 1e-12)
    assert steps_mm[0] <= 1.0 * (1.0 + 1e-12)


def test_dof_scale_requires_the_geometric_box():
    problem, dofs = _problem(dof_scale=np.array([1e-3, 1e-3]))
    controls = _controls("single_stage", ["--alm-max-step-displacement-mm", "0"])
    _assert_rejected_before_dofs(problem, dofs, controls, "dof_scale")


def test_non_finite_trials_are_rejected_and_the_run_recovers():
    rejected = []
    problem, dofs = _problem(nan_if=lambda x: x[0] < 0.95)
    inner = problem.evaluate

    def counting(x):
        raw = inner(x)
        rejected.append(not np.isfinite(raw.base_value))
        return raw

    outcome = alm_adapter.run_alm(_replace(problem, evaluate=counting), _controls())
    assert any(rejected) and outcome.termination_reason == "converged"


def test_every_trial_rejected_stops_with_every_trial_rejected(monkeypatch):
    x0 = np.array([0.5, 2.0])
    problem, dofs = _problem(x0, reject_if=lambda x: not np.array_equal(x, x0))
    problem, calls = _record_evaluations(problem)
    solver_reasons = _spy_solver_termination_reason(monkeypatch)
    outcome = alm_adapter.run_alm(problem, _controls())
    unusable, usable_away = _evaluation_counts(calls, x0)
    assert not outcome.success and outcome.termination_reason == "every_trial_rejected"
    assert outcome.solver_termination_reason == solver_reasons[-1]
    assert outcome.solver_termination_reason != "every_trial_rejected"
    assert unusable > 0 and usable_away == 0
    assert outcome.unusable_evaluations == unusable
    assert outcome.usable_evaluations_away_from_x0 == usable_away
    fields = outcome.results_fields()
    assert fields["ALM_TERMINATION_REASON"] == "every_trial_rejected"
    assert fields["ALM_SOLVER_TERMINATION_REASON"] == solver_reasons[-1]
    assert fields["ALM_UNUSABLE_EVALUATIONS"] == unusable
    assert fields["ALM_USABLE_EVALUATIONS_AWAY_FROM_X0"] == usable_away
    assert fields["ALM_SUCCESS"] is False
    json.dumps(fields, allow_nan=False)


def test_every_trial_failing_stops_with_an_explicit_reason(monkeypatch):
    x0 = np.array([0.5, 2.0])
    problem, dofs = _problem(x0, nan_if=lambda x: not np.array_equal(x, x0))
    problem, calls = _record_evaluations(problem)
    solver_reasons = _spy_solver_termination_reason(monkeypatch)
    outcome = alm_adapter.run_alm(problem, _controls())
    unusable, usable_away = _evaluation_counts(calls, x0)
    assert not outcome.success and outcome.termination_reason == "every_trial_rejected"
    assert outcome.solver_termination_reason == solver_reasons[-1] != "every_trial_rejected"
    assert unusable > 0 and usable_away == 0
    assert outcome.unusable_evaluations == unusable
    assert outcome.usable_evaluations_away_from_x0 == usable_away
    fields = outcome.results_fields()
    assert fields["ALM_TERMINATION_REASON"] == "every_trial_rejected"
    assert fields["ALM_SOLVER_TERMINATION_REASON"] == outcome.solver_termination_reason
    assert fields["ALM_UNUSABLE_EVALUATIONS"] == unusable
    assert fields["ALM_USABLE_EVALUATIONS_AWAY_FROM_X0"] == usable_away
    assert fields["ALM_SUCCESS"] is False
    assert outcome.x.tolist() == x0.tolist()
    assert all(entry["infeasible_stall"] for entry in outcome.history[:-1])
    json.dumps(fields, allow_nan=False)


@pytest.mark.parametrize(
    "unusable, away, converged, expected",
    [
        (0, 0, False, False),
        (0, 0, True, False),
        (0, 3, False, False),
        (1, 0, False, True),
        (1, 0, True, False),
        (1, 3, False, False),
        (1, 3, True, False),
        (4, 0, False, True),
    ],
)
def test_every_trial_rejected_rule_requires_failure_and_no_convergence(
    unusable, away, converged, expected
):
    assert alm_adapter._every_trial_rejected(unusable, away, converged) is expected


def test_every_trial_rejected_with_clipped_x0_and_resume(monkeypatch):
    x0 = np.array([0.5, 2.0])
    projected = np.array([0.5, 1.0])
    bounds = ((None, None), (None, 1.0))

    def reject_away_from_start(x):
        return not (np.array_equal(x, x0) or np.array_equal(x, projected))

    problem, dofs = _problem(x0, reject_if=reject_away_from_start, base_bounds=bounds)
    problem, calls = _record_evaluations(problem)
    solver_reasons = _spy_solver_termination_reason(monkeypatch)
    outcome, checkpoints = _run_with_checkpoints(problem, _controls())
    unusable, usable_away = _evaluation_counts(calls, x0, projected)
    assert not outcome.success and outcome.termination_reason == "every_trial_rejected"
    assert outcome.solver_termination_reason == solver_reasons[-1] != "every_trial_rejected"
    assert unusable > 0 and usable_away == 0
    assert outcome.unusable_evaluations == unusable
    assert outcome.usable_evaluations_away_from_x0 == usable_away
    assert outcome.x.tobytes() == projected.tobytes()
    assert all(cp.payload["initial_x0"] == x0.tolist() for cp in checkpoints)
    assert all(cp.payload["projected_initial_x0"] == projected.tolist() for cp in checkpoints)
    checkpoint = next(
        cp for cp in checkpoints
        if cp.payload["resume_policy"]["resume_eligible"]
        and 0 < cp.payload["resume_policy"]["completed_outer_iterations"] < outcome.outer_iterations
    )
    payload = _written(checkpoint)
    resumed_problem, resumed_dofs = _problem(
        payload["x"], reject_if=reject_away_from_start, base_bounds=bounds
    )
    resumed = alm_adapter.run_alm(resumed_problem, _controls(), resume=payload)
    assert resumed.termination_reason == "every_trial_rejected"
    assert resumed.solver_termination_reason == outcome.solver_termination_reason
    assert resumed.success == outcome.success
    assert resumed.x.tobytes() == outcome.x.tobytes()
    assert resumed.outer_iterations == outcome.outer_iterations
    assert resumed.unusable_evaluations == outcome.unusable_evaluations
    assert resumed.usable_evaluations_away_from_x0 == outcome.usable_evaluations_away_from_x0
    assert resumed.results_fields()["ALM_UNUSABLE_EVALUATIONS"] == unusable
    assert resumed.results_fields()["ALM_USABLE_EVALUATIONS_AWAY_FROM_X0"] == usable_away
    json.dumps(resumed.results_fields(), allow_nan=False)


def test_on_accepted_process_budget_returns_the_library_budget_outcome():
    assert alm_adapter.ProcessBudgetExhausted is simsopt_alm.ALMProcessBudgetExhausted
    problem, dofs = _problem()
    accepted = []
    calls = 0

    def on_accepted(x, terms):
        nonlocal calls
        calls += 1
        accepted.append(np.array(x, dtype=np.float64))
        if len(accepted) == 2:
            raise alm_adapter.ProcessBudgetExhausted("accepted-iteration budget spent")

    outcome = alm_adapter.run_alm(
        problem, _controls(), callbacks=alm_adapter.AlmCallbacks(on_accepted=on_accepted))
    assert isinstance(outcome, alm_adapter.AlmOutcome)
    assert outcome.termination_reason == "process_budget_exhausted"
    assert outcome.solver_termination_reason == "process_budget_exhausted"
    assert not outcome.success
    assert calls == len(accepted) == 2
    assert outcome.history and outcome.history[-1]["action"] == "process_budget_exhausted"
    fields = outcome.results_fields()
    expected = {
        "ALM_SCHEMA_VERSION", "ALM_SCALE_RULES_DIGEST", "ALM_SUCCESS", "ALM_CONVERGED_TO_TOLERANCES",
        "ALM_TERMINATION_REASON", "ALM_SOLVER_TERMINATION_REASON", "ALM_UNUSABLE_EVALUATIONS",
        "ALM_USABLE_EVALUATIONS_AWAY_FROM_X0", "ALM_OUTER_ITERATIONS", "ALM_NIT", "ALM_CONSTRAINT_NAMES",
        "ALM_RAW_CONSTRAINT_VALUES", "ALM_NORMALIZED_CONSTRAINT_VALUES", "ALM_CONSTRAINT_SCALES",
        "ALM_CONSTRAINT_SCALE_SOURCES", "ALM_MULTIPLIERS", "ALM_PENALTY", "ALM_RESTORED_BEST_FEASIBLE",
        "ALM_BEST_FEASIBLE_X", "ALM_HISTORY_LENGTH",
    }
    assert set(fields) == expected
    assert fields["ALM_TERMINATION_REASON"] == fields["ALM_SOLVER_TERMINATION_REASON"] == "process_budget_exhausted"
    assert fields["ALM_SUCCESS"] is False
    json.dumps(fields, allow_nan=False)


# --- State file and resume -----------------------------------------------------------


def _run_with_checkpoints(problem, controls):
    checkpoints = []
    outcome = alm_adapter.run_alm(
        problem, controls, callbacks=alm_adapter.AlmCallbacks(on_outer_boundary=checkpoints.append))
    return outcome, checkpoints


def _written(checkpoint):
    with tempfile.TemporaryDirectory() as directory:
        path = alm_adapter.write_alm_partial_state(Path(directory), checkpoint)
        assert path.name == "alm_state.partial.json"
        assert sorted(p.name for p in Path(directory).iterdir()) == ["alm_state.partial.json"]
        return json.loads(path.read_text())


@pytest.mark.parametrize("live", [False, True])
def test_matching_resume_continues_the_run(live):
    rows = (LIVE_ROW,) if live else (ROW,)
    problem, dofs = _problem(rows=rows, live=live)
    full, checkpoints = _run_with_checkpoints(problem, _controls())
    assert checkpoints[0].payload["resume_policy"]["completed_outer_iterations"] == 0
    assert checkpoints[0].payload["x"] == list(problem.x0)
    payload = _written(checkpoints[2])
    assert payload["schema_version"] == alm_adapter.ALM_TRANSITION_CHECKPOINT_SCHEMA_VERSION
    if live:
        assert payload["constraint_scales"] != checkpoints[0].payload["constraint_scales"]
    resumed_problem, resumed_dofs = _problem(payload["x"], rows=rows, live=live)
    resumed = alm_adapter.run_alm(resumed_problem, _controls(), resume=payload)
    assert resumed.termination_reason == full.termination_reason
    assert resumed.x.tobytes() == full.x.tobytes() and resumed.outer_iterations == full.outer_iterations
    initial = _written(checkpoints[0])
    from_zero = alm_adapter.run_alm(_problem(rows=rows, live=live)[0], _controls(), resume=initial)
    assert from_zero.x.tobytes() == full.x.tobytes()


def test_history_projects_gap_fields_with_library_values(monkeypatch):
    recorder_class = alm_adapter.ALMHistoryRecorder
    original_history = recorder_class.history
    captured = []

    def spy(self):
        entries = original_history(self)
        captured.append(entries)
        return entries

    monkeypatch.setattr(recorder_class, "history", spy)
    problem, dofs = _problem(rows=(ROW, LIVE_ROW))
    outcome, checkpoints = _run_with_checkpoints(problem, _controls())
    library_entries = captured[-1]
    assert library_entries and len(library_entries) == len(outcome.history)
    gap_keys = (
        "constraint_names",
        "surrogate_minus_hard_normalized_gap",
        "surrogate_hard_sign_mismatch_by_constraint",
        "effective_feasibility_tolerance",
    )
    for library_entry, projected in zip(library_entries, outcome.history):
        for key in gap_keys:
            assert key in library_entry
            assert key in projected
            assert projected[key] == library_entry[key]
    assert all(entry["constraint_names"] == [ROW, LIVE_ROW] for entry in outcome.history)
    assert all(len(entry["surrogate_minus_hard_normalized_gap"]) == 2 for entry in outcome.history)
    assert all(len(entry["surrogate_hard_sign_mismatch_by_constraint"]) == 2 for entry in outcome.history)
    for checkpoint in checkpoints:
        projected_history = checkpoint.payload["history"]
        assert len(projected_history) <= len(library_entries)
        for library_entry, projected in zip(library_entries, projected_history):
            for key in gap_keys:
                assert key in projected
                assert projected[key] == library_entry[key]


def test_resume_carries_evaluation_counts_and_outcome():
    x0 = np.array([3.0, 2.0])
    reject_once = {"done": False}

    def nan_once(x):
        if not reject_once["done"] and not np.array_equal(x, x0):
            reject_once["done"] = True
            return True
        return False

    problem, dofs = _problem(x0, nan_if=nan_once)
    full, checkpoints = _run_with_checkpoints(problem, _controls())
    assert full.unusable_evaluations > 0
    assert full.usable_evaluations_away_from_x0 > 0
    checkpoint = next(
        cp for cp in checkpoints
        if cp.payload["resume_policy"]["resume_eligible"]
        and 0 < cp.payload["resume_policy"]["completed_outer_iterations"] < full.outer_iterations
        and cp.payload["unusable_evaluations"] > 0
        and cp.payload["usable_evaluations_away_from_x0"] > 0
    )
    payload = _written(checkpoint)
    assert payload["schema_version"] == alm_adapter.ALM_TRANSITION_CHECKPOINT_SCHEMA_VERSION
    assert payload["initial_x0"] == list(problem.x0)
    resumed_problem, resumed_dofs = _problem(payload["x"])
    resumed = alm_adapter.run_alm(resumed_problem, _controls(), resume=payload)
    assert resumed.termination_reason == full.termination_reason
    assert resumed.solver_termination_reason == full.solver_termination_reason
    assert resumed.success == full.success
    assert resumed.converged_to_tolerances == full.converged_to_tolerances
    assert resumed.x.tobytes() == full.x.tobytes()
    assert resumed.outer_iterations == full.outer_iterations
    assert resumed.unusable_evaluations == full.unusable_evaluations
    assert resumed.usable_evaluations_away_from_x0 == full.usable_evaluations_away_from_x0
    resumed_fields = resumed.results_fields()
    full_fields = full.results_fields()
    for key in (
        "ALM_TERMINATION_REASON", "ALM_SOLVER_TERMINATION_REASON", "ALM_SUCCESS",
        "ALM_UNUSABLE_EVALUATIONS", "ALM_USABLE_EVALUATIONS_AWAY_FROM_X0",
    ):
        assert resumed_fields[key] == full_fields[key]


def test_double_resume_keeps_the_original_start_and_counts():
    x0 = np.array([3.0, 2.0])
    problem, dofs = _problem(x0)
    full, checkpoints = _run_with_checkpoints(problem, _controls())
    by_outer = {
        cp.payload["resume_policy"]["completed_outer_iterations"]: cp for cp in checkpoints
    }
    first = _written(by_outer[6])
    assert first["initial_x0"] == x0.tolist()
    assert first["projected_initial_x0"] == x0.tolist()
    first_problem, _ = _problem(first["x"])
    segment_checkpoints = []
    alm_adapter.run_alm(
        first_problem, _controls(), resume=first,
        callbacks=alm_adapter.AlmCallbacks(on_outer_boundary=segment_checkpoints.append),
    )
    second_checkpoint = next(
        cp for cp in segment_checkpoints
        if cp.payload["resume_policy"]["completed_outer_iterations"] == 7
    )
    second = _written(second_checkpoint)
    assert second["initial_x0"] == x0.tolist()
    assert second["projected_initial_x0"] == x0.tolist()
    assert second["unusable_evaluations"] == by_outer[7].payload["unusable_evaluations"]
    assert second["usable_evaluations_away_from_x0"] == by_outer[7].payload["usable_evaluations_away_from_x0"]
    second_problem, _ = _problem(second["x"])
    resumed = alm_adapter.run_alm(second_problem, _controls(), resume=second)
    assert resumed.termination_reason == full.termination_reason
    assert resumed.solver_termination_reason == full.solver_termination_reason
    assert resumed.success == full.success
    assert resumed.converged_to_tolerances == full.converged_to_tolerances
    assert resumed.x.tobytes() == full.x.tobytes()
    assert resumed.outer_iterations == full.outer_iterations
    assert resumed.unusable_evaluations == full.unusable_evaluations
    assert resumed.usable_evaluations_away_from_x0 == full.usable_evaluations_away_from_x0
    resumed_fields = resumed.results_fields()
    full_fields = full.results_fields()
    for key in (
        "ALM_TERMINATION_REASON", "ALM_SOLVER_TERMINATION_REASON", "ALM_SUCCESS",
        "ALM_UNUSABLE_EVALUATIONS", "ALM_USABLE_EVALUATIONS_AWAY_FROM_X0",
    ):
        assert resumed_fields[key] == full_fields[key]


def test_resume_carries_the_best_feasible_incumbent():
    # Stage 2 on the toy ends by restoring its best feasible point; a resumed
    # run reaches the same end only if the stored incumbent comes back.
    problem, dofs = _problem(stage="stage2")
    full, checkpoints = _run_with_checkpoints(problem, _controls("stage2"))
    assert full.restored_best_feasible and full.termination_reason == "max_outer_restored_best_feasible"
    payload = _written(checkpoints[5])
    assert payload["best_feasible"] is not None
    assert set(payload["best_feasible"]) == {"x", "evaluation", "multipliers", "penalty"}
    resumed_problem, resumed_dofs = _problem(payload["x"], stage="stage2")
    resumed = alm_adapter.run_alm(resumed_problem, _controls("stage2"), resume=payload)
    assert resumed.termination_reason == full.termination_reason and resumed.restored_best_feasible
    assert resumed.x.tobytes() == full.x.tobytes() == full.best_feasible_x.tobytes()
    assert resumed.best_feasible_x.tobytes() == full.best_feasible_x.tobytes()
    assert resumed_dofs.x.tobytes() == resumed.x.tobytes()


def _resume_payload():
    problem, dofs = _problem(rows=(LIVE_ROW,), live=True)
    checkpoints = _run_with_checkpoints(problem, _controls())[1]
    return _written(checkpoints[2])


def test_resume_with_a_changed_digest_is_refused():
    payload = _resume_payload()
    payload["scale_rules_digest"] = "0" * 64
    problem, dofs = _problem(payload["x"], rows=(LIVE_ROW,), live=True)
    _assert_rejected_before_dofs(problem, dofs, _controls(), "scale_rules_digest", payload)


def test_resume_with_a_perturbed_scale_names_the_row():
    payload = _resume_payload()
    perturbed = float(np.nextafter(payload["constraint_scales"][0], np.inf))
    payload["constraint_scales"][0] = perturbed
    payload["history"][-1]["constraint_scales"][0] = perturbed
    problem, dofs = _problem(payload["x"], rows=(LIVE_ROW,), live=True)
    before = dofs.x.copy()
    with pytest.raises(ValueError, match=LIVE_ROW):
        alm_adapter.run_alm(problem, _controls(), resume=payload)
    assert dofs.calls == 1 and dofs.x.tobytes() == before.tobytes()


@pytest.mark.parametrize("change, message", [
    (lambda p: p.update(schema_version="alm_transition_checkpoint_v1"), "schema_version"),
    (lambda p: p.pop("history"), "missing"),
    (lambda p: p.pop("projected_initial_x0"), "missing"),
    (lambda p: p.update(projected_initial_x0=[1.0]), "projected_initial_x0"),
    (lambda p: p.update(extra=1), "extra"),
    (lambda p: p.update(penalty="1.0"), "penalty"),
    (lambda p: p.update(multipliers=[True]), "multipliers"),
    (lambda p: p["resume_policy"].update(completed_outer_iterations=2.5), "completed_outer_iterations"),
    (lambda p: p["resume_policy"].pop("cap_binding_detected"), "resume_policy"),
    (lambda p: p.update(x=[p["x"][0] + 1.0, p["x"][1]]), "x"),
    (lambda p: p.update(stage="stage2"), "stage"),
    (lambda p: p.update(inner_options={**p["inner_options"], "maxcor": 9}), "inner_options"),
    (lambda p: p.update(best_feasible={"x": p["x"]}), "best_feasible"),
    (lambda p: p.update(best_feasible={"x": p["x"], "evaluation": [["total", [1.0]]], "multipliers": [0.0],
                                       "penalty": 1.0}), "best_feasible.evaluation"),
])
def test_resume_file_errors(change, message):
    payload = _resume_payload()
    x0 = list(payload["x"])
    change(payload)
    problem, dofs = _problem(x0, rows=(LIVE_ROW,), live=True)
    _assert_rejected_before_dofs(problem, dofs, _controls(), message, payload)


def test_write_alm_partial_state_rejects_a_missing_folder():
    with tempfile.TemporaryDirectory() as directory:
        with pytest.raises(ValueError, match="out_dir"):
            alm_adapter.write_alm_partial_state(Path(directory) / "absent", alm_adapter.AlmCheckpoint(payload={}))


@pytest.mark.parametrize(
    "rejected, factor, message",
    [
        (False, 1.0, "requires raw.rejected=True"),
        (True, 0.5, ">= 1.0"),
        (True, True, "real number"),
        (True, np.bool_(True), "real number"),
        (True, float("nan"), "finite"),
        (True, float("inf"), "finite"),
    ],
)
def test_rejection_barrier_factor_validation(rejected, factor, message):
    problem, _dofs = _problem()
    base_eval = problem.evaluate

    def bad_eval(x):
        raw = base_eval(x)
        return dataclasses.replace(raw, rejected=rejected, rejection_barrier_factor=factor)

    with pytest.raises(ValueError, match=message):
        alm_adapter.run_alm(_replace(problem, evaluate=bad_eval), _controls())


def test_rejected_x0_with_barrier_factor_still_raises_unusable():
    problem, _dofs = _problem()
    base_eval = problem.evaluate

    def reject_start(x):
        raw = base_eval(x)
        return dataclasses.replace(raw, rejected=True, rejection_barrier_factor=2.5)

    with pytest.raises(UnusableEvaluation):
        alm_adapter.run_alm(_replace(problem, evaluate=reject_start), _controls())


def test_rejected_trial_with_barrier_factor_returns_sloped_finite_dict_and_reanchors(monkeypatch):
    x0 = np.array([3.0, 2.0])
    problem, _dofs = _problem(x0)
    base_eval = problem.evaluate

    def eval_with_barrier(x):
        raw = base_eval(x)
        if not np.array_equal(x, x0):
            factor = float(1.0 + np.linalg.norm(x - x0) / 0.02)
            return dataclasses.replace(
                raw,
                base_value=float("nan"),
                base_grad=np.full(2, float("nan")),
                values=np.full(1, float("nan")),
                grads=np.full((1, 2), float("nan")),
                hard_values=np.full(1, float("nan")),
                dual_update_values=np.full(1, float("nan")),
                rejected=True,
                diagnostics={"rejected_reason": "surface_solve"},
                rejection_barrier_factor=factor,
            )
        return raw

    observed_barriers = []
    real_minimize = simsopt_alm.minimize_alm

    def spy_minimize(x_init, names, evaluate_problem, settings, inner_options, **kwargs):
        def wrapped_eval(x, multipliers, penalty):
            result = evaluate_problem(x, multipliers, penalty)
            if result.get("search_step_success") is False:
                observed_barriers.append((np.array(x, copy=True), dict(result), np.array(multipliers, copy=True), float(penalty)))
                assert kwargs["snapshot_inner_state_fn"](x) is None
            return result

        return real_minimize(x_init, names, wrapped_eval, settings, inner_options, **kwargs)

    monkeypatch.setattr(simsopt_alm, "minimize_alm", spy_minimize)
    outcome = alm_adapter.run_alm(
        _replace(problem, evaluate=eval_with_barrier),
        dataclasses.replace(_controls(), max_outer_iterations=2),
    )
    assert outcome.termination_reason == "every_trial_rejected"
    assert outcome.unusable_evaluations > 0
    assert observed_barriers, "expected finite barrier dicts to reach minimize_alm"
    trial_x, barrier, multipliers, penalty = observed_barriers[0]
    ref_terms = alm_adapter.augmented_terms(base_eval(x0), "single_stage", multipliers, penalty)
    expected_factor = float(1.0 + np.linalg.norm(trial_x - x0) / 0.02)
    expected_total = float(ref_terms.total + max(abs(ref_terms.total), 1.0) * expected_factor)
    assert barrier["search_step_success"] is False
    assert not barrier.get("nonfinite_evaluation", False)
    assert barrier["total"] == pytest.approx(expected_total, rel=0.0, abs=1e-12)
    assert np.array_equal(barrier["grad"], ref_terms.grad)
    assert barrier["coil_clearance_diagnostics"] == {"rejected_reason": "surface_solve"}


def test_sloped_barrier_changes_lbfgsb_backtracking_vs_flat_unusable():
    x0 = np.array([0.5, 2.0])
    problem_flat, _ = _problem(x0, reject_if=lambda x: np.linalg.norm(x - x0) > 0.15)
    base_eval = problem_flat.evaluate
    sloped_trials = []
    flat_trials = []

    def eval_flat(x):
        flat_trials.append(np.array(x, copy=True))
        return base_eval(x)

    def eval_sloped(x):
        sloped_trials.append(np.array(x, copy=True))
        raw = base_eval(x)
        if raw.rejected:
            return dataclasses.replace(
                raw,
                rejection_barrier_factor=float(1.0 + np.linalg.norm(x - x0) / 0.02),
            )
        return raw

    controls = dataclasses.replace(_controls(), max_outer_iterations=1, trust_radius_init=0.5)
    alm_adapter.run_alm(_replace(problem_flat, evaluate=eval_flat), controls)
    out_sloped = alm_adapter.run_alm(_replace(problem_flat, evaluate=eval_sloped), controls)
    assert out_sloped.unusable_evaluations > 0
    assert len(sloped_trials) >= 3 and len(flat_trials) >= 3
    # The first rejected trial is the same; the very next backtracked trial differs.
    first_diff = next(
        (
            (a, b)
            for a, b in zip(flat_trials, sloped_trials)
            if not np.allclose(a, b, rtol=0.0, atol=1e-12)
        ),
        None,
    )
    assert first_diff is not None, "sloped barrier should produce a different backtracked trial than flat unusable"


def test_barrier_reanchors_after_acceptance_and_multiplier_update_and_overflow(monkeypatch):
    x0 = np.array([0.2, 2.0])
    problem, _dofs = _problem(x0)
    base_eval = problem.evaluate
    accepted_points = []
    round2_rejected = []
    reject_round2 = {"active": False, "overflow": False}

    def eval_fn(x):
        raw = base_eval(x)
        if reject_round2["active"] and accepted_points and not np.array_equal(x, accepted_points[-1]):
            factor = 1e308 if reject_round2["overflow"] else float(
                1.0 + np.linalg.norm(x - accepted_points[-1]) / 0.02
            )
            return dataclasses.replace(
                raw,
                base_value=float("nan"),
                base_grad=np.full(2, float("nan")),
                values=np.full(1, float("nan")),
                grads=np.full((1, 2), float("nan")),
                hard_values=np.full(1, float("nan")),
                dual_update_values=np.full(1, float("nan")),
                rejected=True,
                diagnostics={"rejected_reason": "surface_solve"},
                rejection_barrier_factor=factor,
            )
        return raw

    real_minimize = simsopt_alm.minimize_alm

    def spy_minimize(x_init, names, evaluate_problem, settings, inner_options, **kwargs):
        def wrapped_eval(x, multipliers, penalty):
            result = evaluate_problem(x, multipliers, penalty)
            if result.get("search_step_success") is False:
                round2_rejected.append(
                    (
                        np.array(x, copy=True),
                        dict(result),
                        np.array(multipliers, copy=True),
                        float(penalty),
                        np.array(accepted_points[-1], copy=True),
                    )
                )
            return result

        return real_minimize(x_init, names, wrapped_eval, settings, inner_options, **kwargs)

    def on_accepted(x, _terms):
        accepted_points.append(np.array(x, copy=True))

    def on_boundary(checkpoint):
        if checkpoint.payload["resume_policy"]["completed_outer_iterations"] >= 1:
            reject_round2["active"] = True

    monkeypatch.setattr(simsopt_alm, "minimize_alm", spy_minimize)
    controls = dataclasses.replace(_controls(), max_outer_iterations=2, inner_chunk_maxiter=2)
    alm_adapter.run_alm(
        _replace(problem, evaluate=eval_fn),
        controls,
        callbacks=alm_adapter.AlmCallbacks(on_accepted=on_accepted, on_outer_boundary=on_boundary),
    )
    assert accepted_points and not np.array_equal(accepted_points[-1], x0)
    assert round2_rejected, "expected a round-2 rejected trial after acceptance + outer update"
    trial_x, barrier, multipliers, penalty, anchor_x = round2_rejected[0]
    ref_terms = alm_adapter.augmented_terms(base_eval(anchor_x), "single_stage", multipliers, penalty)
    x0_terms = alm_adapter.augmented_terms(base_eval(x0), "single_stage", multipliers, penalty)
    expected_factor = float(1.0 + np.linalg.norm(trial_x - anchor_x) / 0.02)
    expected_total = float(ref_terms.total + max(abs(ref_terms.total), 1.0) * expected_factor)
    assert barrier["total"] == pytest.approx(expected_total, rel=0.0, abs=1e-12)
    assert np.array_equal(barrier["grad"], ref_terms.grad)
    assert not np.allclose(barrier["grad"], x0_terms.grad)

    # Overflowing barrier falls back cleanly to UnusableEvaluation rather than returning inf.
    reject_round2["active"] = False
    reject_round2["overflow"] = True
    accepted_points.clear()
    round2_rejected.clear()
    outcome_overflow = alm_adapter.run_alm(
        _replace(problem, evaluate=eval_fn),
        controls,
        callbacks=alm_adapter.AlmCallbacks(on_accepted=on_accepted, on_outer_boundary=on_boundary),
    )
    assert outcome_overflow.unusable_evaluations > 0
    assert not round2_rejected, "overflowing barrier must raise UnusableEvaluation, not return inf"


def test_evicted_reference_fails_closed_without_rearming_on_unaccepted_trial():
    x0 = np.array([2.0, 2.0])
    problem, _dofs = _problem(x0)
    checked = alm_adapter._checked_problem(problem)
    evaluator = alm_adapter._Evaluator(problem, checked)
    # Seed initial accepted reference at x0 via __call__.
    evaluator(x0, np.zeros(1), 1.0)
    # Simulate cache eviction of an accepted point -> set_reference must fail closed.
    evaluator.set_reference(np.array([99.0, 99.0]))
    assert evaluator._reference_usable is None
    # A usable but unaccepted inner trial must NOT silently re-arm the barrier reference.
    evaluator(np.array([1.8, 1.8]), np.zeros(1), 1.0)
    assert evaluator._reference_usable is None

    # A rejected trial with rejection_barrier_factor must therefore raise UnusableEvaluation
    # even through __call__ (where barrier rejection is enabled).
    base_eval = problem.evaluate
    reject_problem = _replace(
        problem,
        evaluate=lambda x: dataclasses.replace(
            base_eval(x), rejected=True, rejection_barrier_factor=2.0
        ),
    )
    evaluator._problem = reject_problem
    with pytest.raises(UnusableEvaluation):
        evaluator(np.array([1.7, 1.7]), np.zeros(1), 1.0)

    # Re-anchoring via set_reference on a cached accepted point restores barrier support.
    evaluator.set_reference(np.array([1.8, 1.8]))
    assert evaluator._reference_usable is not None
    barrier = evaluator(np.array([1.7, 1.7]), np.zeros(1), 1.0)
    assert barrier["search_step_success"] is False
    assert np.isfinite(barrier["total"])


def test_mixed_bool_vectors_rejected():
    problem, _dofs = _problem()
    for bad_x0 in ([True, 2.0], [np.bool_(True), 2.0], [np.array(True), 2.0]):
        with pytest.raises(ValueError, match="bool"):
            alm_adapter.run_alm(_replace(problem, x0=bad_x0), _controls())
    raw = problem.evaluate(np.array([1.0, 2.0]))
    for bad_vec in ([True, 2.0], [np.bool_(False), 1.0], [np.array(True), 2.0]):
        bad_raw = dataclasses.replace(raw, base_grad=bad_vec)
        with pytest.raises(ValueError, match="bool"):
            alm_adapter.augmented_terms(bad_raw, "single_stage", np.zeros(1), 1.0)


def test_threshold_grads_quotient_rule_matches_fd():
    """Verify d(g(x)/s(x))/dx = dg/s - (g/s^2)*ds matches centered FD on augmented total."""
    lam = np.array([0.7])
    mu = 3.5

    def eval_raw(x: np.ndarray) -> alm_adapter.RawEvaluation:
        g_val = float(2.0 * x[0] - 0.5 * x[1] + 0.3)
        g_grad = np.array([2.0, -0.5], dtype=float)
        s_val = float(1.5 + 0.4 * x[0] - 0.2 * x[1])
        s_grad = np.array([0.4, -0.2], dtype=float)
        return alm_adapter.RawEvaluation(
            base_value=float(0.5 * np.dot(x, x)),
            base_grad=x.copy(),
            row_names=(LIVE_ROW,),
            values=np.array([g_val]),
            grads=g_grad.reshape(1, 2),
            hard_values=np.array([g_val]),
            dual_update_values=np.array([g_val]),
            thresholds={LIVE_ROW: s_val},
            rejected=False,
            diagnostics={},
            threshold_grads={LIVE_ROW: s_grad},
        )

    x = np.array([0.6, -0.4], dtype=float)
    terms = alm_adapter.augmented_terms(eval_raw(x), "single_stage", lam, mu)
    h = 1e-6
    fd = np.zeros(2)
    for idx in range(2):
        xp, xm = x.copy(), x.copy()
        xp[idx] += h
        xm[idx] -= h
        tp = alm_adapter.augmented_terms(eval_raw(xp), "single_stage", lam, mu).total
        tm = alm_adapter.augmented_terms(eval_raw(xm), "single_stage", lam, mu).total
        fd[idx] = (tp - tm) / (2.0 * h)
    np.testing.assert_allclose(terms.grad, fd, rtol=1e-7, atol=1e-8)


def test_write_alm_partial_state_fsyncs_parent_directory(tmp_path, monkeypatch):
    fsync_calls = []
    real_fsync = os.fsync

    def spy_fsync(fd):
        fsync_calls.append(fd)
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", spy_fsync)
    path = alm_adapter.write_alm_partial_state(tmp_path, alm_adapter.AlmCheckpoint(payload={"ok": 1}))
    assert path.is_file()
    # One fsync for the temporary file, one fsync for the parent directory on POSIX.
    expected = 1 if os.name == "nt" else 2
    assert len(fsync_calls) >= expected


# --- Import rules --------------------------------------------------------------------

ALLOWED_ALM_MODULES = {"simsopt_alm", "simsopt_alm.policy", "simsopt_alm.checkpoint", "simsopt_alm.history",
                       "simsopt_alm.measurement", "simsopt_alm.errors"}


@pytest.mark.parametrize("module", [alm_adapter, constraint_table])
def test_no_private_simsopt_alm_imports(module):
    tree = ast.parse(Path(module.__file__).read_text())
    imported = [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
    imported += [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    assert not any(name.startswith("simsopt_alm._src") or ".simsopt_alm._src" in name for name in imported)
    alm_imports = {name for name in imported if name.split(".")[0] == "simsopt_alm"}
    assert alm_imports <= ALLOWED_ALM_MODULES
    if module is constraint_table:
        assert not alm_imports and {name.split(".")[0] for name in imported} <= {
            "__future__", "argparse", "dataclasses", "enum", "hashlib", "json", "math", "collections",
            "pathlib", "types", "typing", "numpy"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            assert not any(isinstance(inner, (ast.Import, ast.ImportFrom)) for inner in ast.walk(node))


def test_validate_resume_and_run_alm_reject_trust_radius_violations():
    """Finding 9: reject resumed trust_radius > trust_radius_max or None under active box."""
    problem, dofs = _problem(dof_scale=np.array([1.0, 1.0]))
    controls = _controls(
        argv=(
            "--alm-max-outer",
            "3",
            "--alm-max-step-displacement-mm",
            "1.0",
            "--alm-max-step-displacement-mm-cap",
            "4.0",
            "--alm-max-subproblem-continuations",
            "0",
        )
    )
    saved: list[dict] = []

    def stop_on_first(ckpt):
        saved.append(alm_adapter._owned_copy(ckpt.payload))
        raise _Boom("stop after outer 1")

    with pytest.raises(_Boom):
        alm_adapter.run_alm(
            problem,
            controls,
            callbacks=alm_adapter.AlmCallbacks(on_outer_boundary=stop_on_first),
        )
    assert saved
    base_payload = saved[0]
    x_resumed = np.array(base_payload["x"], dtype=np.float64)
    resumed_problem, resumed_dofs = _problem(x0=x_resumed, dof_scale=np.array([1.0, 1.0]))

    for bad_radius, pattern in (
        (12.0, "exceeds trust_radius_max"),
        (None, "must be provided"),
        (0.0, "finite and positive"),
        (True, "real number"),
    ):
        payload = json.loads(json.dumps(base_payload))
        payload["trust_radius"] = bad_radius
        calls_before = resumed_dofs.calls
        with pytest.raises(ValueError, match=pattern):
            alm_adapter.validate_resume(resumed_problem, controls, payload)
        assert resumed_dofs.calls == calls_before
        with pytest.raises(ValueError, match=pattern):
            alm_adapter.run_alm(resumed_problem, controls, resume=payload)
        assert resumed_dofs.calls == calls_before

    # Unboxed run rejects non-None resumed trust_radius.
    unboxed_problem, _ = _problem(x0=x_resumed)
    unboxed_controls = _controls(
        argv=("--alm-max-outer", "3", "--alm-trust-radius-init", "0.0")
    )
    unboxed_payload = json.loads(json.dumps(base_payload))
    unboxed_payload["trust_radius"] = 1.0
    with pytest.raises(ValueError, match="must be None"):
        alm_adapter.validate_resume(unboxed_problem, unboxed_controls, unboxed_payload)


def test_resume_preserves_prior_history_entries():
    """F-alm-resume-history: resumed outcome carries prior outer history entries."""
    controls = _controls(
        argv=(
            "--alm-max-outer",
            "3",
            "--alm-inner-chunk-maxiter",
            "1",
            "--maxiter",
            "3",
        )
    )
    fresh_problem, _ = _problem(x0=(-2.0, 2.0), limit=1.0)
    fresh = alm_adapter.run_alm(fresh_problem, controls)
    assert len(fresh.history) >= 2

    saved: list[dict] = []

    def stop_first(ckpt):
        saved.append(alm_adapter._owned_copy(ckpt.payload))
        raise _Boom("stop after outer 1")

    part_problem, _ = _problem(x0=(-2.0, 2.0), limit=1.0)
    with pytest.raises(_Boom):
        alm_adapter.run_alm(
            part_problem,
            controls,
            callbacks=alm_adapter.AlmCallbacks(on_outer_boundary=stop_first),
        )
    ckpt = saved[0]
    resumed_problem, _ = _problem(x0=np.array(ckpt["x"], dtype=np.float64), limit=1.0)
    resumed = alm_adapter.run_alm(resumed_problem, controls, resume=ckpt)
    assert len(resumed.history) == len(fresh.history)
    assert resumed.history[0]["outer_iteration"] == 1
    assert resumed.history[-1]["outer_iteration"] == fresh.history[-1]["outer_iteration"]


def test_fresh_rejection_reference_updates_barrier_anchor():
    """F-CLI-no-op-switch: fresh_rejection_reference changes rejected-trial barrier anchor."""
    base_problem, _ = _problem(x0=(3.0, 2.0), reject_if=lambda x: x[0] < 0.0)

    def eval_with_barrier(x):
        raw = base_problem.evaluate(x)
        if raw.rejected:
            return dataclasses.replace(raw, rejection_barrier_factor=10.0)
        return raw

    problem = _replace(base_problem, evaluate=eval_with_barrier)
    checked = alm_adapter._checked_problem(problem)
    x_high = np.array([10.0, 10.0], dtype=np.float64)
    x_bad = np.array([-1.0, 0.0], dtype=np.float64)
    lam = np.array([0.0], dtype=np.float64)
    mu = 1.0

    ev_fixed = alm_adapter._Evaluator(problem, checked, fresh_rejection_reference=False)
    ev_fresh = alm_adapter._Evaluator(problem, checked, fresh_rejection_reference=True)
    for ev in (ev_fixed, ev_fresh):
        ev(problem.x0, lam, mu)
        ev(x_high, lam, mu)

    barrier_fixed = ev_fixed(x_bad, lam, mu)
    barrier_fresh = ev_fresh(x_bad, lam, mu)
    assert float(barrier_fresh["total"]) > float(barrier_fixed["total"])


def test_missing_simsopt_alm_measurement_blocks_only_alm_entry_points(monkeypatch):
    """Finding 11: CLI parsing works without measurement; ALM entry points raise RuntimeError."""
    controls = _controls()
    problem, _ = _problem()
    monkeypatch.setattr(alm_adapter, "_MEASUREMENT_AVAILABLE", False)
    with pytest.raises(RuntimeError, match="simsopt_alm.measurement"):
        alm_adapter.run_alm(problem, controls)
    monkeypatch.setattr(alm_adapter, "_ALM_CORE_AVAILABLE", False)
    with pytest.raises(RuntimeError, match="optional simsopt-alm"):
        alm_adapter.augmented_terms(
            problem.evaluate(problem.x0), "single_stage", np.zeros(1), 1.0
        )


@unittest.skipUnless(alm_adapter.alm_available(), "requires simsopt-alm with measurement support")
class TestHardwareResume(unittest.TestCase):
    def test_changed_hardware_objective_invalidates_old_multipliers(self):
        for stage in ("stage2", "single_stage"):
            with self.subTest(stage=stage):
                rows = ("hardware_keepout",)
                controls = _controls(stage)
                problem, _ = _problem(stage=stage, rows=rows)
                full, checkpoints = _run_with_checkpoints(problem, controls)
                state = _written(checkpoints[1])
                resumed, _ = _problem(state["x"], stage=stage, rows=rows)
                outcome = alm_adapter.run_alm(resumed, controls, resume=state)
                np.testing.assert_array_equal(outcome.x, full.x)
                state["schema_version"] = "coil_clearance_alm_transition_v2"
                stale, dofs = _problem(state["x"], stage=stage, rows=rows)
                with self.assertRaisesRegex(ValueError, "schema_version"):
                    alm_adapter.run_alm(stale, controls, resume=state)
                self.assertEqual(dofs.calls, 0)


@unittest.skipUnless(alm_adapter.alm_available(), "requires simsopt-alm with measurement support")
class TestResumeTolerance(unittest.TestCase):
    """Check the solver tolerance schedule when the saved history reaches capacity."""

    def test_resume_without_stall_tightening_at_history_limit(self):
        """A full history cannot excuse a tighter tolerance if the policy rules out stalls."""
        cases = (
            (("--alm-max-subproblem-continuations", "0"), "1", 100.0),
            (("--alm-max-subproblem-continuations", "1", "--alm-dual-update-every-round"), "1000", 600000.0),
        )
        for policy_args, penalty, objective_scale in cases:
            with self.subTest(policy=policy_args):
                self._check_history_limit(policy_args, penalty, objective_scale)

    def _check_history_limit(self, policy_args, penalty, objective_scale):
        controls = _controls(argv=(
            "--alm-max-outer-iters", "514", "--maxiter", "2000",
            "--alm-inner-chunk-maxiter", "1", "--alm-penalty-init", penalty,
            "--alm-penalty-scale", "1.0005", "--alm-trust-radius-init", "0.001",
            "--alm-trust-radius-grow", "1.0001", *policy_args,
        ))

        def problem_at(x):
            return _problem(x0=x, limit=10.0, f_scale=objective_scale,
                            base_bounds=((0.0, 200.0), (-10.0, 10.0)))

        saved = {}

        def capture(checkpoint):
            outer = checkpoint.payload["resume_policy"]["completed_outer_iterations"]
            if outer in (512, 513):
                saved[outer] = _written(checkpoint)

        full = alm_adapter.run_alm(
            problem_at((20.0, 5.0))[0], controls,
            callbacks=alm_adapter.AlmCallbacks(on_outer_boundary=capture),
        )
        # At capacity the first outer is still visible. One round later it has been evicted.
        for outer, first in ((512, 1), (513, 2)):
            with self.subTest(outer=outer):
                payload = saved[outer]
                self.assertEqual(len(payload["history"]), 512)
                self.assertEqual(payload["history"][0]["outer_iteration"], first)
                problem, _ = problem_at(payload["x"])
                alm_adapter.validate_resume(problem, controls, payload)
                alm_adapter.validate_sibling_state(problem, controls, payload)
                replay = alm_adapter.run_alm(problem, controls, resume=payload)
                np.testing.assert_array_equal(replay.x, full.x)
                self.assertEqual(replay.nit, full.nit)
                self.assertEqual(replay.outer_iterations, full.outer_iterations)
                self.assertEqual(replay.termination_reason, full.termination_reason)

                payload["resume_policy"]["update_stationarity_tol"] *= 0.1
                self.assertGreater(payload["resume_policy"]["update_stationarity_tol"], controls.stationarity_tol)
                problem, dofs = problem_at(payload["x"])
                before = dofs.x.tobytes()
                with self.assertRaisesRegex(ValueError, "update tolerances"):
                    alm_adapter.validate_resume(problem, controls, payload)
                with self.assertRaisesRegex(ValueError, "update tolerances"):
                    alm_adapter.validate_sibling_state(problem, controls, payload)
                with self.assertRaisesRegex(ValueError, "update tolerances"):
                    alm_adapter.run_alm(problem, controls, resume=payload)
                self.assertEqual(dofs.calls, 0)
                self.assertEqual(dofs.x.tobytes(), before)


def test_validate_resume_and_run_alm_reject_out_of_bounds_best_feasible_and_bad_history():
    """R8 F10/Minor: reject best_feasible.x outside tighter base_bounds and malformed history."""
    problem, _ = _problem(x0=(2.0, 1.0), base_bounds=((0.0, 5.0), (-5.0, 5.0)))
    controls = _controls(argv=("--alm-max-outer", "3", "--alm-inner-chunk-maxiter", "1"))
    saved: list[dict] = []

    def stop_first(ckpt):
        saved.append(alm_adapter._owned_copy(ckpt.payload))
        if int(ckpt.payload["resume_policy"]["completed_outer_iterations"]) >= 1:
            raise _Boom("stop")

    with pytest.raises(_Boom):
        alm_adapter.run_alm(
            problem,
            controls,
            callbacks=alm_adapter.AlmCallbacks(on_outer_boundary=stop_first),
        )
    assert len(saved) >= 2
    base_payload = saved[-1]
    x_res = np.array(base_payload["x"], dtype=np.float64)

    # Inject a best_feasible point outside tighter upper bound 0.45 while x and start lie inside.
    bf_payload = json.loads(json.dumps(base_payload))
    assert bf_payload["best_feasible"] is not None
    bf_payload["initial_x0"] = [0.4, 1.0]
    bf_payload["projected_initial_x0"] = [0.4, 1.0]
    bf_payload["x"] = [0.4, 0.0]
    bf_payload["best_feasible"]["x"] = [0.5, 0.0]
    tight_problem, tight_dofs = _problem(
        x0=(0.4, 0.0), base_bounds=((0.0, 0.45), (-5.0, 5.0))
    )
    calls_before = tight_dofs.calls
    with pytest.raises(ValueError, match="exceeds upper bound"):
        alm_adapter.validate_resume(tight_problem, controls, bf_payload)
    assert tight_dofs.calls == calls_before
    with pytest.raises(ValueError, match="exceeds upper bound"):
        alm_adapter.run_alm(tight_problem, controls, resume=bf_payload)
    assert tight_dofs.calls == calls_before

    # Malformed history entry must be rejected before evaluation.
    bad_hist = json.loads(json.dumps(base_payload))
    bad_hist["history"] = [{"fabricated": 1}]
    res_problem, _ = _problem(x0=x_res, base_bounds=((0.0, 5.0), (-5.0, 5.0)))
    with pytest.raises(ValueError, match="history entry schema"):
        alm_adapter.validate_resume(res_problem, controls, bad_hist)

    # Non-finite surrogate gap, string mismatch, empty history on outer>=1, and budget mismatch rejected.
    assert base_payload["history"]
    for field_name, bad_val, pattern in (
        ("surrogate_minus_hard_normalized_gap", [float("inf")], "finite"),
        ("surrogate_minus_hard_normalized_gap", ["oops"], "real number"),
        ("surrogate_hard_sign_mismatch_by_constraint", ["yes"], "bools"),
        ("surrogate_hard_sign_mismatch_by_constraint", [True, False], "bools"),
    ):
        tampered_hist = json.loads(json.dumps(base_payload))
        tampered_hist["history"][0][field_name] = bad_val
        with pytest.raises(ValueError, match=pattern):
            alm_adapter.validate_resume(res_problem, controls, tampered_hist)

    cleared_hist = json.loads(json.dumps(base_payload))
    cleared_hist["history"] = []
    with pytest.raises(ValueError, match="must not be empty"):
        alm_adapter.validate_resume(res_problem, controls, cleared_hist)

    assert sum(int(e["inner_iterations"]) for e in base_payload["history"]) > 0
    tampered_budget = json.loads(json.dumps(base_payload))
    tampered_budget["resume_policy"]["total_inner_iterations"] = 0
    with pytest.raises(ValueError, match="total_inner_iterations"):
        alm_adapter.validate_resume(res_problem, controls, tampered_budget)

    zeroed_both = json.loads(json.dumps(base_payload))
    zeroed_both["resume_policy"]["total_inner_iterations"] = 0
    for entry in zeroed_both["history"]:
        entry["inner_iterations"] = 0
    with pytest.raises(ValueError, match="cannot be 0"):
        alm_adapter.validate_resume(res_problem, controls, zeroed_both)

    # Forging projected_initial_x0 = x to bypass the zero-iteration guard must fail.
    forged_proj = json.loads(json.dumps(zeroed_both))
    forged_proj["projected_initial_x0"] = list(forged_proj["x"])
    with pytest.raises(ValueError, match="projected_initial_x0 disagrees"):
        alm_adapter.validate_resume(res_problem, controls, forged_proj)

    # Removing the first history entry (starting past outer_iteration 1 without reaching cap) must fail.
    truncated_hist = json.loads(json.dumps(base_payload))
    for entry in truncated_hist["history"]:
        entry["outer_iteration"] = 2
    truncated_hist["resume_policy"]["completed_outer_iterations"] = 2
    with pytest.raises(ValueError, match="starts past outer_iteration 1"):
        alm_adapter.validate_resume(res_problem, controls, truncated_hist)

    # Outer-0 initial-state invariants: moved x, positive expenditure, or wrong action must fail.
    outer0_payload = next(
        payload
        for payload in saved
        if int(payload["resume_policy"]["completed_outer_iterations"]) == 0
    )
    outer0_problem, _ = _problem(x0=outer0_payload["x"], base_bounds=((0.0, 5.0), (-5.0, 5.0)))
    moved_outer0 = json.loads(json.dumps(outer0_payload))
    moved_outer0["x"] = [float(moved_outer0["x"][0]) + 0.1, float(moved_outer0["x"][1])]
    moved_outer0["resume_policy"]["total_inner_iterations"] = 1
    moved_outer0_problem, _ = _problem(x0=moved_outer0["x"], base_bounds=((0.0, 5.0), (-5.0, 5.0)))
    with pytest.raises(ValueError, match="total_inner_iterations must be 0"):
        alm_adapter.validate_resume(moved_outer0_problem, controls, moved_outer0)

    moved_only_outer0 = json.loads(json.dumps(outer0_payload))
    moved_only_outer0["x"] = [float(moved_only_outer0["x"][0]) + 0.1, float(moved_only_outer0["x"][1])]
    with pytest.raises(ValueError, match="projected_initial_x0"):
        alm_adapter.validate_resume(moved_outer0_problem, controls, moved_only_outer0)

    bad_action_outer0 = json.loads(json.dumps(outer0_payload))
    bad_action_outer0["resume_policy"]["completed_action"] = "penalty_increase"
    with pytest.raises(ValueError, match="completed_action"):
        alm_adapter.validate_resume(outer0_problem, controls, bad_action_outer0)

    # Duplicate non-continuation entries for one outer iteration (DUPHIST) must fail.
    dup_hist = json.loads(json.dumps(base_payload))
    final_entry = json.loads(json.dumps(dup_hist["history"][-1]))
    dup_hist["history"] = [final_entry, json.loads(json.dumps(final_entry))]
    dup_hist["resume_policy"]["total_inner_iterations"] = (
        int(final_entry["inner_iterations"]) * 2
    )
    with pytest.raises(ValueError, match="subproblem_continue"):
        alm_adapter.validate_resume(res_problem, controls, dup_hist)

    # Exceeding per-outer continuation cap (max_subproblem_continuations + 1) or history_max_entries must fail.
    cont_entry = json.loads(json.dumps(final_entry))
    cont_entry["action"] = "subproblem_continue"
    cont_entry["inner_iterations"] = 0
    over_cont = json.loads(json.dumps(base_payload))
    max_per_outer = int(controls.max_subproblem_continuations) + 1
    over_cont["history"] = [json.loads(json.dumps(cont_entry)) for _ in range(max_per_outer)] + [
        json.loads(json.dumps(final_entry))
    ]
    over_cont["resume_policy"]["total_inner_iterations"] = int(final_entry["inner_iterations"])
    with pytest.raises(ValueError, match="max_subproblem_continuations"):
        alm_adapter.validate_resume(res_problem, controls, over_cont)

    cap = int(alm_adapter.history_max_entries() or 512)
    over_cap = json.loads(json.dumps(base_payload))
    over_cap["history"] = [json.loads(json.dumps(cont_entry)) for _ in range(cap)] + [
        json.loads(json.dumps(final_entry))
    ]
    over_cap["resume_policy"]["total_inner_iterations"] = int(final_entry["inner_iterations"])
    with pytest.raises(ValueError, match="history_max_entries"):
        alm_adapter.validate_resume(res_problem, controls, over_cap)

    # R13 Major #1: terminal completed_action resurrected with resume_eligible=True must fail.
    resurrected = json.loads(json.dumps(base_payload))
    resurrected["resume_policy"]["completed_action"] = "process_budget_exhausted"
    resurrected["history"][-1]["action"] = "process_budget_exhausted"
    with pytest.raises(ValueError, match="not a resumable non-terminal outer action"):
        alm_adapter.validate_resume(res_problem, controls, resurrected)

    # R13 Major #2: penalty mismatch vs history[-1].penalty and outer-0 penalty != penalty_init must fail.
    pen_mismatch = json.loads(json.dumps(base_payload))
    pen_mismatch["penalty"] = float(base_payload["penalty"]) * 0.5
    with pytest.raises(ValueError, match="disagrees with history"):
        alm_adapter.validate_resume(res_problem, controls, pen_mismatch)

    bad_outer0_pen = json.loads(json.dumps(outer0_payload))
    bad_outer0_pen["penalty"] = float(outer0_payload["penalty"]) * 2.0
    with pytest.raises(ValueError, match="disagrees with penalty_init"):
        alm_adapter.validate_resume(outer0_problem, controls, bad_outer0_pen)

    # R13 Minor #1 & R14 B1/Minor #3: real solver 512-step (complete) vs 513-step (truncated) outer-1 controls.
    # Build a fast problem that keeps taking small 1-iter continuation steps on outer 1.
    def _run_outer1_continuations(max_cont: int):
        p_big, _ = _problem(x0=(20.0, 5.0), limit=10.0, base_bounds=((0.0, 200.0), (-10.0, 10.0)))
        c_big = _controls(
            argv=(
                "--alm-max-outer",
                "3",
                "--alm-inner-chunk-maxiter",
                "1",
                "--alm-max-subproblem-continuations",
                str(max_cont),
                "--alm-feas-tol",
                "1e-12",
                "--alm-stationarity-tol",
                "1e-12",
                "--alm-trust-radius-init",
                "0.001",
                "--alm-trust-radius-grow",
                "1.0001",
                "--maxiter",
                str(max_cont + 5),
            )
        )
        captured: list[dict] = []

        def stop_at_outer1(ckpt):
            if int(ckpt.payload["resume_policy"]["completed_outer_iterations"]) == 1:
                captured.append(alm_adapter._owned_copy(ckpt.payload))
                raise _Boom("stop_outer1")

        with pytest.raises(_Boom):
            alm_adapter.run_alm(
                p_big, c_big, callbacks=alm_adapter.AlmCallbacks(on_outer_boundary=stop_at_outer1)
            )
        assert captured
        return p_big, c_big, captured[0]

    p512, c512, pay512 = _run_outer1_continuations(cap - 1)
    assert len(pay512["history"]) == cap
    p512_res, _ = _problem(x0=pay512["x"], limit=10.0, base_bounds=((0.0, 200.0), (-10.0, 10.0)))
    alm_adapter.validate_resume(p512_res, c512, pay512)
    # With max_cont=511 (max_possible=512 <= cap=512), no entry could be evicted -> +1 must be rejected!
    inflated512 = json.loads(json.dumps(pay512))
    inflated512["resume_policy"]["total_inner_iterations"] = (
        int(pay512["resume_policy"]["total_inner_iterations"]) + 1
    )
    with pytest.raises(ValueError, match="untruncated history"):
        alm_adapter.validate_resume(p512_res, c512, inflated512)

    # With max_cont=512 (513 real steps truncated to cap=512), genuine resume must succeed,
    # while inflating total_inner_iterations past the work bound (513 -> 514 with 1 attempt * 1 chunk) must fail!
    p513, c513, pay513 = _run_outer1_continuations(cap)
    assert len(pay513["history"]) == cap
    assert int(pay513["resume_policy"]["total_inner_iterations"]) > sum(
        int(e["inner_iterations"]) for e in pay513["history"]
    )
    p513_res, _ = _problem(x0=pay513["x"], limit=10.0, base_bounds=((0.0, 200.0), (-10.0, 10.0)))
    alm_adapter.validate_resume(p513_res, c513, pay513)

    c513_1att = _controls(
        argv=(
            "--alm-max-outer",
            "3",
            "--alm-inner-chunk-maxiter",
            "1",
            "--alm-max-inner-attempts",
            "1",
            "--alm-max-subproblem-continuations",
            str(cap),
            "--alm-feas-tol",
            "1e-12",
            "--alm-stationarity-tol",
            "1e-12",
            "--alm-trust-radius-init",
            "0.001",
            "--alm-trust-radius-grow",
            "1.0001",
            "--maxiter",
            str(cap + 5),
        )
    )
    inflated513 = json.loads(json.dumps(pay513))
    inflated513["resume_policy"]["total_inner_iterations"] = (
        int(pay513["resume_policy"]["total_inner_iterations"]) + 1
    )
    with pytest.raises(ValueError, match="maximum possible work bound"):
        alm_adapter.validate_resume(p513_res, c513_1att, inflated513)

    # R15 B1 & R16 B1/m1: genuine multi-outer 512-entry history (511 outer-1 + 1 outer-2, max_cont=510)
    # is proven complete; inflating total_inner_iterations by +1 or exceeding inner_attempts * chunk must fail!
    p_cross, _ = _problem(x0=(16.968, 5.0), limit=10.0, base_bounds=((0.0, 200.0), (-10.0, 10.0)))
    c_cross = _controls(
        argv=(
            "--alm-max-outer",
            "4",
            "--alm-inner-chunk-maxiter",
            "1",
            "--alm-max-subproblem-continuations",
            str(cap - 2),
            "--alm-feas-tol",
            "1e-12",
            "--alm-stationarity-tol",
            "1e-12",
            "--alm-trust-radius-init",
            "0.001",
            "--alm-trust-radius-grow",
            "1.0001",
            "--maxiter",
            str(cap * 3),
        )
    )
    pay_multi_list: list[dict] = []

    def stop_at_resumable_outer2(ckpt):
        rp = ckpt.payload["resume_policy"]
        if int(rp["completed_outer_iterations"]) == 2 and rp["resume_eligible"]:
            pay_multi_list.append(alm_adapter._owned_copy(ckpt.payload))
            raise _Boom("stop_outer2")

    with pytest.raises(_Boom):
        alm_adapter.run_alm(
            p_cross,
            c_cross,
            callbacks=alm_adapter.AlmCallbacks(on_outer_boundary=stop_at_resumable_outer2),
        )
    assert pay_multi_list
    pay_multi = pay_multi_list[0]
    assert len(pay_multi["history"]) == cap
    assert int(pay_multi["history"][0]["outer_iteration"]) == 1
    assert int(pay_multi["history"][-1]["outer_iteration"]) == 2
    p_multi_res, _ = _problem(
        x0=pay_multi["x"], limit=10.0, base_bounds=((0.0, 200.0), (-10.0, 10.0))
    )
    alm_adapter.validate_resume(p_multi_res, c_cross, pay_multi)
    inflated_multi = json.loads(json.dumps(pay_multi))
    inflated_multi["resume_policy"]["total_inner_iterations"] = (
        int(pay_multi["resume_policy"]["total_inner_iterations"]) + 1
    )
    with pytest.raises(ValueError, match="untruncated history"):
        alm_adapter.validate_resume(p_multi_res, c_cross, inflated_multi)

    # R16 B1: per-step inner_attempts * inner_chunk_maxiter bound applies unconditionally (untruncated too!).
    over_step_iters = json.loads(json.dumps(base_payload))
    over_step_iters["history"][0]["inner_attempts"] = 1
    over_step_iters["history"][0]["inner_iterations"] = 4
    over_step_iters["resume_policy"]["total_inner_iterations"] = sum(
        int(e["inner_iterations"]) for e in over_step_iters["history"]
    )
    with pytest.raises(ValueError, match="inner_attempts \\* inner_chunk_maxiter"):
        alm_adapter.validate_resume(res_problem, controls, over_step_iters)

    # R14 Major #2, R15 B2, R16 B2/m1: genuine penalty-only outer-2 checkpoint rejects:
    # (a) tampered sufficient_decrease_measure, (b) tampered sufficient_decrease_multipliers,
    # (c) both multiplier copies changed from 0 to 10 with matching measure, and
    # (d) predecessor penalty inconsistency (sd_pen 10->20, penalty 100->200).
    bad_sdm = json.loads(json.dumps(base_payload))
    bad_sdm["resume_policy"]["sufficient_decrease_measure"] = (
        float(bad_sdm["resume_policy"]["sufficient_decrease_measure"]) + 1.0
    )
    with pytest.raises(ValueError, match="sufficient_decrease_measure"):
        alm_adapter.validate_resume(res_problem, controls, bad_sdm)

    p_pen, _ = _problem(x0=(0.1, 5.0), limit=10.0, base_bounds=((0.0, 200.0), (-10.0, 10.0)))
    c_pen = _controls(
        argv=(
            "--alm-max-outer",
            "4",
            "--alm-inner-chunk-maxiter",
            "1",
            "--alm-trust-radius-init",
            "0.001",
            "--alm-trust-radius-grow",
            "1.0001",
            "--maxiter",
            "10",
        )
    )
    pen_saved: list[dict] = []

    def stop_pen_outer2(ckpt):
        rp = ckpt.payload["resume_policy"]
        if int(rp["completed_outer_iterations"]) == 2 and rp["resume_eligible"]:
            pen_saved.append(alm_adapter._owned_copy(ckpt.payload))
            raise _Boom("stop_pen_outer2")

    with pytest.raises(_Boom):
        alm_adapter.run_alm(
            p_pen, c_pen, callbacks=alm_adapter.AlmCallbacks(on_outer_boundary=stop_pen_outer2)
        )
    assert pen_saved
    pen_pay = pen_saved[0]
    assert pen_pay["resume_policy"]["completed_action"] == "penalty_increase"
    assert all(e["action"] == "penalty_increase" for e in pen_pay["history"])
    p_pen_res, _ = _problem(x0=pen_pay["x"], limit=10.0, base_bounds=((0.0, 200.0), (-10.0, 10.0)))
    alm_adapter.validate_resume(p_pen_res, c_pen, pen_pay)

    bad_sd_mult = json.loads(json.dumps(pen_pay))
    bad_sd_mult["resume_policy"]["sufficient_decrease_multipliers"] = [10.0]
    with pytest.raises(ValueError, match="sufficient_decrease_multipliers must equal multipliers"):
        alm_adapter.validate_resume(p_pen_res, c_pen, bad_sd_mult)

    both_mult_tamper = json.loads(json.dumps(pen_pay))
    both_mult_tamper["multipliers"] = [10.0]
    both_mult_tamper["resume_policy"]["sufficient_decrease_multipliers"] = [10.0]
    # Compute the exact measure for sd_mult=[10.0] at pen_pay["x"] so the measure check would pass
    # and the zero-multiplier-without-dual-update guard is what catches it.
    pen_raw = p_pen_res.evaluate(np.array(pen_pay["x"], dtype=np.float64))
    pen_hard_norm = float(pen_raw.hard_values[0]) / float(pen_pay["constraint_scales"][0])
    pen_sd_pen = float(pen_pay["resume_policy"]["sufficient_decrease_penalty"])
    both_mult_tamper["resume_policy"]["sufficient_decrease_measure"] = float(
        abs(max(pen_hard_norm, -10.0 / pen_sd_pen))
    )
    with pytest.raises(ValueError, match="no earlier history entry performed a dual_update"):
        alm_adapter.validate_resume(p_pen_res, c_pen, both_mult_tamper)

    # R17 B1: first dual_update with tampered predecessor multiplier (+10 on both copies) must fail.
    assert base_payload["resume_policy"]["completed_action"] == "dual_update"
    assert int(base_payload["resume_policy"]["completed_outer_iterations"]) == 1
    first_dual_tamper = json.loads(json.dumps(base_payload))
    first_dual_tamper["resume_policy"]["sufficient_decrease_multipliers"] = [10.0]
    first_dual_tamper["multipliers"] = [float(base_payload["multipliers"][0]) + 10.0]
    with pytest.raises(ValueError, match="no earlier history entry performed a dual_update"):
        alm_adapter.validate_resume(res_problem, controls, first_dual_tamper)

    # R17 B2: truncated outer-1 checkpoint (513 steps -> 512 entries) still anchors penalty_init and 0 multipliers!
    trunc_doubled = json.loads(json.dumps(pay513))
    trunc_doubled["penalty"] = float(pay513["penalty"]) * 2.0
    for entry in trunc_doubled["history"]:
        entry["penalty"] = float(entry["penalty"]) * 2.0
    trunc_doubled["resume_policy"]["sufficient_decrease_penalty"] = (
        float(pay513["resume_policy"]["sufficient_decrease_penalty"]) * 2.0
    )
    with pytest.raises(ValueError, match="disagrees with predecessor penalty"):
        alm_adapter.validate_resume(p513_res, c513, trunc_doubled)

    trunc_mult = json.loads(json.dumps(pay513))
    trunc_mult["multipliers"] = [10.0]
    trunc_mult["resume_policy"]["sufficient_decrease_multipliers"] = [10.0]
    p513_raw = p513_res.evaluate(np.array(pay513["x"], dtype=np.float64))
    p513_hard_norm = float(p513_raw.hard_values[0]) / float(pay513["constraint_scales"][0])
    p513_sd_pen = float(pay513["resume_policy"]["sufficient_decrease_penalty"])
    trunc_mult["resume_policy"]["sufficient_decrease_measure"] = float(
        abs(max(p513_hard_norm, -10.0 / p513_sd_pen))
    )
    with pytest.raises(ValueError, match="no earlier history entry performed a dual_update"):
        alm_adapter.validate_resume(p513_res, c513, trunc_mult)

    # R18b Major #1: over-cap penalty increase (penalty=1, scale=10, cap=5) must NOT be resumable,
    # while exact-cap increase (penalty=1, scale=10, cap=10) remains resumable!
    c_overcap = _controls(
        argv=(
            "--alm-max-outer",
            "4",
            "--alm-inner-chunk-maxiter",
            "1",
            "--alm-penalty-init",
            "1.0",
            "--alm-penalty-scale",
            "10.0",
            "--alm-penalty-max",
            "5.0",
            "--alm-trust-radius-init",
            "0.001",
            "--alm-trust-radius-grow",
            "1.0001",
            "--maxiter",
            "10",
        )
    )
    p_cap1, _ = _problem(x0=(0.1, 5.0), limit=10.0, base_bounds=((0.0, 200.0), (-10.0, 10.0)))
    cap_bounds: list[dict] = []
    alm_adapter.run_alm(
        p_cap1,
        c_overcap,
        callbacks=alm_adapter.AlmCallbacks(
            on_outer_boundary=lambda ckpt: cap_bounds.append(alm_adapter._owned_copy(ckpt.payload))
        ),
    )
    overcap_term = cap_bounds[-1]
    assert overcap_term["resume_policy"]["resume_eligible"] is False
    overcap_flipped = json.loads(json.dumps(overcap_term))
    overcap_flipped["resume_policy"]["resume_eligible"] = True
    overcap_flipped["resume_policy"]["termination_reason"] = None
    overcap_flipped["resume_policy"]["penalty_cap_reached"] = False
    overcap_flipped["resume_policy"]["penalty_cap_requested"] = None
    overcap_flipped["resume_policy"]["completed_action"] = "penalty_increase"
    overcap_flipped["history"][-1]["action"] = "penalty_increase"
    p_cap1_res, _ = _problem(
        x0=overcap_term["x"], limit=10.0, base_bounds=((0.0, 200.0), (-10.0, 10.0))
    )
    with pytest.raises(ValueError, match="exceed penalty_max"):
        alm_adapter.validate_resume(p_cap1_res, c_overcap, overcap_flipped)

    # Exact-cap increase (penalty=1, scale=10, cap=10) does NOT set penalty_cap_reached and remains resumable.
    c_exactcap = _controls(
        argv=(
            "--alm-max-outer",
            "4",
            "--alm-inner-chunk-maxiter",
            "1",
            "--alm-penalty-init",
            "1.0",
            "--alm-penalty-scale",
            "10.0",
            "--alm-penalty-max",
            "10.0",
            "--alm-trust-radius-init",
            "0.001",
            "--alm-trust-radius-grow",
            "1.0001",
            "--maxiter",
            "10",
        )
    )
    p_exact, _ = _problem(x0=(0.1, 5.0), limit=10.0, base_bounds=((0.0, 200.0), (-10.0, 10.0)))
    exact_bounds: list[dict] = []
    alm_adapter.run_alm(
        p_exact,
        c_exactcap,
        callbacks=alm_adapter.AlmCallbacks(
            on_outer_boundary=lambda ckpt: exact_bounds.append(alm_adapter._owned_copy(ckpt.payload))
        ),
    )
    exact_o1 = next(
        b for b in exact_bounds if int(b["resume_policy"]["completed_outer_iterations"]) == 1
    )
    assert np.isclose(float(exact_o1["penalty"]), 10.0, rtol=1e-12, atol=1e-12)
    assert exact_o1["resume_policy"]["penalty_cap_reached"] is False
    assert exact_o1["resume_policy"]["resume_eligible"] is True
    p_exact_res, _ = _problem(
        x0=exact_o1["x"], limit=10.0, base_bounds=((0.0, 200.0), (-10.0, 10.0))
    )
    alm_adapter.validate_resume(p_exact_res, c_exactcap, exact_o1)

    # Evicted-outer history starting at outer 2: unreachable penalty (20 vs {1, 10}) fails;
    # reachable penalty with a raising dual_update at history[0] + plain dual_update at history[-1]
    # must pass the post-eviction tolerance branch while an unreachable tolerance fails it.
    evicted_o2 = json.loads(json.dumps(pay513))
    for entry in evicted_o2["history"]:
        entry["outer_iteration"] = 2
        entry["penalty"] = 20.0
    evicted_o2["history"][-1]["penalty"] = 200.0
    evicted_o2["penalty"] = 200.0
    evicted_o2["resume_policy"]["completed_outer_iterations"] = 2
    evicted_o2["resume_policy"]["sufficient_decrease_penalty"] = 20.0
    with pytest.raises(ValueError, match="not reachable from penalty_init"):
        alm_adapter.validate_resume(p513_res, c513, evicted_o2)

    c_ev_tol = _controls(
        argv=(
            "--alm-max-outer",
            "5",
            "--alm-max-subproblem-continuations",
            "520",
            "--alm-inner-chunk-maxiter",
            "1",
            "--alm-penalty-init",
            "1.0",
            "--alm-penalty-scale",
            "2.0",
            "--alm-penalty-max",
            "100.0",
            "--maxiter",
            "2000",
        )
    )
    ev_tol_pay = json.loads(json.dumps(pay513))
    assert len(ev_tol_pay["history"]) == int(alm_adapter.history_max_entries())
    ev_tol_pay["history"][0]["outer_iteration"] = 2
    ev_tol_pay["history"][0]["action"] = "dual_update"
    ev_tol_pay["history"][0]["penalty"] = 2.0
    for entry in ev_tol_pay["history"][1:-1]:
        entry["outer_iteration"] = 3
        entry["action"] = "subproblem_continue"
        entry["penalty"] = 2.0
    ev_tol_pay["history"][-1]["outer_iteration"] = 3
    ev_tol_pay["history"][-1]["action"] = "dual_update"
    ev_tol_pay["history"][-1]["penalty"] = 2.0
    ev_tol_pay["penalty"] = 2.0
    ev_tol_pay["multipliers"] = [0.0]
    ev_tol_pay["resume_policy"]["completed_outer_iterations"] = 3
    ev_tol_pay["resume_policy"]["completed_action"] = "dual_update"
    ev_tol_pay["resume_policy"]["sufficient_decrease_penalty"] = 2.0
    ev_tol_pay["resume_policy"]["sufficient_decrease_multipliers"] = [0.0]
    p513_raw_ev = p513_res.evaluate(np.array(ev_tol_pay["x"], dtype=np.float64))
    p513_h_ev = float(p513_raw_ev.hard_values[0]) / float(ev_tol_pay["constraint_scales"][0])
    ev_tol_pay["resume_policy"]["sufficient_decrease_measure"] = float(abs(max(p513_h_ev, 0.0)))
    ev_tol_pay["trust_radius"] = float(c_ev_tol.trust_radius_init)
    ev_tol_pay["history"][-1]["trust_radius"] = float(c_ev_tol.trust_radius_init)
    ev_settings = alm_adapter._alm_settings(c_ev_tol, p513_res.stage, False)
    base_f2, base_s2 = alm_adapter.alm_penalty_schedule_tolerances(ev_settings, 2.0)
    # history[0] raised penalty (reset to base_f2, base_s2), then history[-1] divided once by 2.0.
    ev_tol_pay["resume_policy"]["update_feasibility_tol"] = max(
        base_f2 / 2.0, float(ev_settings.feasibility_tol)
    )
    ev_tol_pay["resume_policy"]["update_stationarity_tol"] = max(
        base_s2 / 2.0, float(ev_settings.stationarity_tol)
    )
    alm_adapter.validate_resume(p513_res, c_ev_tol, ev_tol_pay)

    ev_tol_bad = json.loads(json.dumps(ev_tol_pay))
    ev_tol_bad["resume_policy"]["update_feasibility_tol"] = float(base_f2) * 5.0
    with pytest.raises(ValueError, match="not reachable from penalty"):
        alm_adapter.validate_resume(p513_res, c_ev_tol, ev_tol_bad)

    # Impossible 3rd division in 3 outers with 1 mandatory raise must be rejected.
    ev_tol_overdiv = json.loads(json.dumps(ev_tol_pay))
    ev_tol_overdiv["resume_policy"]["update_feasibility_tol"] = max(
        base_f2 / 8.0, float(ev_settings.feasibility_tol)
    )
    ev_tol_overdiv["resume_policy"]["update_stationarity_tol"] = max(
        base_s2 / 8.0, float(ev_settings.stationarity_tol)
    )
    with pytest.raises(ValueError, match="not reachable from penalty"):
        alm_adapter.validate_resume(p513_res, c_ev_tol, ev_tol_overdiv)

    # When history[0] at outer 2 required 2 raises (penalty=4.0), history[0] is necessarily the last
    # raise, so a tightened stationarity tolerance with no post-index-0 stall must be rejected.
    ev_known_raise = json.loads(json.dumps(ev_tol_pay))
    for entry in ev_known_raise["history"]:
        entry["penalty"] = 4.0
        entry["meaningful_progress"] = True
    ev_known_raise["penalty"] = 4.0
    ev_known_raise["resume_policy"]["sufficient_decrease_penalty"] = 4.0
    base_f4, base_s4 = alm_adapter.alm_penalty_schedule_tolerances(ev_settings, 4.0)
    ev_known_raise["resume_policy"]["update_feasibility_tol"] = max(
        base_f4 / 2.0, float(ev_settings.feasibility_tol)
    )
    ev_known_raise["resume_policy"]["update_stationarity_tol"] = max(
        base_s4 / 20.0, float(ev_settings.stationarity_tol)
    )
    with pytest.raises(ValueError, match="update tolerances"):
        alm_adapter.validate_resume(p513_res, c_ev_tol, ev_known_raise)

    # Exact float penalty equality rejects 1-ULP mutations and near-cap dual_update checkpoints,
    # and strict floor rejects tolerances below stationarity_tol even when stationarity_tol == 1e-12.
    one_ulp_pen = json.loads(json.dumps(exact_o1))
    one_ulp_pen["penalty"] = float(np.nextafter(float(exact_o1["penalty"]), 0.0))
    one_ulp_pen["history"][-1]["penalty"] = one_ulp_pen["penalty"]
    with pytest.raises(ValueError, match="disagrees with"):
        alm_adapter.validate_resume(p_exact_res, c_exactcap, one_ulp_pen)

    near_cap = float(np.nextafter(1.0, np.inf))
    c_nearcap = _controls(
        argv=(
            "--alm-max-outer",
            "4",
            "--alm-inner-chunk-maxiter",
            "1",
            "--alm-penalty-init",
            "1.0",
            "--alm-penalty-scale",
            "10.0",
            "--alm-penalty-max",
            repr(near_cap),
            "--alm-trust-radius-init",
            "0.001",
            "--alm-trust-radius-grow",
            "1.0001",
            "--maxiter",
            "10",
        )
    )
    p_nc, _ = _problem(x0=(0.1, 5.0), limit=10.0, base_bounds=((0.0, 200.0), (-10.0, 10.0)))
    nc_bounds: list[dict] = []
    alm_adapter.run_alm(
        p_nc,
        c_nearcap,
        callbacks=alm_adapter.AlmCallbacks(
            on_outer_boundary=lambda ckpt: nc_bounds.append(alm_adapter._owned_copy(ckpt.payload))
        ),
    )
    nc_term = nc_bounds[-1]
    assert nc_term["resume_policy"]["resume_eligible"] is False
    nc_flipped = json.loads(json.dumps(nc_term))
    nc_flipped["resume_policy"]["resume_eligible"] = True
    nc_flipped["resume_policy"]["termination_reason"] = None
    nc_flipped["resume_policy"]["penalty_cap_reached"] = False
    nc_flipped["resume_policy"]["penalty_cap_requested"] = None
    nc_flipped["resume_policy"]["completed_action"] = "dual_update"
    nc_flipped["history"][-1]["action"] = "dual_update"
    p_nc_res, _ = _problem(
        x0=nc_term["x"], limit=10.0, base_bounds=((0.0, 200.0), (-10.0, 10.0))
    )
    with pytest.raises(ValueError, match="disagrees with"):
        alm_adapter.validate_resume(p_nc_res, c_nearcap, nc_flipped)

    c_small_floor = _controls(
        argv=(
            "--alm-max-outer",
            "4",
            "--alm-inner-chunk-maxiter",
            "1",
            "--alm-penalty-init",
            "1e11",
            "--alm-penalty-scale",
            "10.0",
            "--alm-penalty-max",
            "1e12",
            "--alm-stationarity-tol",
            "1e-12",
            "--alm-trust-radius-init",
            "0.001",
            "--alm-trust-radius-grow",
            "1.0001",
            "--maxiter",
            "10",
        )
    )
    p_sf, _ = _problem(x0=(0.1, 5.0), limit=10.0, base_bounds=((0.0, 200.0), (-10.0, 10.0)))
    sf_bounds: list[dict] = []
    alm_adapter.run_alm(
        p_sf,
        c_small_floor,
        callbacks=alm_adapter.AlmCallbacks(
            on_outer_boundary=lambda ckpt: sf_bounds.append(alm_adapter._owned_copy(ckpt.payload))
        ),
    )
    sf_o1 = next(
        b for b in sf_bounds if int(b["resume_policy"]["completed_outer_iterations"]) == 1
    )
    assert sf_o1["resume_policy"]["resume_eligible"] is True
    p_sf_res, _ = _problem(x0=sf_o1["x"], limit=10.0, base_bounds=((0.0, 200.0), (-10.0, 10.0)))
    alm_adapter.validate_resume(p_sf_res, c_small_floor, sf_o1)
    sf_below_floor = json.loads(json.dumps(sf_o1))
    sf_below_floor["resume_policy"]["update_stationarity_tol"] = 1e-18
    with pytest.raises(ValueError, match="below stationarity_tol"):
        alm_adapter.validate_resume(p_sf_res, c_small_floor, sf_below_floor)

    # R18b Major #3 & R19 continuation-tightening path: altered update_stationarity_tol after a
    # penalty increase must fail, while a continuation-tightened stationarity tol after a stall
    # subproblem_continue stays valid when within [stationarity_tol, scheduled_tol].
    bad_tol_pay = json.loads(json.dumps(pen_pay))
    bad_tol_pay["resume_policy"]["update_stationarity_tol"] = (
        float(pen_pay["resume_policy"]["update_stationarity_tol"]) * 10.0
    )
    with pytest.raises(ValueError, match="update tolerances"):
        alm_adapter.validate_resume(p_pen_res, c_pen, bad_tol_pay)

    # Stall subproblem_continue BEFORE a penalty-raising dual_update still resets tolerances.
    base_last = json.loads(json.dumps(base_payload["history"][-1]))
    assert float(base_payload["penalty"]) > float(controls.penalty_init)
    stall_reset_pay = json.loads(json.dumps(base_payload))
    stall_before_raise = json.loads(json.dumps(base_last))
    stall_before_raise["action"] = "subproblem_continue"
    stall_before_raise["meaningful_progress"] = False
    stall_before_raise["inner_iterations"] = 0
    stall_before_raise["inner_attempts"] = 1
    stall_before_raise["penalty"] = float(base_payload["resume_policy"]["sufficient_decrease_penalty"])
    stall_reset_pay["history"] = [stall_before_raise, base_last]
    stall_reset_pay["resume_policy"]["total_inner_iterations"] = int(
        base_last["inner_iterations"]
    )
    stall_reset_pay["resume_policy"]["update_stationarity_tol"] = (
        float(base_payload["resume_policy"]["update_stationarity_tol"]) * 0.5
    )
    with pytest.raises(ValueError, match="update tolerances"):
        alm_adapter.validate_resume(res_problem, controls, stall_reset_pay)

    # Stall subproblem_continue with NO subsequent penalty raise keeps continuation-tightened tol
    # inside [stationarity_tol, scheduled_tol] while rejecting values above scheduled_tol.
    c_noraise = _controls(argv=("--alm-max-outer", "3", "--maxiter", "5"))
    p_noraise, _ = _problem(x0=(0.1, 0.2), base_bounds=((0.0, 5.0), (-5.0, 5.0)))
    noraise_saved: list[dict] = []
    alm_adapter.run_alm(
        p_noraise,
        c_noraise,
        callbacks=alm_adapter.AlmCallbacks(
            on_outer_boundary=lambda ckpt: noraise_saved.append(
                alm_adapter._owned_copy(ckpt.payload)
            )
        ),
    )
    noraise_o1 = next(
        p for p in noraise_saved if int(p["resume_policy"]["completed_outer_iterations"]) == 1
    )
    assert noraise_o1["resume_policy"]["completed_action"] == "dual_update"
    assert float(noraise_o1["penalty"]) == float(c_noraise.penalty_init)
    assert float(noraise_o1["resume_policy"]["update_stationarity_tol"]) > (
        float(c_noraise.stationarity_tol) * 4.0
    )
    p_noraise_res, _ = _problem(x0=noraise_o1["x"], base_bounds=((0.0, 5.0), (-5.0, 5.0)))
    stall_tight_pay = json.loads(json.dumps(noraise_o1))
    nr_last = json.loads(json.dumps(noraise_o1["history"][-1]))
    stall_cont = json.loads(json.dumps(nr_last))
    stall_cont["action"] = "subproblem_continue"
    stall_cont["meaningful_progress"] = False
    stall_cont["inner_iterations"] = 0
    stall_cont["inner_attempts"] = 1
    stall_cont["penalty"] = float(noraise_o1["penalty"])
    stall_tight_pay["history"] = [stall_cont, nr_last]
    stall_tight_pay["resume_policy"]["update_stationarity_tol"] = (
        float(noraise_o1["resume_policy"]["update_stationarity_tol"]) * 0.5
    )
    alm_adapter.validate_resume(p_noraise_res, c_noraise, stall_tight_pay)
    stall_above_pay = json.loads(json.dumps(stall_tight_pay))
    stall_above_pay["resume_policy"]["update_stationarity_tol"] = (
        float(noraise_o1["resume_policy"]["update_stationarity_tol"]) * 2.0
    )
    with pytest.raises(ValueError, match="continuation-tightened range"):
        alm_adapter.validate_resume(p_noraise_res, c_noraise, stall_above_pay)

    bad_pen_pair = json.loads(json.dumps(pen_pay))
    bad_pen_pair["penalty"] = float(pen_pay["penalty"]) * 2.0
    bad_pen_pair["history"][-1]["penalty"] = float(pen_pay["penalty"]) * 2.0
    bad_pen_pair["resume_policy"]["sufficient_decrease_penalty"] = (
        float(pen_pay["resume_policy"]["sufficient_decrease_penalty"]) * 2.0
    )
    with pytest.raises(ValueError, match="disagrees with penalty increase"):
        alm_adapter.validate_resume(p_pen_res, c_pen, bad_pen_pair)

    # R14 Major #3: outer-0 checkpoint with injected best_feasible must fail.
    outer0_bf = json.loads(json.dumps(outer0_payload))
    outer0_bf["best_feasible"] = json.loads(json.dumps(base_payload["best_feasible"]))
    assert outer0_bf["best_feasible"] is not None
    with pytest.raises(ValueError, match="outer-0 best_feasible must be None"):
        alm_adapter.validate_resume(outer0_problem, controls, outer0_bf)

    # R14 Minor #1: malformed inner_options['maxiter'] (bool or dict) must fail.
    for bad_maxiter in (True, {"bad": 1}):
        bad_opt = json.loads(json.dumps(base_payload))
        bad_opt["inner_options"]["maxiter"] = bad_maxiter
        with pytest.raises(ValueError, match="inner_options\\['maxiter'\\]"):
            alm_adapter.validate_resume(res_problem, controls, bad_opt)

    # R14 Major #1 & R15 m1: resumable sibling enforces action/penalty/radius/positive-scale/history-scale checks.
    bad_sib_scale = json.loads(json.dumps(base_payload))
    bad_sib_scale["constraint_scales"] = [-1.0]
    with pytest.raises(ValueError, match="constraint_scales must all be positive"):
        alm_adapter.validate_sibling_state(res_problem, controls, bad_sib_scale)

    bad_sib_hist_scale = json.loads(json.dumps(base_payload))
    bad_sib_hist_scale["constraint_scales"] = [float(base_payload["constraint_scales"][0]) * 2.0]
    with pytest.raises(ValueError, match="disagrees with history"):
        alm_adapter.validate_sibling_state(res_problem, controls, bad_sib_hist_scale)

    bad_sib_action = json.loads(json.dumps(base_payload))
    bad_sib_action["resume_policy"]["completed_action"] = "process_budget_exhausted"
    bad_sib_action["history"][-1]["action"] = "process_budget_exhausted"
    with pytest.raises(ValueError, match="not a resumable non-terminal outer action"):
        alm_adapter.validate_sibling_state(res_problem, controls, bad_sib_action)

    # R15 M1 & R16 m1: genuine solver-produced restored terminal checkpoint where
    # sufficient_decrease_penalty > restored incumbent penalty passes validate_sibling_state!
    p_term, _ = _problem(x0=(1.01, 5.0), limit=1.0, base_bounds=((0.0, 5.0), (-10.0, 10.0)))
    c_term = _controls(
        argv=(
            "--alm-max-outer",
            "4",
            "--alm-inner-chunk-maxiter",
            "1",
            "--alm-max-subproblem-continuations",
            "0",
            "--alm-trust-radius-init",
            "0.05",
            "--maxiter",
            "2",
        )
    )
    term_boundaries: list[dict] = []
    alm_adapter.run_alm(
        p_term,
        c_term,
        callbacks=alm_adapter.AlmCallbacks(
            on_outer_boundary=lambda ckpt: term_boundaries.append(alm_adapter._owned_copy(ckpt.payload))
        ),
    )
    assert term_boundaries
    terminal_payload = term_boundaries[-1]
    assert terminal_payload["resume_policy"]["resume_eligible"] is False
    assert (
        float(terminal_payload["resume_policy"]["sufficient_decrease_penalty"])
        > float(terminal_payload["penalty"])
    )
    p_term_res, _ = _problem(x0=terminal_payload["x"], limit=1.0, base_bounds=((0.0, 5.0), (-10.0, 10.0)))
    alm_adapter.validate_sibling_state(p_term_res, c_term, terminal_payload)
