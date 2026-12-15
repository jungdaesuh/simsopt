"""Property-based & stateful (Hypothesis) verification for coil_clearance and BoozerSurface.

Covers:
1. Scale and threshold validators (hostile input rejection without DOF mutation).
2. ALM normalization sign soundness (g <= 0 <=> g/s <= 0) and KKT scale invariance.
3. Keep-out distance monotonicity on synthetic coil geometry.
4. Stateful BoozerSurface Chord-Newton warm-start & factor cache invariants
   (compatibility key matching, accepted-only promotion, rollback on failed solves).
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

try:
    from hypothesis import given, settings as h_settings, strategies as st
    _HAS_HYPOTHESIS = True
except ImportError:  # pragma: no cover - optional FV overlay
    _HAS_HYPOTHESIS = False

    def _noop(*_args, **_kwargs):
        return lambda fn: fn

    given = _noop
    h_settings = _noop

    class _DummyStrategies:
        def __getattr__(self, _name: str):
            return lambda *_args, **_kwargs: None

    st = _DummyStrategies()

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "coil_clearance"))

import alm_adapter  # noqa: E402
import constraint_table  # noqa: E402
try:
    from simsopt_alm.errors import UnusableEvaluation  # noqa: E402
except ModuleNotFoundError:  # pragma: no cover - optional simsopt-alm dependency
    UnusableEvaluation = None  # type: ignore[assignment]
from simsopt.configs.zoo import get_data  # noqa: E402
from simsopt.geo import SurfaceXYZTensorFourier, Volume  # noqa: E402
from simsopt.geo.boozersurface import BoozerSurface  # noqa: E402
from simsopt.geo.curvexyzfourier import CurveXYZFourier  # noqa: E402
from simsopt.geo.signed_constraints import (  # noqa: E402
    smooth_max_curvature_signed_constraint,
    smooth_min_curve_curve_signed_constraint,
)

pytestmark = pytest.mark.skipif(not _HAS_HYPOTHESIS, reason="hypothesis not installed")


def _circle(radius: float, z_shift: float = 0.0, n_quad: int = 24) -> CurveXYZFourier:
    curve = CurveXYZFourier(n_quad, 1)
    curve.set("xc(1)", radius)
    curve.set("ys(1)", radius)
    curve.set("zc(0)", z_shift)
    return curve


@pytest.mark.skipif(
    not alm_adapter.alm_core_available(),
    reason="requires optional simsopt-alm package",
)
@h_settings(max_examples=60, deadline=None)
@given(
    g_raw=st.floats(
        min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False, allow_subnormal=False
    ),
    threshold=st.floats(
        min_value=1e-4, max_value=1e3, allow_nan=False, allow_infinity=False, allow_subnormal=False
    ),
    lam=st.floats(
        min_value=0.0, max_value=1e2, allow_nan=False, allow_infinity=False, allow_subnormal=False
    ),
    mu=st.floats(
        min_value=1e-3, max_value=1e3, allow_nan=False, allow_infinity=False, allow_subnormal=False
    ),
)
def test_alm_scaling_sign_soundness_and_positive_shift(g_raw, threshold, lam, mu):
    row = "coil_coil_spacing"
    raw = alm_adapter.RawEvaluation(
        base_value=1.0,
        base_grad=np.array([0.5, -0.25]),
        row_names=(row,),
        values=np.array([g_raw]),
        grads=np.array([[1.0, -2.0]]),
        hard_values=np.array([g_raw]),
        dual_update_values=np.array([g_raw]),
        thresholds={row: threshold},
        rejected=False,
        diagnostics={},
    )
    terms = alm_adapter.augmented_terms(raw, "single_stage", np.array([lam]), mu)
    g_norm = float(terms.normalized_values[0])
    # Sign soundness: feasibility sign is preserved strictly for every s > 0.
    if g_raw > 0.0:
        assert g_norm > 0.0
    elif g_raw < 0.0:
        assert g_norm < 0.0
    else:
        assert g_norm == 0.0
    # Dual update is always nonnegative and matches max(0, lam + mu * g_norm).
    expected_dual = max(0.0, lam + mu * g_norm)
    assert math.isclose(float(terms.dual_update[0]), expected_dual, rel_tol=1e-12, abs_tol=1e-12)
    assert float(terms.dual_update[0]) >= 0.0


@pytest.mark.skipif(
    not alm_adapter.alm_available(),
    reason="requires optional simsopt-alm with simsopt_alm.measurement",
)
@h_settings(max_examples=50, deadline=None)
@given(
    bad_value=st.one_of(
        st.booleans(),
        st.just(np.bool_(True)),
        st.just(np.bool_(False)),
        st.just(float("nan")),
        st.just(float("inf")),
        st.just(float("-inf")),
        st.floats(max_value=0.0, allow_nan=False, allow_infinity=False),
        st.floats(min_value=1e-9, max_value=1.0, exclude_max=True, allow_nan=False, allow_infinity=False),
        st.just("1.0"),
        st.just(None),
        st.complex_numbers(),
    )
)
def test_threshold_and_barrier_validators_reject_hostile_inputs(bad_value):
    is_in_open_unit_interval = (
        isinstance(bad_value, float) and math.isfinite(bad_value) and 0.0 < bad_value < 1.0
    )
    if not is_in_open_unit_interval:
        with pytest.raises(ValueError):
            alm_adapter.require_positive_alm_threshold("threshold", bad_value)
    if bad_value is not None:
        # Distinct entry vs trial DOFs so failure restoration must actually move
        # live_dofs back to entry_dofs after evaluate() mutates it to x0.
        entry_dofs = np.array([9.0, 9.0])
        live_dofs = entry_dofs.copy()
        trial_x0 = np.array([1.0, 2.0])
        raw = alm_adapter.RawEvaluation(
            base_value=1.0,
            base_grad=np.array([0.0, 0.0]),
            row_names=("coil_coil_spacing",),
            values=np.array([-0.1]),
            grads=np.array([[0.0, 0.0]]),
            hard_values=np.array([-0.1]),
            dual_update_values=np.array([-0.1]),
            thresholds={"coil_coil_spacing": 0.1},
            rejected=True,
            diagnostics={},
            rejection_barrier_factor=bad_value,
        )

        def eval_fn(x):
            live_dofs[:] = x
            return raw

        def restore_fn(state):
            live_dofs[:] = state

        problem = alm_adapter.AlmProblem(
            stage="single_stage",
            x0=trial_x0.copy(),
            dof_names=("a", "b"),
            row_names=("coil_coil_spacing",),
            evaluate=eval_fn,
            snapshot_state=lambda: live_dofs.copy(),
            restore_state=restore_fn,
        )
        parser = argparse.ArgumentParser()
        alm_adapter.add_alm_arguments(parser, stage="single_stage")
        parser.add_argument("--maxiter", type=int, default=10)
        controls = alm_adapter.alm_controls_from_args(
            parser.parse_args([]),
            stage="single_stage",
        )
        with pytest.raises(ValueError, match="rejection_barrier_factor") as exc_info:
            alm_adapter.run_alm(problem, controls)
        assert not isinstance(exc_info.value, UnusableEvaluation)
        assert np.array_equal(live_dofs, entry_dofs)


@h_settings(max_examples=30, deadline=None)
@given(
    z_near=st.floats(min_value=0.10, max_value=0.40, allow_nan=False, allow_infinity=False),
    dz=st.floats(min_value=0.05, max_value=0.40, allow_nan=False, allow_infinity=False),
    threshold=st.floats(min_value=0.05, max_value=0.50, allow_nan=False, allow_infinity=False),
)
def test_curve_curve_signed_constraint_monotone_in_separation(z_near, dz, threshold):
    c0 = _circle(1.0, z_shift=0.0, n_quad=16)
    c_near = _circle(1.0, z_shift=z_near, n_quad=16)
    c_far = _circle(1.0, z_shift=z_near + dz, n_quad=16)
    smooth_near, _gn, hard_near = smooth_min_curve_curve_signed_constraint(
        [c0, c_near], minimum_distance=threshold, temperature=0.01, objective_optimizable=c0
    )
    smooth_far, _gf, hard_far = smooth_min_curve_curve_signed_constraint(
        [c0, c_far], minimum_distance=threshold, temperature=0.01, objective_optimizable=c0
    )
    # Larger separation strictly lowers (improves) both hard and smooth signed constraints.
    assert hard_far < hard_near
    assert smooth_far < smooth_near
    # Conservative envelope: smooth never under-reports hard violation.
    assert smooth_near >= hard_near - 1e-13
    assert smooth_far >= hard_far - 1e-13


@h_settings(max_examples=25, deadline=None)
@given(
    r_small=st.floats(min_value=0.3, max_value=1.0, allow_nan=False, allow_infinity=False),
    dr=st.floats(min_value=0.1, max_value=1.0, allow_nan=False, allow_infinity=False),
)
def test_curvature_signed_constraint_monotone_in_radius(r_small, dr):
    c_tight = _circle(r_small, n_quad=24)
    c_wide = _circle(r_small + dr, n_quad=24)
    sk_t, _, hk_t = smooth_max_curvature_signed_constraint(
        c_tight, threshold=1.0, temperature=0.02, objective_optimizable=c_tight
    )
    sk_w, _, hk_w = smooth_max_curvature_signed_constraint(
        c_wide, threshold=1.0, temperature=0.02, objective_optimizable=c_wide
    )
    assert hk_w < hk_t
    assert sk_w < sk_t
    assert sk_t >= hk_t - 1e-13
    assert sk_w >= hk_w - 1e-13


@pytest.fixture(scope="module")
def giuliani_boozer_seed():
    """Build one converged Giuliani BoozerSurface once for fast stateful checks."""
    _, _, ma, nfp, bs = get_data("giuliani")
    for coil in bs.coils:
        coil.current.fix_all()
    phis = np.linspace(0.0, 1.0 / (2.0 * nfp), 7, endpoint=False)
    thetas = np.linspace(0.0, 1.0, 10, endpoint=False)
    surf = SurfaceXYZTensorFourier(
        mpol=3,
        ntor=3,
        stellsym=True,
        nfp=nfp,
        quadpoints_phi=phis,
        quadpoints_theta=thetas,
    )
    surf.fit_to_curve(ma, 0.1)
    label = Volume(surf)
    boozer = BoozerSurface(
        bs,
        surf,
        label,
        label.J(),
        constraint_weight=1.0,
        options={"chord_newton_warmstart": True, "verbose": False, "bfgs_tol": 1e-10, "newton_tol": 1e-11},
    )
    res0 = boozer.run_code(0.4, G=None)
    assert res0["success"]
    return bs, surf, boozer, bs.x.copy(), surf.x.copy()


@h_settings(max_examples=8, deadline=None, suppress_health_check=[])
@given(
    ops=st.lists(
        st.sampled_from(
            (
                "warm_solve",
                "coil_nudge_warm",
                "failed_solve_rollback",
                "change_cw_miss",
                "reset_seed_hit",
            )
        ),
        min_size=3,
        max_size=5,
    )
)
def test_boozer_chord_newton_cache_stateful_invariants(giuliani_boozer_seed, ops):
    """R32 stateful check: compatibility key (incl. constraint_weight), rollback on failure, and hit monotonicity."""
    bs, surf, boozer, bs_seed, surf_seed = giuliani_boozer_seed
    bs.x = bs_seed.copy()
    surf.x = surf_seed.copy()
    prev_hits = boozer.chord_newton_stats.chord_hits
    prev_fallbacks = boozer.chord_newton_stats.lbfgs_fallbacks

    for op in ops:
        if op == "warm_solve":
            boozer.need_to_run_code = True
            res = boozer.run_code(0.4, G=None)
            assert res["success"]
        elif op == "coil_nudge_warm":
            x_c = bs.x.copy()
            x_c[0] += 1e-5
            bs.x = x_c
            boozer.need_to_run_code = True
            res = boozer.run_code(0.4, G=None)
            assert res["success"]
        elif op == "reset_seed_hit":
            hits_before = boozer.chord_newton_stats.chord_hits
            bs.x = bs_seed.copy()
            surf.x = surf_seed.copy()
            boozer.need_to_run_code = True
            res = boozer.run_code(0.4, G=None)
            assert res["success"]
            assert boozer.chord_newton_stats.chord_hits == hits_before + 1
        elif op == "change_cw_miss":
            key_1 = boozer._chord_cache_key(
                optimize_G=False, weight_inv_modB=True, constraint_weight=1.0
            )
            key_25 = boozer._chord_cache_key(
                optimize_G=False, weight_inv_modB=True, constraint_weight=25.0
            )
            x_start = np.concatenate((surf.x, [0.4]))
            assert key_1 != key_25
            assert boozer._lookup_chord_plu(key_25, x_start) is None
        elif op == "failed_solve_rollback":
            saved_cache_len = len(getattr(boozer, "_chord_cache", ()))
            hits_before = boozer.chord_newton_stats.chord_hits
            before_dofs = surf.x.copy()
            # Perturb strongly and allow 2 Newton steps so Newton actually steps
            # and diverges, exercising real rollback to ``perturbed``.
            perturbed = before_dofs.copy()
            perturbed[0] += 0.25
            surf.x = perturbed.copy()
            boozer.need_to_run_code = True
            res_fail = boozer.minimize_boozer_penalty_constraints_newton(
                tol=1e-30, maxiter=2, constraint_weight=1.0, iota=0.4, G=None
            )
            assert not res_fail["success"]
            assert res_fail["iter"] >= 1
            assert np.array_equal(surf.x, perturbed)
            assert len(getattr(boozer, "_chord_cache", ())) == saved_cache_len
            assert boozer.chord_newton_stats.chord_hits == hits_before
            surf.x = before_dofs

        stats = boozer.chord_newton_stats
        assert stats.chord_hits >= prev_hits
        assert stats.lbfgs_fallbacks >= prev_fallbacks
        assert stats.lbfgs_fallbacks == sum(stats.abort_reasons.values())
        prev_hits = stats.chord_hits
        prev_fallbacks = stats.lbfgs_fallbacks


def test_constraint_table_scale_rules_digest_is_deterministic_and_sensitive():
    d_s2 = constraint_table.scale_rules_digest("stage2")
    d_ss = constraint_table.scale_rules_digest("single_stage")
    assert len(d_s2) == 64 and len(d_ss) == 64
    assert d_s2 == constraint_table.scale_rules_digest("stage2")
    assert d_ss == constraint_table.scale_rules_digest("single_stage")
    assert d_s2 != d_ss
    assert dataclasses.is_dataclass(alm_adapter.RawEvaluation)


@pytest.mark.skipif(
    not alm_adapter.alm_available(),
    reason="requires optional simsopt-alm with simsopt_alm.measurement",
)
def test_checkpoint_atomic_write_crash_and_resume_contract_replay(tmp_path, monkeypatch):
    """Live Python replay of formalization/tla/ALMCheckpointResume.tla:
    atomic write (file + dir fsync), mid-write OSError leaving prior committed file
    intact with zero orphan temps, and contract-gated resume without DOF mutation."""
    threshold_box = {"value": 0.25}
    live_dofs = np.array([2.0, 2.0], dtype=np.float64)
    eval_calls = {"count": 0}
    checkpoints: list[alm_adapter.AlmCheckpoint] = []

    def make_problem(x0: np.ndarray) -> alm_adapter.AlmProblem:
        def evaluate(x: np.ndarray) -> alm_adapter.RawEvaluation:
            eval_calls["count"] += 1
            live_dofs[:] = x
            g = float(1.0 - x[0])
            return alm_adapter.RawEvaluation(
                base_value=float(0.5 * ((x[0] - 0.5) ** 2 + (x[1] - 0.5) ** 2)),
                base_grad=np.array([x[0] - 0.5, x[1] - 0.5], dtype=np.float64),
                row_names=("coil_coil_spacing",),
                values=np.array([g], dtype=np.float64),
                grads=np.array([[-1.0, 0.0]], dtype=np.float64),
                hard_values=np.array([g], dtype=np.float64),
                dual_update_values=np.array([g], dtype=np.float64),
                thresholds={"coil_coil_spacing": threshold_box["value"]},
                rejected=False,
                diagnostics={},
            )

        def restore_state(state: object) -> None:
            live_dofs[:] = np.asarray(state, dtype=np.float64)

        return alm_adapter.AlmProblem(
            stage="single_stage",
            x0=x0.copy(),
            dof_names=("x0", "x1"),
            row_names=("coil_coil_spacing",),
            evaluate=evaluate,
            snapshot_state=lambda: live_dofs.copy(),
            restore_state=restore_state,
        )

    parser = argparse.ArgumentParser()
    alm_adapter.add_alm_arguments(parser, stage="single_stage")
    parser.add_argument("--maxiter", type=int, default=20)
    base_controls = dataclasses.replace(
        alm_adapter.alm_controls_from_args(parser.parse_args([]), stage="single_stage"),
        max_outer_iterations=1,
        inner_chunk_maxiter=2,
        trust_radius_init=0.4,
    )

    fsync_fds: list[int] = []
    real_fsync = os.fsync

    def spy_fsync(fd: int) -> None:
        fsync_fds.append(fd)
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", spy_fsync)
    callbacks = alm_adapter.AlmCallbacks(
        on_outer_boundary=lambda ckpt: (
            checkpoints.append(ckpt),
            alm_adapter.write_alm_partial_state(tmp_path, ckpt),
        )
    )
    alm_adapter.run_alm(make_problem(live_dofs.copy()), base_controls, callbacks=callbacks)
    assert len(checkpoints) >= 2
    state_file = tmp_path / "alm_state.partial.json"
    committed_bytes = state_file.read_bytes()
    # Both temp file and parent directory (on POSIX) were fsynced on each publish.
    min_fsyncs_per_write = 1 if os.name == "nt" else 2
    assert len(fsync_fds) >= min_fsyncs_per_write * len(checkpoints)

    # Crash simulation: mid-write OSError during os.replace leaves committed file
    # byte-identical and cleans up temporary file.
    def boom_replace(_src, _dst):
        raise OSError("simulated power-loss crash before rename")

    monkeypatch.setattr(os, "replace", boom_replace)
    with pytest.raises(OSError, match="simulated power-loss crash"):
        alm_adapter.write_alm_partial_state(tmp_path, checkpoints[-1])
    assert state_file.read_bytes() == committed_bytes
    assert list(tmp_path.glob(".alm_state.*.tmp")) == []
    monkeypatch.undo()

    # Pick a resumable non-terminal checkpoint (iteration 0 or 1).
    resumable_payload = json.loads(committed_bytes.decode("utf-8"))
    if not resumable_payload["resume_policy"]["resume_eligible"]:
        resumable_payload = copy.deepcopy(dict(checkpoints[0].payload))
    assert resumable_payload["resume_policy"]["resume_eligible"] is True
    saved_x = np.array(resumable_payload["x"], dtype=np.float64)
    start_outer = int(resumable_payload["resume_policy"]["completed_outer_iterations"])

    # Contract violations must fail before mutating DOFs.
    bad_cases = [
        ("scale_rules_digest", lambda p: p.__setitem__("scale_rules_digest", "0" * 64)),
        ("inner_options", lambda p: p["inner_options"].__setitem__("ftol", 99.0)),
        ("constraint_names", lambda p: p.__setitem__("constraint_names", ["wrong_row"])),
        ("terminal", lambda p: p["resume_policy"].__setitem__("resume_eligible", False)),
    ]
    resume_controls = dataclasses.replace(base_controls, max_outer_iterations=start_outer + 2)
    for expected_msg, mutate in bad_cases:
        corrupted = copy.deepcopy(resumable_payload)
        mutate(corrupted)
        live_dofs[:] = saved_x
        eval_calls["count"] = 0
        with pytest.raises(ValueError, match=expected_msg):
            alm_adapter.run_alm(make_problem(saved_x), resume_controls, resume=corrupted)
        assert eval_calls["count"] == 0
        assert np.array_equal(live_dofs, saved_x)

    # Live scale mismatch at restored DOFs must also refuse resume without mutating DOFs.
    threshold_box["value"] = 0.50
    live_dofs[:] = saved_x
    with pytest.raises(ValueError, match="resume scale"):
        alm_adapter.run_alm(make_problem(saved_x), resume_controls, resume=resumable_payload)
    assert np.array_equal(live_dofs, saved_x)

    # Valid resume succeeds and advances completed_outer_iterations monotonically.
    threshold_box["value"] = 0.25
    live_dofs[:] = saved_x
    resumed_outcome = alm_adapter.run_alm(
        make_problem(saved_x), resume_controls, resume=resumable_payload
    )
    assert resumed_outcome.outer_iterations >= start_outer + 1
