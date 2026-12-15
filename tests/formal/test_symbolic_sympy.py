"""Exact symbolic (SymPy) verification of ALM PHR algebra and smooth signed constraints.

Cross-checks symbolic C0/C1 continuity, KKT scale invariance, effective
per-row penalty scaling, and conservative smooth-max / softmin envelopes
against live ``alm_adapter`` and ``simsopt.geo.signed_constraints`` code.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

try:
    import sympy as sp
except ImportError:  # pragma: no cover - optional FV overlay
    sp = None

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "coil_clearance"))

import alm_adapter  # noqa: E402
from simsopt.geo.curvexyzfourier import CurveXYZFourier  # noqa: E402
from simsopt.geo.signed_constraints import (  # noqa: E402
    smooth_max_curvature_signed_constraint,
    smooth_min_curve_curve_signed_constraint,
)

pytestmark = pytest.mark.skipif(sp is None, reason="sympy not installed")


def _circle(radius: float, z_shift: float = 0.0, n_quad: int = 32) -> CurveXYZFourier:
    curve = CurveXYZFourier(n_quad, 1)
    curve.set("xc(1)", radius)
    curve.set("ys(1)", radius)
    curve.set("zc(0)", z_shift)
    return curve


def test_phr_augmented_term_c0_c1_continuity_and_live_adapter_parity():
    """PHR term phi(g) = (max(0, lam + mu*g)^2 - lam^2) / (2*mu) is C0 and C1 at g = -lam/mu."""
    g, lam, mu = sp.symbols("g lam mu", real=True)
    mu_pos = sp.symbols("mu_pos", positive=True)
    lam_nn = sp.symbols("lam_nn", nonnegative=True)

    active = ((lam_nn + mu_pos * g) ** 2 - lam_nn**2) / (2 * mu_pos)
    inactive = -(lam_nn**2) / (2 * mu_pos)
    knot = -lam_nn / mu_pos

    # C0 continuity at knot
    assert sp.simplify(active.subs(g, knot) - inactive.subs(g, knot)) == 0
    # C1 continuity at knot
    d_active = sp.diff(active, g)
    d_inactive = sp.diff(inactive, g)
    assert sp.simplify(d_active.subs(g, knot) - d_inactive.subs(g, knot)) == 0
    # Second derivative jump is exactly mu_pos on active side and 0 on inactive side
    assert sp.simplify(sp.diff(d_active, g) - mu_pos) == 0
    assert sp.simplify(sp.diff(d_inactive, g)) == 0

    # Cross-check exact symbolic formula against live alm_adapter.augmented_terms
    # on active, inactive, and exact-knot points when optional simsopt-alm is installed.
    if not alm_adapter.alm_core_available():
        del lam, mu
        return
    row = "coil_coil_spacing"
    threshold = 0.05
    scale = threshold  # threshold-scaled row
    f_val = 2.5
    f_grad = np.array([1.2, -0.7])
    g_grad = np.array([-0.4, 0.9])
    for lam_v, mu_v, g_norm in (
        (0.6, 4.0, 0.25),      # strictly active
        (0.6, 4.0, -0.15),     # exact knot (-0.6/4.0)
        (0.6, 4.0, -0.50),     # strictly inactive
        (0.0, 3.0, 0.10),      # zero multiplier active
        (0.0, 3.0, -0.10),     # zero multiplier inactive
    ):
        g_raw = g_norm * scale
        raw = alm_adapter.RawEvaluation(
            base_value=f_val,
            base_grad=f_grad,
            row_names=(row,),
            values=np.array([g_raw]),
            grads=g_grad.reshape(1, 2) * scale,
            hard_values=np.array([g_raw]),
            dual_update_values=np.array([g_raw]),
            thresholds={row: threshold},
            rejected=False,
            diagnostics={},
        )
        terms = alm_adapter.augmented_terms(raw, "single_stage", np.array([lam_v]), mu_v)
        expr = active if (lam_v + mu_v * g_norm) > 0.0 else inactive
        d_expr = d_active if (lam_v + mu_v * g_norm) > 0.0 else d_inactive
        expected_phi = float(expr.subs({g: g_norm, lam_nn: lam_v, mu_pos: mu_v}))
        expected_dphi = float(d_expr.subs({g: g_norm, lam_nn: lam_v, mu_pos: mu_v}))
        assert math.isclose(terms.total, f_val + expected_phi, rel_tol=1e-13, abs_tol=1e-13)
        np.testing.assert_allclose(terms.grad, f_grad + expected_dphi * g_grad, rtol=1e-13, atol=1e-13)
        assert math.isclose(float(terms.term_by_row[0]), expected_phi, rel_tol=1e-13, abs_tol=1e-13)
    del lam, mu


def test_kkt_scale_invariance_and_effective_penalty_symbolic_proof():
    """Scaling row g by s > 0 preserves KKT stationarity under lam_raw = lam_norm / s and yields mu_eff = mu / s^2."""
    g_raw, s, lam_norm, mu = sp.symbols("g_raw s lam_norm mu", real=True)
    s_pos, mu_pos = sp.symbols("s_pos mu_pos", positive=True)
    lam_nn = sp.symbols("lam_nn", nonnegative=True)

    g_norm = g_raw / s_pos
    phi_norm = ((lam_nn + mu_pos * g_norm) ** 2 - lam_nn**2) / (2 * mu_pos)

    lam_raw = lam_nn / s_pos
    mu_eff = mu_pos / (s_pos**2)
    phi_raw_equiv = ((lam_raw + mu_eff * g_raw) ** 2 - lam_raw**2) / (2 * mu_eff)

    # Exact algebraic identity between normalized PHR and raw PHR with (lam_raw, mu_eff)
    assert sp.simplify(phi_norm - phi_raw_equiv) == 0
    assert sp.simplify(sp.diff(phi_norm, g_raw) - sp.diff(phi_raw_equiv, g_raw)) == 0
    # Dual update invariance: max(0, lam_norm + mu * (g_raw/s)) / s == max(0, lam_raw + mu_eff * g_raw)
    assert sp.simplify((lam_nn + mu_pos * g_norm) / s_pos - (lam_raw + mu_eff * g_raw)) == 0
    del s, lam_norm, mu

    # Live cross-check against alm_adapter.augmented_terms at two distinct threshold scales
    # when optional simsopt-alm is installed.
    if not alm_adapter.alm_core_available():
        return
    row = "coil_coil_spacing"
    s1, s2 = 0.05, 0.50
    ratio = s2 / s1
    f_val = 1.75
    f_grad = np.array([0.8, -0.3])
    g_raw_val = 0.03
    g_raw_grad = np.array([-0.5, 1.1])
    lam_1 = 0.4
    mu_1 = 2.5
    lam_2 = lam_1 * ratio
    mu_2 = mu_1 * (ratio**2)
    raw_1 = alm_adapter.RawEvaluation(
        base_value=f_val,
        base_grad=f_grad,
        row_names=(row,),
        values=np.array([g_raw_val]),
        grads=g_raw_grad.reshape(1, 2),
        hard_values=np.array([g_raw_val]),
        dual_update_values=np.array([g_raw_val]),
        thresholds={row: s1},
        rejected=False,
        diagnostics={},
    )
    raw_2 = alm_adapter.RawEvaluation(
        base_value=f_val,
        base_grad=f_grad,
        row_names=(row,),
        values=np.array([g_raw_val]),
        grads=g_raw_grad.reshape(1, 2),
        hard_values=np.array([g_raw_val]),
        dual_update_values=np.array([g_raw_val]),
        thresholds={row: s2},
        rejected=False,
        diagnostics={},
    )
    terms_1 = alm_adapter.augmented_terms(raw_1, "single_stage", np.array([lam_1]), mu_1)
    terms_2 = alm_adapter.augmented_terms(raw_2, "single_stage", np.array([lam_2]), mu_2)
    assert math.isclose(terms_1.total, terms_2.total, rel_tol=1e-13, abs_tol=1e-13)
    np.testing.assert_allclose(terms_1.grad, terms_2.grad, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(terms_1.term_by_row, terms_2.term_by_row, rtol=1e-13, atol=1e-13)
    assert math.isclose(
        float(terms_1.dual_update[0]) / s1,
        float(terms_2.dual_update[0]) / s2,
        rel_tol=1e-13,
        abs_tol=1e-13,
    )


def test_smooth_distance_kernel_and_lse_conservative_envelope_symbolic_and_live():
    """Verify s(d) = sqrt(d^2 + T^2) - T is smooth at d=0, satisfies d - T <= s(d) <= d, and live signed constraints stay conservative."""
    d, T = sp.symbols("d T", positive=True)
    d_any = sp.symbols("d_any", real=True)
    s_kernel = sp.sqrt(d_any**2 + T**2) - T

    # Smooth at d = 0: s(0) = 0, s'(0) = 0, s''(0) = 1/T
    assert sp.simplify(s_kernel.subs(d_any, 0)) == 0
    assert sp.simplify(sp.diff(s_kernel, d_any).subs(d_any, 0)) == 0
    assert sp.simplify(sp.diff(s_kernel, d_any, 2).subs(d_any, 0) - 1 / T) == 0

    # For d > 0, T > 0:
    # (1) s(d) < d  <=>  sqrt(d^2 + T^2) < d + T  <=>  (d + T)^2 - (d^2 + T^2) = 2*d*T > 0
    # (2) d - T < s(d)  <=>  d < sqrt(d^2 + T^2)  <=>  (d^2 + T^2) - d^2 = T^2 > 0
    diff_upper = sp.expand((d + T) ** 2 - (d**2 + T**2))
    diff_lower = sp.expand((d**2 + T**2) - d**2)
    assert diff_upper == 2 * d * T and sp.ask(sp.Q.positive(diff_upper))
    assert diff_lower == T**2 and sp.ask(sp.Q.positive(diff_lower))

    # Symbolic LSE upper bound on curvature: T*log(exp(a/T) + exp(b/T)) >= max(a, b)
    a, b = sp.symbols("a b", real=True)
    lse_2 = T * sp.log(sp.exp(a / T) + sp.exp(b / T))
    for av, bv, tv in ((2.0, 5.0, 0.2), (10.0, 10.0, 0.5), (-1.0, 0.3, 0.05)):
        val = float(lse_2.subs({a: av, b: bv, T: tv}))
        hard = max(av, bv)
        assert hard <= val <= hard + tv * math.log(2.0) + 1e-13

    # Live cross-check against simsopt.geo.signed_constraints
    c1 = _circle(1.0, z_shift=0.0, n_quad=32)
    c2 = _circle(1.0, z_shift=0.25, n_quad=32)
    smooth_k, grad_k, hard_k = smooth_max_curvature_signed_constraint(
        c1, threshold=1.2, temperature=0.05, objective_optimizable=c1
    )
    assert smooth_k >= hard_k - 1e-14
    assert smooth_k <= hard_k + 0.05 * math.log(32) + 1e-12
    assert np.all(np.isfinite(grad_k))

    smooth_d, grad_d, hard_d = smooth_min_curve_curve_signed_constraint(
        [c1, c2], minimum_distance=0.20, temperature=0.01, objective_optimizable=c1
    )
    # Conservative: smooth_signed >= hard_signed (never looser than hard)
    assert smooth_d >= hard_d - 1e-14
    assert np.all(np.isfinite(grad_d))
