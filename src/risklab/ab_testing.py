"""Statistical A/B testing engine: Power, SRM gate, CUPED variance reduction, and Holm-Bonferroni."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def required_sample_size_per_arm(
    baseline_std: float,
    mde: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Two-sided normal approximation for minimum sample size per experiment arm."""
    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_beta = float(stats.norm.ppf(power))
    n = 2.0 * ((z_alpha + z_beta) * baseline_std / max(abs(mde), 1e-9)) ** 2
    return int(np.ceil(n))


def check_srm(n_control: int, n_treatment: int, expected_ratio: float = 0.50, alpha: float = 0.01) -> dict[str, Any]:
    """Chi-square goodness-of-fit test detecting Sample Ratio Mismatch (SRM)."""
    total = n_control + n_treatment
    exp_t = total * expected_ratio
    exp_c = total * (1.0 - expected_ratio)
    chi2, p_val = stats.chisquare(f_obs=[n_control, n_treatment], f_exp=[exp_c, exp_t])
    return {
        "n_control": int(n_control),
        "n_treatment": int(n_treatment),
        "observed_treatment_ratio": round(n_treatment / max(total, 1), 5),
        "expected_treatment_ratio": expected_ratio,
        "chi2_stat": round(float(chi2), 4),
        "p_value": round(float(p_val), 6),
        "passed": bool(p_val >= alpha),
    }


def cuped_adjust(y: np.ndarray, x_pre: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Apply CUPED variance reduction using strictly pre-assignment covariate X.

    Y_cuped = Y - theta * (X - E[X]), where theta = Cov(Y, X) / Var(X).
    """
    y_arr = np.asarray(y, dtype=np.float64)
    x_arr = np.asarray(x_pre, dtype=np.float64)
    var_x = float(np.var(x_arr, ddof=1))
    if var_x <= 1e-12:
        return y_arr.copy(), 0.0, 0.0
    cov_yx = float(np.cov(y_arr, x_arr, ddof=1)[0, 1])
    theta = cov_yx / var_x
    y_adj = y_arr - theta * (x_arr - float(np.mean(x_arr)))
    var_raw = float(np.var(y_arr, ddof=1))
    var_adj = float(np.var(y_adj, ddof=1))
    var_red = max(0.0, 1.0 - var_adj / max(var_raw, 1e-12))
    return y_adj, float(theta), float(var_red)


def welch_diff_ci(y_ctrl: np.ndarray, y_trt: np.ndarray, alpha: float = 0.05) -> dict[str, float]:
    """Two-sample Welch t-test and confidence interval for mean difference (treatment - control)."""
    m_c, m_t = float(np.mean(y_ctrl)), float(np.mean(y_trt))
    v_c, v_t = float(np.var(y_ctrl, ddof=1)), float(np.var(y_trt, ddof=1))
    n_c, n_t = len(y_ctrl), len(y_trt)
    diff = m_t - m_c
    se = float(np.sqrt(v_c / n_c + v_t / n_t))
    t_stat, p_val = stats.ttest_ind(y_trt, y_ctrl, equal_var=False)
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    return {
        "control_mean": round(m_c, 4),
        "treatment_mean": round(m_t, 4),
        "lift": round(diff, 4),
        "se": round(se, 4),
        "ci_low": round(diff - z * se, 4),
        "ci_high": round(diff + z * se, 4),
        "t_stat": round(float(t_stat), 4),
        "p_value": round(float(p_val), 6),
    }


def holm_bonferroni(p_values: dict[str, float], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    """Apply Holm-Bonferroni step-down family-wise error correction."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    results: dict[str, dict[str, Any]] = {}
    running_max_p = 0.0
    still_rejected = True
    for rank, (name, p_raw) in enumerate(items):
        adj_p = min(1.0, p_raw * (m - rank))
        running_max_p = max(running_max_p, adj_p)
        reject = still_rejected and (running_max_p < alpha)
        if not reject:
            still_rejected = False
        results[name] = {
            "raw_p": round(float(p_raw), 6),
            "holm_adjusted_p": round(float(running_max_p), 6),
            "significant_at_alpha": bool(reject),
        }
    return results


def run_policy_ab_experiment(
    oot_df: pd.DataFrame,
    p_oot_gbdt: np.ndarray,
    cfg: dict[str, Any],
    results_root: str | Path | None = None,
) -> dict[str, Any]:
    """Simulate a randomized credit-policy A/B test on OOT applicants with CUPED & Holm-Bonferroni.

    - Control arm: Legacy DTI/DPD heuristic underwriting cutoff.
    - Treatment arm: Calibrated GBDT risk cutoff + pre-experiment spend correlated revenue uplift.
    """
    seed = int(cfg.get("seed", 42))
    rng = np.random.default_rng(seed + 77)
    ab_cfg = cfg["ab_testing"]
    mod_cfg = cfg["modeling"]

    n = len(oot_df)
    assign_trt = rng.random(n) < float(ab_cfg["expected_treatment_ratio"])
    n_trt = int(np.sum(assign_trt))
    n_ctrl = n - n_trt

    srm = check_srm(
        n_control=n_ctrl,
        n_treatment=n_trt,
        expected_ratio=float(ab_cfg["expected_treatment_ratio"]),
        alpha=float(ab_cfg["srm_alpha"]),
    )

    y_def = oot_df["is_default"].to_numpy(dtype=np.int32)
    loan = oot_df["loan_amount"].to_numpy(dtype=np.float64)
    pre_spend = oot_df["pre_experiment_spend_90d"].to_numpy(dtype=np.float64)
    dti = oot_df["debt_to_income"].to_numpy(dtype=np.float64)
    dpd = oot_df["dpd30_count_6m"].to_numpy(dtype=np.int32)

    margin = float(mod_cfg["interest_margin_rate"])
    lgd = float(mod_cfg["loss_given_default"])

    # Control policy: simple legacy rules; Treatment policy: calibrated PD cutoff
    ctrl_approved = (dti <= 0.42) & (dpd == 0)
    trt_approved = p_oot_gbdt <= 0.14
    approved = np.where(assign_trt, trt_approved, ctrl_approved).astype(np.float64)

    # Realized 12-month customer relationship net profit:
    # combines ongoing relationship revenue (strongly correlated with pre-experiment 90d spend)
    # plus incremental credit-origination profit/loss under the assigned underwriting policy.
    relationship_rev = 0.42 * pre_spend + rng.normal(0.0, 450.0, size=n)
    loan_pnl = np.where(
        approved == 1.0,
        np.where(y_def == 0, loan * margin, -loan * lgd),
        0.0,
    )
    base_profit = relationship_rev + loan_pnl
    # Guardrail bad-rate indicator among all applicants (approved defaults)
    approved_default = (approved * y_def).astype(np.float64)

    # Raw & CUPED-adjusted primary KPI (Net Profit per Applicant)
    profit_raw = welch_diff_ci(base_profit[~assign_trt], base_profit[assign_trt], alpha=float(ab_cfg["alpha"]))
    profit_adj_vec, theta, var_red = cuped_adjust(base_profit, pre_spend)
    profit_cuped = welch_diff_ci(profit_adj_vec[~assign_trt], profit_adj_vec[assign_trt], alpha=float(ab_cfg["alpha"]))

    approval_res = welch_diff_ci(approved[~assign_trt], approved[assign_trt], alpha=float(ab_cfg["alpha"]))
    bad_rate_res = welch_diff_ci(approved_default[~assign_trt], approved_default[assign_trt], alpha=float(ab_cfg["alpha"]))

    holm = holm_bonferroni(
        {
            "net_profit_cuped": profit_cuped["p_value"],
            "approval_rate": approval_res["p_value"],
            "approved_default_rate": bad_rate_res["p_value"],
        },
        alpha=float(ab_cfg["alpha"]),
    )

    mde_sample_raw = required_sample_size_per_arm(
        baseline_std=float(np.std(base_profit[~assign_trt], ddof=1)),
        mde=120.0,
        alpha=float(ab_cfg["alpha"]),
        power=float(ab_cfg["power"]),
    )
    mde_sample_cuped = required_sample_size_per_arm(
        baseline_std=float(np.std(profit_adj_vec[~assign_trt], ddof=1)),
        mde=120.0,
        alpha=float(ab_cfg["alpha"]),
        power=float(ab_cfg["power"]),
    )

    report = {
        "srm_check": srm,
        "primary_kpi_net_profit_raw": profit_raw,
        "primary_kpi_net_profit_cuped": profit_cuped,
        "cuped_stats": {
            "theta": round(theta, 5),
            "variance_reduction_pct": round(var_red * 100.0, 2),
            "required_n_per_arm_mde120_raw": mde_sample_raw,
            "required_n_per_arm_mde120_cuped": mde_sample_cuped,
        },
        "guardrail_approval_rate": approval_res,
        "guardrail_approved_default_rate": bad_rate_res,
        "holm_bonferroni": holm,
    }

    if results_root is not None:
        out_dir = Path(results_root) / "03_ab_testing"
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "ab_experiment_report.json").open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)

    return report
