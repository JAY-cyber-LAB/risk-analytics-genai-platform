"""Synthetic retail-credit origination & 6-month behavioral panel generator.

Generates realistic imbalanced credit portfolios across 18 monthly cohorts with
macroeconomic drift in out-of-time (OOT) cohorts to rigorously test PSI/CSI
monitoring, SQL rolling behavioral features, and CUPED A/B experimentation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -25.0, 25.0)))


def generate_credit_tables(cfg: dict[str, Any], output_root: str | Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate relational `ods_applications` and `ods_monthly_behavior` tables."""
    seed = int(cfg.get("seed", 42))
    rng = np.random.default_rng(seed)
    dg = cfg["data_generation"]

    n_app = int(dg["n_applicants"])
    n_months = int(dg["n_months"])
    oot_start = int(dg["oot_start_month"])
    drift = float(dg["oot_macro_drift_strength"])

    applicant_ids = np.arange(1, n_app + 1, dtype=np.int64)
    cohort_month = rng.integers(1, n_months + 1, size=n_app)
    is_oot = (cohort_month >= oot_start).astype(np.float64)

    # Underlying applicant risk propensity + realistic OOT macroeconomic shift
    latent_stress = rng.normal(0.0, 1.0, size=n_app) + drift * is_oot * (cohort_month - oot_start + 1) / max(1, n_months - oot_start + 1)

    annual_income = np.round(np.exp(rng.normal(10.85, 0.48, size=n_app)), 2)
    loan_amount = np.round(np.clip(annual_income * rng.uniform(0.08, 0.52, size=n_app), 1500.0, 60000.0), 2)
    dti = np.clip(0.24 + 0.11 * latent_stress + rng.normal(0.0, 0.08, size=n_app), 0.02, 0.95)
    util = np.clip(0.38 + 0.18 * latent_stress + rng.normal(0.0, 0.14, size=n_app), 0.01, 1.05)
    hist_months = np.clip(np.round(72.0 - 14.0 * latent_stress + rng.normal(0.0, 28.0, size=n_app)), 6, 300).astype(int)
    num_open_lines = np.clip(rng.poisson(lam=6.5, size=n_app), 1, 25)
    recent_inq = np.clip(rng.poisson(lam=np.exp(-0.2 + 0.45 * np.clip(latent_stress, -1.5, 2.5))), 0, 12)

    # Strictly pre-assignment 90-day behavioral spend (strong covariate for CUPED)
    pre_spend_90d = np.round(
        np.clip(0.18 * annual_income * (0.45 + 0.55 * util) + rng.normal(0.0, 600.0, size=n_app), 200.0, 40000.0),
        2,
    )

    # Generate 6-month pre-origination behavioral history per applicant (vectorized)
    n_hist = 6
    app_rep = np.repeat(applicant_ids, n_hist)
    months_before = np.tile(np.arange(1, n_hist + 1, dtype=np.int32), n_app)  # 1=most recent, 6=oldest
    stress_rep = np.repeat(latent_stress, n_hist)
    util_rep = np.repeat(util, n_hist)
    income_rep = np.repeat(annual_income, n_hist)

    # High-stress applicants show rising utilization toward origination (months_before -> 1)
    trend_slope = np.where(stress_rep > 0.6, 0.045 * (6 - months_before), -0.005 * (6 - months_before))
    monthly_util = np.clip(util_rep + trend_slope + rng.normal(0.0, 0.06, size=len(app_rep)), 0.01, 1.15)
    credit_limit = np.round(np.clip(income_rep * 0.25, 2000.0, 50000.0), 2)
    stmt_balance = np.round(credit_limit * monthly_util, 2)
    pay_ratio = np.clip(0.55 - 0.16 * stress_rep + rng.normal(0.0, 0.15, size=len(app_rep)), 0.05, 1.0)
    pay_amt = np.round(stmt_balance * pay_ratio, 2)

    dpd_prob = _sigmoid(-3.1 + 1.15 * stress_rep + 1.2 * (monthly_util - 0.5))
    has_dpd = rng.random(len(app_rep)) < dpd_prob
    dpd_days = np.where(has_dpd, rng.choice([30, 60, 90], size=len(app_rep), p=[0.65, 0.25, 0.10]), 0)

    behavior_df = pd.DataFrame(
        {
            "applicant_id": app_rep,
            "months_before_app": months_before,
            "credit_limit": credit_limit,
            "statement_balance": stmt_balance,
            "payment_amount": pay_amt,
            "days_past_due": dpd_days.astype(np.int32),
        }
    )

    # Aggregate true behavioral delinquency signal to construct nonlinear default DGP
    dpd30_sum = (dpd_days >= 30).reshape(n_app, n_hist).sum(axis=1)
    util_3m = monthly_util.reshape(n_app, n_hist)[:, :3].mean(axis=1)
    util_prev3m = monthly_util.reshape(n_app, n_hist)[:, 3:].mean(axis=1)
    util_jump = util_3m - util_prev3m

    # True log-odds with nonlinear interaction (so calibrated GBDT gains lift over linear scorecard)
    log_odds = (
        -3.95
        + 2.45 * dti
        + 1.65 * util
        + 0.72 * np.minimum(dpd30_sum, 4)
        + 2.10 * np.maximum(util_jump, 0.0)
        + 0.22 * recent_inq
        - 0.006 * hist_months
        + 1.35 * (loan_amount / np.maximum(annual_income, 1000.0))
        + 1.85 * ((dti > 0.40) & (util > 0.65)).astype(np.float64)
        + 0.28 * is_oot
    )
    default_prob = _sigmoid(log_odds)
    is_default = (rng.random(n_app) < default_prob).astype(np.int32)

    apps_df = pd.DataFrame(
        {
            "applicant_id": applicant_ids,
            "cohort_month": cohort_month.astype(np.int32),
            "annual_income": annual_income,
            "loan_amount": loan_amount,
            "debt_to_income": np.round(dti, 4),
            "credit_utilization": np.round(util, 4),
            "credit_history_months": hist_months,
            "num_open_lines": num_open_lines.astype(np.int32),
            "recent_inquiries_6m": recent_inq.astype(np.int32),
            "pre_experiment_spend_90d": pre_spend_90d,
            "is_default": is_default,
        }
    )

    if output_root is not None:
        out = Path(output_root)
        out.mkdir(parents=True, exist_ok=True)
        apps_df.to_csv(out / "ods_applications.csv", index=False)
        behavior_df.to_csv(out / "ods_monthly_behavior.csv", index=False)

    return apps_df, behavior_df
