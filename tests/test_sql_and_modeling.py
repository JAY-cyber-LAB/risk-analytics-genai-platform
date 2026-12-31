"""Unit and integration tests for SQL feature warehouse, WOE scorecard, OOT split, and PSI."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from risklab.config import load_config
from risklab.data_gen import generate_credit_tables
from risklab.modeling import compute_ks, compute_psi, run_oot_risk_modeling
from risklab.sql_features import build_sql_feature_mart

ROOT = Path(__file__).resolve().parents[1]


def test_compute_psi_detects_shift() -> None:
    rng = np.random.default_rng(1)
    base = rng.normal(0.0, 1.0, size=5000)
    same = rng.normal(0.0, 1.0, size=5000)
    shifted = rng.normal(0.8, 1.1, size=5000)
    assert compute_psi(base, same) < 0.03
    assert compute_psi(base, shifted) > 0.25


def test_compute_ks_perfect_vs_random() -> None:
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    perfect = np.array([0.05, 0.1, 0.15, 0.2, 0.8, 0.85, 0.9, 0.95])
    assert abs(compute_ks(y, perfect) - 1.0) < 1e-9


def test_sql_feature_mart_and_oot_modeling_end_to_end(tmp_path: Path) -> None:
    cfg = load_config(ROOT / "configs" / "pipeline.yaml")
    cfg["data_generation"]["n_applicants"] = 3000
    apps_df, beh_df = generate_credit_tables(cfg, output_root=tmp_path / "data")
    ads_df, dq = build_sql_feature_mart(apps_df, beh_df, sql_dir=ROOT / "sql")

    assert dq["passed"] is True
    assert dq["rows_ads_features"] == 3000
    assert {"avg_util_6m", "util_trend_3m_vs_prev3m", "dpd30_count_6m", "cohort_dti_pct_rank"}.issubset(ads_df.columns)

    out = run_oot_risk_modeling(ads_df, cfg, results_root=tmp_path / "res")
    s = out["summary"]
    assert s["woe_scorecard_oot"]["roc_auc"] > 0.72
    assert s["calibrated_gbdt_oot"]["roc_auc"] > 0.72
    assert s["oot_overall_score_psi"] > 0.0
    assert len(s["sample_adverse_action"]["top_reason_codes"]) == 3
