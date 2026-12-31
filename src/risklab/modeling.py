"""Out-of-Time credit risk modeling: WOE Scorecard, Calibrated GBDT, PSI/CSI, and Profit Frontier."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve

try:
    from sklearn.frozen import FrozenEstimator
except ImportError:  # pragma: no cover - scikit-learn < 1.6 fallback
    FrozenEstimator = None

FEATURE_COLUMNS = [
    "loan_to_income",
    "debt_to_income",
    "credit_utilization",
    "credit_history_months",
    "num_open_lines",
    "recent_inquiries_6m",
    "avg_util_6m",
    "max_util_6m",
    "util_trend_3m_vs_prev3m",
    "avg_payment_ratio_6m",
    "dpd30_count_6m",
    "max_dpd_6m",
    "peak_rolling_3m_util",
    "dti_vs_cohort_mean",
    "cohort_dti_pct_rank",
]


@dataclass
class WOEBinSpec:
    feature: str
    edges: np.ndarray
    woe_map: np.ndarray
    iv: float


class WOEScorecardTransformer:
    """Quantile Weight-of-Evidence (WOE) encoder fitted strictly on development data."""

    def __init__(self, n_bins: int = 6, eps: float = 0.5):
        self.n_bins = n_bins
        self.eps = eps
        self.specs_: dict[str, WOEBinSpec] = {}

    def fit(self, df: pd.DataFrame, y: np.ndarray, features: list[str]) -> "WOEScorecardTransformer":
        y_arr = np.asarray(y, dtype=np.int32)
        total_bad = float(np.sum(y_arr == 1))
        total_good = float(np.sum(y_arr == 0))

        for feat in features:
            vals = df[feat].to_numpy(dtype=np.float64)
            qs = np.linspace(0.0, 1.0, self.n_bins + 1)
            raw_edges = np.unique(np.quantile(vals, qs))
            if len(raw_edges) < 3:
                edges = np.array([-np.inf, float(np.median(vals)), np.inf], dtype=np.float64)
            else:
                edges = raw_edges.copy()
                edges[0] = -np.inf
                edges[-1] = np.inf

            bin_idx = np.clip(np.digitize(vals, edges[1:-1], right=True), 0, len(edges) - 2)
            n_b = len(edges) - 1
            woe_vals = np.zeros(n_b, dtype=np.float64)
            iv_total = 0.0
            for b in range(n_b):
                m = bin_idx == b
                bad_b = float(np.sum(y_arr[m] == 1)) + self.eps
                good_b = float(np.sum(y_arr[m] == 0)) + self.eps
                dist_bad = bad_b / (total_bad + n_b * self.eps)
                dist_good = good_b / (total_good + n_b * self.eps)
                woe_b = float(np.log(dist_bad / dist_good))
                woe_vals[b] = woe_b
                iv_total += (dist_bad - dist_good) * woe_b

            self.specs_[feat] = WOEBinSpec(feature=feat, edges=edges, woe_map=woe_vals, iv=round(float(iv_total), 5))
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for feat, spec in self.specs_.items():
            vals = df[feat].to_numpy(dtype=np.float64)
            idx = np.clip(np.digitize(vals, spec.edges[1:-1], right=True), 0, len(spec.woe_map) - 1)
            out[feat] = spec.woe_map[idx]
        return pd.DataFrame(out, index=df.index)

    def iv_table(self) -> dict[str, float]:
        return {k: v.iv for k, v in sorted(self.specs_.items(), key=lambda kv: kv[1].iv, reverse=True)}


def compute_ks(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute Kolmogorov-Smirnov (KS) separation statistic."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def compute_psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10, eps: float = 1e-6) -> float:
    """Compute Population Stability Index (PSI) anchored on development quantiles."""
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(expected, qs))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)
    exp_pct = np.clip(exp_counts / max(len(expected), 1), eps, 1.0)
    act_pct = np.clip(act_counts / max(len(actual), 1), eps, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def evaluate_binary_risk_model(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Compute comprehensive imbalanced-portfolio discrimination & calibration metrics."""
    roc = float(roc_auc_score(y_true, y_prob))
    pr = float(average_precision_score(y_true, y_prob))
    ks = compute_ks(y_true, y_prob)
    brier = float(brier_score_loss(y_true, y_prob))
    return {
        "roc_auc": round(roc, 4),
        "gini": round(2.0 * roc - 1.0, 4),
        "pr_auc": round(pr, 4),
        "ks": round(ks, 4),
        "brier_score": round(brier, 5),
        "mean_pred_pd": round(float(np.mean(y_prob)), 4),
        "actual_bad_rate": round(float(np.mean(y_true)), 4),
    }


def compute_profit_frontier(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    loan_amount: np.ndarray,
    margin_rate: float,
    lgd: float,
) -> pd.DataFrame:
    """Evaluate Approval Rate vs. Portfolio Bad Rate & Expected Net Profit across PD cutoffs."""
    rows = []
    for cutoff in np.linspace(0.03, 0.35, 33):
        approved = y_prob <= cutoff
        if int(np.sum(approved)) == 0:
            continue
        app_rate = float(np.mean(approved))
        bad_rate = float(np.mean(y_true[approved]))
        realized_profit = np.where(
            y_true[approved] == 0,
            loan_amount[approved] * margin_rate,
            -loan_amount[approved] * lgd,
        )
        rows.append(
            {
                "pd_cutoff": round(float(cutoff), 4),
                "approval_rate": round(app_rate, 4),
                "approved_bad_rate": round(bad_rate, 4),
                "total_net_profit": round(float(np.sum(realized_profit)), 2),
                "net_profit_per_applicant": round(float(np.sum(realized_profit) / len(y_true)), 2),
            }
        )
    return pd.DataFrame(rows)


def generate_adverse_action_reasons(
    woe_row: pd.Series,
    coef_map: dict[str, float],
    top_n: int = 3,
) -> list[dict[str, Any]]:
    """Compute exact log-odds risk contributions per feature for regulator-auditable denials."""
    contribs = []
    for feat, coef in coef_map.items():
        log_odds_contrib = float(woe_row[feat] * coef)
        contribs.append({"feature": feat, "log_odds_contribution": round(log_odds_contrib, 4)})
    contribs.sort(key=lambda d: d["log_odds_contribution"], reverse=True)
    return contribs[:top_n]


def run_oot_risk_modeling(
    ads_df: pd.DataFrame,
    cfg: dict[str, Any],
    results_root: str | Path | None = None,
) -> dict[str, Any]:
    """Train WOE Scorecard & Calibrated GBDT strictly on development cohorts; validate on OOT."""
    seed = int(cfg.get("seed", 42))
    oot_start = int(cfg["data_generation"]["oot_start_month"])
    mod_cfg = cfg["modeling"]

    dev_df = ads_df[ads_df["cohort_month"] < oot_start].copy()
    oot_df = ads_df[ads_df["cohort_month"] >= oot_start].copy()

    # Split development into train (months 1..10) and calibration/val (months 11..13) temporally
    cal_start = max(2, oot_start - 3)
    tr_df = dev_df[dev_df["cohort_month"] < cal_start].copy()
    cal_df = dev_df[dev_df["cohort_month"] >= cal_start].copy()

    y_tr = tr_df["is_default"].to_numpy(dtype=np.int32)
    y_cal = cal_df["is_default"].to_numpy(dtype=np.int32)
    y_dev = dev_df["is_default"].to_numpy(dtype=np.int32)
    y_oot = oot_df["is_default"].to_numpy(dtype=np.int32)

    # 1. Model A: Statistical WOE Scorecard + L2 Logistic Regression
    woe = WOEScorecardTransformer(n_bins=int(mod_cfg["woe_n_bins"])).fit(dev_df, y_dev, FEATURE_COLUMNS)
    X_dev_woe = woe.transform(dev_df)
    X_oot_woe = woe.transform(oot_df)

    scorecard = LogisticRegression(C=0.5, max_iter=500, random_state=seed)
    scorecard.fit(X_dev_woe, y_dev)
    p_dev_sc = scorecard.predict_proba(X_dev_woe)[:, 1]
    p_oot_sc = scorecard.predict_proba(X_oot_woe)[:, 1]

    coef_map = {feat: float(c) for feat, c in zip(FEATURE_COLUMNS, scorecard.coef_[0])}

    # 2. Model B: Calibrated HistGradientBoostingClassifier (temporal isotonic calibration)
    gbdt_raw = HistGradientBoostingClassifier(
        max_depth=4,
        learning_rate=0.05,
        max_iter=200,
        min_samples_leaf=40,
        l2_regularization=1.0,
        random_state=seed,
    )
    gbdt_raw.fit(tr_df[FEATURE_COLUMNS], y_tr)
    # Calibrate probabilities on temporal hold-out calibration months (no future leakage)
    if FrozenEstimator is not None:
        gbdt_cal = CalibratedClassifierCV(FrozenEstimator(gbdt_raw), method="isotonic")
    else:
        gbdt_cal = CalibratedClassifierCV(gbdt_raw, method="isotonic", cv="prefit")
    gbdt_cal.fit(cal_df[FEATURE_COLUMNS], y_cal)

    p_dev_gbdt = gbdt_cal.predict_proba(dev_df[FEATURE_COLUMNS])[:, 1]
    p_oot_gbdt = gbdt_cal.predict_proba(oot_df[FEATURE_COLUMNS])[:, 1]

    # 3. Monthly OOT PSI & Feature CSI monitoring
    psi_bins = int(mod_cfg["psi_bins"])
    warn_t = float(mod_cfg["psi_warn_threshold"])
    alert_t = float(mod_cfg["psi_alert_threshold"])

    monthly_psi_rows = []
    for month in sorted(ads_df["cohort_month"].unique().tolist()):
        m_df = ads_df[ads_df["cohort_month"] == month]
        p_m = gbdt_cal.predict_proba(m_df[FEATURE_COLUMNS])[:, 1]
        psi_val = compute_psi(p_dev_gbdt, p_m, n_bins=psi_bins)
        status = "RED_ALERT" if psi_val >= alert_t else ("AMBER_WARN" if psi_val >= warn_t else "GREEN_OK")
        monthly_psi_rows.append(
            {
                "cohort_month": int(month),
                "split": "OOT" if month >= oot_start else "DEV",
                "n_applicants": int(len(m_df)),
                "actual_bad_rate": round(float(m_df["is_default"].mean()), 4),
                "score_psi": round(psi_val, 4),
                "psi_status": status,
            }
        )
    monthly_psi_df = pd.DataFrame(monthly_psi_rows)

    oot_overall_psi = compute_psi(p_dev_gbdt, p_oot_gbdt, n_bins=psi_bins)
    feature_csi = {
        feat: round(compute_psi(dev_df[feat].to_numpy(dtype=np.float64), oot_df[feat].to_numpy(dtype=np.float64), n_bins=psi_bins), 4)
        for feat in FEATURE_COLUMNS
    }
    top_drift_features = dict(sorted(feature_csi.items(), key=lambda kv: kv[1], reverse=True)[:5])

    # 4. Profit Frontier on OOT portfolio
    frontier_df = compute_profit_frontier(
        y_true=y_oot,
        y_prob=p_oot_gbdt,
        loan_amount=oot_df["loan_amount"].to_numpy(dtype=np.float64),
        margin_rate=float(mod_cfg["interest_margin_rate"]),
        lgd=float(mod_cfg["loss_given_default"]),
    )
    best_row = frontier_df.loc[frontier_df["total_net_profit"].idxmax()].to_dict()

    # Sample adverse-action explanation for highest-risk OOT applicant
    top_risk_idx = int(np.argmax(p_oot_sc))
    sample_reasons = generate_adverse_action_reasons(X_oot_woe.iloc[top_risk_idx], coef_map, top_n=3)

    summary = {
        "splits": {
            "dev_months": f"1-{oot_start - 1}",
            "oot_months": f"{oot_start}-{int(ads_df['cohort_month'].max())}",
            "n_dev": int(len(dev_df)),
            "n_oot": int(len(oot_df)),
            "dev_bad_rate": round(float(y_dev.mean()), 4),
            "oot_bad_rate": round(float(y_oot.mean()), 4),
        },
        "woe_scorecard_oot": evaluate_binary_risk_model(y_oot, p_oot_sc),
        "calibrated_gbdt_oot": evaluate_binary_risk_model(y_oot, p_oot_gbdt),
        "top_iv_features": dict(list(woe.iv_table().items())[:6]),
        "oot_overall_score_psi": round(oot_overall_psi, 4),
        "top_csi_drift_features": top_drift_features,
        "optimal_oot_cutoff": best_row,
        "sample_adverse_action": {
            "applicant_id": int(oot_df.iloc[top_risk_idx]["applicant_id"]),
            "scorecard_pd": round(float(p_oot_sc[top_risk_idx]), 4),
            "top_reason_codes": sample_reasons,
        },
    }

    if results_root is not None:
        out_dir = Path(results_root) / "02_modeling"
        out_dir.mkdir(parents=True, exist_ok=True)
        monthly_psi_df.to_csv(out_dir / "monthly_psi_monitor.csv", index=False)
        frontier_df.to_csv(out_dir / "oot_profit_frontier.csv", index=False)
        with (out_dir / "risk_modeling_summary.json").open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)

    return {
        "summary": summary,
        "oot_df": oot_df,
        "y_oot": y_oot,
        "p_oot_scorecard": p_oot_sc,
        "p_oot_gbdt": p_oot_gbdt,
        "monthly_psi_df": monthly_psi_df,
        "frontier_df": frontier_df,
    }
