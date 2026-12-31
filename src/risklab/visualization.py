"""Publication-grade visual diagnostics for OOT credit risk, PSI drift, and CUPED A/B tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve


def generate_risk_figures(
    modeling_out: dict[str, Any],
    ab_report: dict[str, Any],
    output_dir: str | Path,
) -> list[str]:
    """Render 3 diagnostic PNG plots summarizing risk discrimination, PSI drift, and CUPED lift."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )

    y_oot = modeling_out["y_oot"]
    p_sc = modeling_out["p_oot_scorecard"]
    p_gbdt = modeling_out["p_oot_gbdt"]
    s_sc = modeling_out["summary"]["woe_scorecard_oot"]
    s_gbdt = modeling_out["summary"]["calibrated_gbdt_oot"]

    # Figure 1: OOT ROC, PR Curve & Calibration Reliability Diagram
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), dpi=150)

    fpr_sc, tpr_sc, _ = roc_curve(y_oot, p_sc)
    fpr_gb, tpr_gb, _ = roc_curve(y_oot, p_gbdt)
    axes[0].plot(fpr_gb, tpr_gb, lw=2.0, color="#1f77b4", label=f"Calibrated GBDT (AUC={s_gbdt['roc_auc']:.3f}, KS={s_gbdt['ks']:.3f})")
    axes[0].plot(fpr_sc, tpr_sc, lw=1.8, color="#ff7f0e", ls="--", label=f"WOE Scorecard (AUC={s_sc['roc_auc']:.3f}, KS={s_sc['ks']:.3f})")
    axes[0].plot([0, 1], [0, 1], color="gray", ls=":", lw=1.0)
    axes[0].set_title("Out-of-Time ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")

    prec_gb, rec_gb, _ = precision_recall_curve(y_oot, p_gbdt)
    prec_sc, rec_sc, _ = precision_recall_curve(y_oot, p_sc)
    axes[1].plot(rec_gb, prec_gb, lw=2.0, color="#1f77b4", label=f"Calibrated GBDT (PR-AUC={s_gbdt['pr_auc']:.3f})")
    axes[1].plot(rec_sc, prec_sc, lw=1.8, color="#ff7f0e", ls="--", label=f"WOE Scorecard (PR-AUC={s_sc['pr_auc']:.3f})")
    axes[1].axhline(float(np.mean(y_oot)), color="gray", ls=":", lw=1.0, label=f"Baseline Bad Rate ({np.mean(y_oot):.2%})")
    axes[1].set_title("Imbalanced Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")

    prob_true_gb, prob_pred_gb = calibration_curve(y_oot, p_gbdt, n_bins=8, strategy="quantile")
    prob_true_sc, prob_pred_sc = calibration_curve(y_oot, p_sc, n_bins=8, strategy="quantile")
    axes[2].plot(prob_pred_gb, prob_true_gb, "o-", lw=2.0, color="#1f77b4", label=f"Calibrated GBDT (Brier={s_gbdt['brier_score']:.4f})")
    axes[2].plot(prob_pred_sc, prob_true_sc, "s--", lw=1.8, color="#ff7f0e", label=f"WOE Scorecard (Brier={s_sc['brier_score']:.4f})")
    lim = max(float(np.max(prob_pred_gb)), float(np.max(prob_true_gb)), 0.30) * 1.08
    axes[2].plot([0, lim], [0, lim], color="gray", ls=":", lw=1.0, label="Perfect Calibration")
    axes[2].set_title("OOT Probability Calibration")
    axes[2].set_xlabel("Mean Predicted PD")
    axes[2].set_ylabel("Observed Default Rate")
    axes[2].legend(frameon=False, fontsize=8, loc="upper left")

    fig.suptitle("Out-of-Time Credit Risk Model Evaluation: WOE Scorecard vs. Calibrated GBDT", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    f1 = out / "oot_roc_pr_calibration.png"
    fig.savefig(f1)
    plt.close(fig)
    saved.append(str(f1))

    # Figure 2: Monthly PSI Drift Monitor & Profit Cutoff Frontier
    psi_df = modeling_out["monthly_psi_df"]
    fr_df = modeling_out["frontier_df"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=150)

    colors = ["#1f77b4" if s == "DEV" else "#d62728" for s in psi_df["split"]]
    ax1.bar(psi_df["cohort_month"], psi_df["score_psi"], color=colors, alpha=0.85)
    ax1.axhline(0.10, color="#ff7f0e", ls="--", lw=1.4, label="Amber Warn (PSI = 0.10)")
    ax1.axhline(0.25, color="#d62728", ls="--", lw=1.4, label="Red Alert (PSI = 0.25)")
    ax1.set_ylim(0.0, 0.31)
    ax1.set_title("Monthly Score PSI Drift Monitor (DEV vs. OOT)")
    ax1.set_xlabel("Origination Cohort Month")
    ax1.set_ylabel("Population Stability Index (PSI)")
    ax1.legend(frameon=False, fontsize=8, loc="upper left")

    ax2_twin = ax2.twinx()
    ax2_twin.spines["top"].set_visible(False)
    l1 = ax2.plot(fr_df["approval_rate"] * 100, fr_df["net_profit_per_applicant"], lw=2.2, color="#2ca02c", label="Net Profit / Applicant")
    l2 = ax2_twin.plot(fr_df["approval_rate"] * 100, fr_df["approved_bad_rate"] * 100, lw=2.0, color="#d62728", ls="--", label="Approved Bad Rate (%)")
    ax2.set_title("OOT Risk-Return Cutoff Frontier")
    ax2.set_xlabel("Approval Rate (%)")
    ax2.set_ylabel("Expected Net Profit per Applicant", color="#2ca02c")
    ax2_twin.set_ylabel("Approved Portfolio Bad Rate (%)", color="#d62728")
    lines = l1 + l2
    ax2.legend(lines, [ln.get_label() for ln in lines], frameon=False, fontsize=8, loc="upper left")

    fig.tight_layout()
    f2 = out / "psi_drift_and_profit_frontier.png"
    fig.savefig(f2)
    plt.close(fig)
    saved.append(str(f2))

    # Figure 3: Policy A/B Test Raw vs CUPED Confidence Interval Comparison
    raw = ab_report["primary_kpi_net_profit_raw"]
    cup = ab_report["primary_kpi_net_profit_cuped"]
    vred = ab_report["cuped_stats"]["variance_reduction_pct"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=150)
    methods = ["Raw Welch t-test", f"CUPED Adjusted\n(-{vred:.1f}% Var)"]
    lifts = [raw["lift"], cup["lift"]]
    errs = [raw["lift"] - raw["ci_low"], cup["lift"] - cup["ci_low"]]
    y_pos = np.arange(len(methods))

    ax1.errorbar(lifts, y_pos, xerr=errs, fmt="o", color="#1f77b4", ecolor="#1f77b4", elinewidth=2.4, capsize=6, markersize=8)
    ax1.axvline(0.0, color="#d62728", ls="--", lw=1.2, label="Null Effect (0)")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(methods)
    ax1.set_ylim(-0.55, 1.55)
    ax1.set_xlabel("Net Profit Lift per Applicant (95% CI)")
    ax1.set_title("CUPED Precision Gain on Primary KPI")
    ax1.legend(frameon=False, fontsize=8, loc="upper right")

    n_raw = ab_report["cuped_stats"]["required_n_per_arm_mde120_raw"]
    n_cup = ab_report["cuped_stats"]["required_n_per_arm_mde120_cuped"]
    bars = ax2.bar(["Standard A/B", "CUPED A/B"], [n_raw, n_cup], color=["#7f7f7f", "#2ca02c"], width=0.5)
    for b in bars:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h * 1.02, f"{int(h):,}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_ylabel("Required Sample Size per Arm (MDE = 120)")
    ax2.set_title("Sample Efficiency (80% Power, alpha = 0.05)")
    ax2.set_ylim(0, max(n_raw, n_cup) * 1.18)

    fig.suptitle("Credit Policy A/B Experiment: SRM Integrity & CUPED Variance Reduction", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    f3 = out / "ab_cuped_variance_reduction.png"
    fig.savefig(f3)
    plt.close(fig)
    saved.append(str(f3))

    return saved
