# Risk Analytics, CUPED A/B Testing & Auditable GenAI Copilot (`risklab`)

[English](./README.md) | [中文说明](./README_zh.md)

[![CI](https://github.com/JAY-cyber-LAB/risk-analytics-genai-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/JAY-cyber-LAB/risk-analytics-genai-platform/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20|%203.11%20|%203.12-blue)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

A **statistics-first retail credit risk & experimentation platform** uniting:
1. **Layered SQL Feature Engineering (`ODS → DWD → ADS`)** with analytical window functions and automated data-quality gates;
2. **Strict Out-of-Time (OOT) Credit Risk Modeling** benchmarking an interpretable **WOE Scorecard (IV + L2 Logistic Regression)** against a **Temporally Calibrated GBDT**, complete with **PSI/CSI drift monitoring**, **risk-return cutoff frontier**, and deterministic **adverse-action reason codes**;
3. **Statistical Policy A/B Experimentation** featuring **Sample Ratio Mismatch (SRM)** checks, **CUPED variance reduction**, sample-size power analysis, and **Holm-Bonferroni** multiple-testing correction;
4. **Auditable Citation-Backed GenAI Risk Copilot + Quantitative Eval Harness + Quarterly Tech Radar** — reproducible offline with zero mandatory paid API keys.

---

## System Architecture

```mermaid
flowchart LR
    A["Synthetic Credit Origination<br/>& 6M Behavioral Panel (15k Apps / 90k Tx)"] --> B["SQL Feature Mart (ODS → DWD → ADS)<br/>Window Functions + Cohort Ranks + DQ Gates"]
    B --> C["Strict Out-of-Time Split<br/>(Months 1–13 Dev vs. Months 14–18 OOT)"]
    C --> D["WOE/IV Scorecard<br/>& Calibrated GBDT"]
    D --> E["Monthly PSI/CSI Drift Monitor<br/>& Profit Cutoff Frontier"]
    D --> F["Policy A/B Test Engine<br/>(SRM + CUPED + Holm-Bonferroni)"]
    E --> G["Auditable Risk Copilot (Hybrid BM25+TF-IDF RAG)<br/>Executive Memo + Mandatory Policy Citations"]
    F --> G
    G --> H["15-Query RAG Eval Harness<br/>(Recall@K, MRR, Citation & Schema Checks)"]
```

---

## Verified Benchmark Results (15,000 Applicants / 90,000 Behavioral Records)

### 1. Out-of-Time Credit Risk Modeling (Months 14–18, $N_{\text{OOT}} = 4{,}111$)

| Model | OOT ROC-AUC (↑) | Gini (↑) | OOT PR-AUC (↑) | OOT KS (↑) | Brier Score (↓) | Explainability |
|---|---:|---:|---:|---:|---:|---|
| **WOE Scorecard (L2 Logistic)** | 0.8497 | 0.6994 | **0.7340** | **0.5637** | 0.12136 | Exact log-odds reason codes per feature |
| **Calibrated GBDT (Isotonic)** | **0.8531** | **0.7062** | 0.7333 | 0.5621 | **0.11878** | Temporal calibration + Profit Cutoff Frontier |

- **SQL Data Quality Gate**: `15,000` unique applicants, `90,000` monthly behavioral rows, `0` nulls, `0` invalid labels (`PASS`).
- **Top Information Value (IV) SQL Features**: `max_util_6m` (`1.422`), `peak_rolling_3m_util` (`1.406`), `avg_util_6m` (`1.403`), `avg_payment_ratio_6m` (`1.258`).
- **OOT Optimal Risk-Return Cutoff**: `PD <= 0.09` → Approval Rate **`56.94%`**, Approved Bad Rate **`7.95%`** (vs. `25.52%` portfolio OOT base rate), Net Profit **`675.93 / applicant`**.
- **Monthly OOT Drift Monitoring**: Overall OOT Score PSI = **`0.0307`** (rising cleanly toward `0.073` in Month 18 as macro stress builds — tracked automatically alongside top CSI features).

### 2. Credit Policy A/B Experimentation (SRM + CUPED + Holm-Bonferroni)

| Metric / Check | Observed Value | Statistical Interpretation |
|---|---|---|
| **SRM Chi-Square Gate** | `2,059` Ctrl vs. `2,052` Trt (`p = 0.9131`) | **PASS** — randomization integrity confirmed |
| **CUPED Variance Reduction** | **`16.12%` variance reduction** ($\hat{\theta} = 0.4261$) | Cuts required sample size per arm (MDE=120, 80% power) from **`22,124` → `18,955`** |
| **Guardrail: Approval Rate** | `-4.32 pp` (Holm-adjusted `p = 0.0143`) | Statistically significant tightening under calibrated cutoff |
| **Primary KPI: Net Profit (CUPED)** | `+104.75 / applicant` (95% CI `[-133.17, +342.67]`, `p = 0.388`) | Honest under-powered finding — demonstrates why power analysis & CUPED matter before launch |

### 3. Auditable Risk Copilot & Eval Harness (15 Governance Queries)

| Eval Metric | Score |
|---|---:|
| **Retrieval `Recall@1` / `Recall@3`** | **1.0000 / 1.0000** |
| **Mean Reciprocal Rank (`MRR`)** | **1.0000** |
| **Mandatory Citation Rate** | **1.0000** |
| **Structured Schema Validity** | **1.0000** |
| **Policy Keyword Coverage** | **1.0000** |

---

## Visual Diagnostics

![Out-of-Time ROC, PR & Calibration](docs/figures/oot_roc_pr_calibration.png)
![Monthly PSI Drift & Profit Frontier](docs/figures/psi_drift_and_profit_frontier.png)
![CUPED Variance Reduction & Sample Efficiency](docs/figures/ab_cuped_variance_reduction.png)

---

## Quick Start

```bash
git clone https://github.com/JAY-cyber-LAB/risk-analytics-genai-platform.git
cd risk-analytics-genai-platform

python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS: source .venv/bin/activate

pip install -e ".[dev]"

# 1. Run all unit & end-to-end tests
pytest -v

# 2. Run full 15,000-applicant SQL -> OOT Risk -> CUPED A/B -> Copilot Eval pipeline
python -m risklab.cli run-all --config configs/pipeline.yaml

# 3. Ask the citation-backed Risk Copilot a governance question
python -m risklab.cli ask "What PSI threshold requires escalating to the Model Risk Committee?"

# 4. (Optional) Launch interactive Streamlit PoC viewer
pip install -e ".[ui]"
streamlit run app/streamlit_app.py
```

---

## Governance & Technical Documentation

- **Quarterly Tech Radar**: [2026 Q4 GenAI & Risk Analytics Tech Radar](docs/tech_radar/2026Q4_genai_risk_analytics_radar.md)
- **Architecture Decision Records**:
  - [ADR-001: Out-of-Time Validation, WOE Scorecard + Calibrated GBDT, and PSI Gates](docs/adr/ADR-001-oot-validation-woe-scorecard-and-psi-gates.md)
  - [ADR-002: CUPED Variance Reduction & SRM Guardrails for Credit Policy A/B Tests](docs/adr/ADR-002-cuped-variance-reduction-and-srm-guardrails.md)
  - [ADR-003: Citation-Backed Auditable RAG Copilot with Quantitative Eval Harness](docs/adr/ADR-003-auditable-rag-copilot-and-eval-harness.md)

## Roadmap

- **`v1.0.0` (Current)**: SQL `ODS → DWD → ADS` feature mart, OOT WOE Scorecard + Calibrated GBDT, monthly PSI/CSI monitor, profit cutoff frontier, SRM + CUPED + Holm-Bonferroni A/B engine, hybrid RAG Risk Copilot + 15-query Eval Harness + Tech Radar + optional Streamlit PoC.
- **`v2.0.0` (Planned)**: Migrate SQL mart to `dbt-core` + DuckDB, add `PostgreSQL + pgvector` retrieval backend, `FastAPI` scoring/copilot service, SHAP attribution & `MLflow` tracking.
- **`v3.0.0` (Planned)**: Functional Data Analysis (FDA / FPCA) plugin modeling 6-month continuous utilization/payment curves for OOT lift ablation.
