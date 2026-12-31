# Quarterly Emerging Tech Radar — Risk Analytics & GenAI (2026 Q4)

> **Purpose**: Quarterly internal technical assessment guiding Risk & Compliance analytics teams on which data, statistical, and Generative AI technologies are ready for production adoption versus controlled PoC experimentation.

| Ring | Technology / Practice | Business Impact in Risk Analytics | Key Risk / Adoption Gate |
|---|---|---|---|
| **ADOPT** | **WOE Scorecard + Calibrated GBDT Ensemble** | Combines regulator-auditable log-odds explainability with nonlinear tree lift; supports Expected Loss pricing | Requires strict Out-of-Time (OOT) validation and monthly PSI/CSI drift gates |
| **ADOPT** | **SQL Layered Feature Marts (`ODS → DWD → ADS`, DuckDB / dbt)** | Eliminates notebook feature skew, enforces point-in-time joins, provides automated data-quality tests | Enforce origination-date cutoffs to prevent look-ahead leakage |
| **ADOPT** | **SRM + CUPED + Holm-Bonferroni Experimentation** | Cuts required A/B test sample size by 25–45% while protecting against broken randomization and p-hacking | Pre-experiment covariate must be strictly orthogonal to treatment assignment |
| **TRIAL** | **Citation-Backed RAG Copilot for Model Risk & Policy QA** | Cuts analyst policy-lookup and validation-memo drafting time by surfacing exact SR 11-7 / internal policy clauses | Must pass quantitative Retrieval `Recall@K`, citation faithfulness, and schema eval gates |
| **TRIAL** | **Structured-Output LLM Executive Risk Summarization** | Translates PSI alerts, KS degradation, and cohort attribution tables into concise senior-stakeholder memos | Restrict LLM strictly to verified quantitative payloads; forbid free-form numeric fabrication |
| **ASSESS** | **Multi-Step Stateful Agentic Workflows (LangGraph) for Root-Cause Triage** | Orchestrates SQL anomaly queries → CSI checks → draft incident tickets across risk monitoring teams | High variance in long-horizon tool calls; requires deterministic fallback & human-in-the-loop approval |
| **ASSESS** | **Functional Data Analysis (FDA / FPCA) for Behavioral Trajectory Curves** | Captures continuous shape dynamics in rolling utilization/payment curves beyond coarse summary ratios | Evaluate incremental OOT PR-AUC lift over standard SQL rolling features before productionization |
| **HOLD** | **Autonomous Unaudited LLM Underwriting / Credit Decisions** | High hallucination, fairness/disparate-impact, and regulatory non-compliance risk | Explicitly prohibited under Model Risk Governance; keep LLMs strictly in auditable decision-support roles |
