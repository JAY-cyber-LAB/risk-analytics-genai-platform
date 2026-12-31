"""Optional interactive Streamlit PoC viewer for Risk Analytics & Auditable Copilot.

Run after `python -m risklab.cli run-all --config configs/pipeline.yaml`:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from risklab.copilot import RiskAnalyticsCopilot

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "v1_run"

st.set_page_config(page_title="Risk Analytics & GenAI Copilot PoC", layout="wide")
st.title("Risk Analytics, CUPED A/B Testing & Auditable GenAI Copilot")

if not (RESULTS / "02_modeling" / "risk_modeling_summary.json").exists():
    st.warning("Run `python -m risklab.cli run-all --config configs/pipeline.yaml` first to generate artifacts.")
    st.stop()

mod_summary = json.loads((RESULTS / "02_modeling" / "risk_modeling_summary.json").read_text(encoding="utf-8"))
ab_report = json.loads((RESULTS / "03_ab_testing" / "ab_experiment_report.json").read_text(encoding="utf-8"))
memo = json.loads((RESULTS / "04_copilot" / "executive_risk_memo.json").read_text(encoding="utf-8"))
eval_rep = json.loads((RESULTS / "04_copilot" / "copilot_eval_report.json").read_text(encoding="utf-8"))

c1, c2, c3, c4 = st.columns(4)
c1.metric("OOT Calibrated GBDT AUC", f"{mod_summary['calibrated_gbdt_oot']['roc_auc']:.4f}")
c2.metric("OOT Score PSI", f"{mod_summary['oot_overall_score_psi']:.4f}")
c3.metric("CUPED Variance Reduction", f"{ab_report['cuped_stats']['variance_reduction_pct']:.1f}%")
c4.metric("Copilot Recall@3", f"{eval_rep['recall_at_k']:.2%}")

tab1, tab2, tab3 = st.tabs(["Executive Risk Memo", "PSI & Frontier Data", "Ask Policy Copilot"])

with tab1:
    st.subheader(memo["memo_title"])
    st.write("**Model Performance:**", memo["model_performance_summary"])
    st.write("**Drift & Governance Action:**", memo["drift_action_recommendation"])
    st.write("**Policy A/B Experiment:**", memo["experiment_decision_summary"])
    st.caption("Citations: " + ", ".join(memo["citations"]))

with tab2:
    st.subheader("Monthly OOT PSI Monitor")
    st.dataframe(pd.read_csv(RESULTS / "02_modeling" / "monthly_psi_monitor.csv"), use_container_width=True)
    st.subheader("OOT Risk-Return Cutoff Frontier")
    st.dataframe(pd.read_csv(RESULTS / "02_modeling" / "oot_profit_frontier.csv"), use_container_width=True)

with tab3:
    copilot = RiskAnalyticsCopilot(ROOT / "knowledge_base")
    query = st.text_input("Ask a Risk Governance / SR 11-7 / A/B Policy question:", value="What PSI threshold requires escalating to Model Risk Committee?")
    if query:
        ans = copilot.answer_policy_question(query, top_k=3)
        st.success(ans["answer"])
        st.json(ans["retrieved_chunks"])
