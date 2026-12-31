"""CLI entry point for end-to-end risk analytics, CUPED A/B testing, and Risk Copilot evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from risklab.ab_testing import run_policy_ab_experiment
from risklab.config import load_config
from risklab.copilot import RiskAnalyticsCopilot
from risklab.data_gen import generate_credit_tables
from risklab.eval_harness import run_copilot_eval_harness
from risklab.modeling import run_oot_risk_modeling
from risklab.sql_features import build_sql_feature_mart
from risklab.visualization import generate_risk_figures


def run_all(cfg: dict[str, Any], repo_root: Path, export_doc_figures: str | Path | None = None) -> dict[str, Any]:
    data_root = repo_root / cfg["paths"]["data_root"]
    results_root = repo_root / cfg["paths"]["results_root"]
    sql_dir = repo_root / "sql"
    kb_dir = repo_root / cfg["paths"]["knowledge_base_dir"]
    eval_path = repo_root / cfg["paths"]["eval_benchmark_path"]

    # 1. Synthetic credit origination & behavioral history
    apps_df, behavior_df = generate_credit_tables(cfg, output_root=data_root)

    # 2. Layered SQL feature warehouse (ODS -> DWD -> ADS) + automated DQ gates
    ads_df, dq_report = build_sql_feature_mart(
        apps_df,
        behavior_df,
        sql_dir=sql_dir,
        db_path=results_root / "01_warehouse" / "risk_mart.db",
    )

    # 3. Strict Out-of-Time WOE Scorecard + Calibrated GBDT + PSI/CSI + Profit Frontier
    modeling_out = run_oot_risk_modeling(ads_df, cfg, results_root=results_root)

    # 4. Credit policy A/B test with SRM, CUPED variance reduction & Holm-Bonferroni
    ab_report = run_policy_ab_experiment(
        oot_df=modeling_out["oot_df"],
        p_oot_gbdt=modeling_out["p_oot_gbdt"],
        cfg=cfg,
        results_root=results_root,
    )

    # 5. Auditable citation-backed Risk Copilot + 15-query Eval Harness
    copilot = RiskAnalyticsCopilot(kb_dir=kb_dir)
    memo = copilot.generate_executive_risk_memo(modeling_out["summary"], ab_report, results_root=results_root)
    eval_report = run_copilot_eval_harness(
        copilot,
        benchmark_path=eval_path,
        top_k=int(cfg["copilot"]["top_k"]),
        results_root=results_root,
    )

    # 6. Visual diagnostics
    fig_dir = results_root / "05_figures"
    figures = generate_risk_figures(modeling_out, ab_report, fig_dir)
    if export_doc_figures is not None:
        generate_risk_figures(modeling_out, ab_report, export_doc_figures)

    return {
        "warehouse_dq": dq_report,
        "risk_modeling": modeling_out["summary"],
        "ab_testing": ab_report,
        "copilot_eval": {k: v for k, v in eval_report.items() if k != "per_query_results"},
        "executive_memo_title": memo["memo_title"],
        "figures": figures,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="risklab", description="Credit Risk Analytics, CUPED A/B & Auditable Risk Copilot")
    sub = parser.add_subparsers(dest="command", required=True)

    p_all = sub.add_parser("run-all", help="Execute full end-to-end risk analytics & copilot evaluation pipeline.")
    p_all.add_argument("--config", default="configs/pipeline.yaml")
    p_all.add_argument("--export-doc-figures", default=None)

    p_ask = sub.add_parser("ask", help="Ask a citation-backed policy question to the Risk Copilot.")
    p_ask.add_argument("question", help="Policy or model-governance question")
    p_ask.add_argument("--config", default="configs/pipeline.yaml")

    args = parser.parse_args(argv)
    cfg_path = Path(args.config).resolve()
    repo_root = cfg_path.parent.parent if cfg_path.parent.name == "configs" else Path.cwd()
    cfg = load_config(cfg_path)

    if args.command == "run-all":
        summary = run_all(cfg, repo_root=repo_root, export_doc_figures=args.export_doc_figures)
        print(json.dumps(summary, indent=2))
        return 0
    if args.command == "ask":
        copilot = RiskAnalyticsCopilot(kb_dir=repo_root / cfg["paths"]["knowledge_base_dir"])
        ans = copilot.answer_policy_question(args.question, top_k=int(cfg["copilot"]["top_k"]))
        print(json.dumps(ans, indent=2, ensure_ascii=False))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
