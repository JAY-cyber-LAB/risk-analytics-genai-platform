"""Unit & end-to-end tests for Risk Analytics Copilot RAG retrieval and Eval Harness."""

from __future__ import annotations

from pathlib import Path

from risklab.cli import run_all
from risklab.config import load_config
from risklab.copilot import RiskAnalyticsCopilot
from risklab.eval_harness import run_copilot_eval_harness

ROOT = Path(__file__).resolve().parents[1]


def test_copilot_eval_harness_meets_quality_gates() -> None:
    copilot = RiskAnalyticsCopilot(kb_dir=ROOT / "knowledge_base")
    rep = run_copilot_eval_harness(copilot, benchmark_path=ROOT / "configs" / "eval_benchmark.json", top_k=3)

    assert rep["n_queries"] == 15
    assert rep["recall_at_k"] >= 0.90
    assert rep["mrr"] >= 0.80
    assert rep["citation_rate"] == 1.0
    assert rep["schema_validity_rate"] == 1.0
    assert rep["mean_keyword_coverage"] >= 0.80


def test_full_cli_pipeline_end_to_end(tmp_path: Path) -> None:
    cfg = load_config(ROOT / "configs" / "pipeline.yaml")
    cfg["data_generation"]["n_applicants"] = 2500
    cfg["paths"]["data_root"] = str(tmp_path / "data")
    cfg["paths"]["results_root"] = str(tmp_path / "results")

    summary = run_all(cfg, repo_root=ROOT)
    assert summary["warehouse_dq"]["passed"] is True
    assert summary["ab_testing"]["srm_check"]["passed"] is True
    assert summary["ab_testing"]["cuped_stats"]["variance_reduction_pct"] > 5.0
    assert summary["copilot_eval"]["recall_at_k"] >= 0.90
    for fig in summary["figures"]:
        assert Path(fig).exists()
