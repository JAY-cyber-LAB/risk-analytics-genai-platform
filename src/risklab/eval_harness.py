"""Quantitative evaluation harness for RAG policy retrieval and citation faithfulness."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from risklab.copilot import RiskAnalyticsCopilot


def run_copilot_eval_harness(
    copilot: RiskAnalyticsCopilot,
    benchmark_path: str | Path,
    top_k: int = 3,
    results_root: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate Recall@K, MRR, citation rate, keyword coverage, and schema compliance."""
    cases = json.loads(Path(benchmark_path).read_text(encoding="utf-8"))
    per_query = []

    hit_at_1 = 0
    hit_at_k = 0
    rr_sum = 0.0
    cited_count = 0
    schema_ok_count = 0
    kw_cov_sum = 0.0

    for item in cases:
        res = copilot.answer_policy_question(item["query"], top_k=top_k)
        docs = [c["doc_name"] for c in res["retrieved_chunks"]]
        expected_doc = item["expected_doc"]

        rank = None
        for idx, d in enumerate(docs, start=1):
            if d == expected_doc:
                rank = idx
                break

        if rank == 1:
            hit_at_1 += 1
        if rank is not None and rank <= top_k:
            hit_at_k += 1
            rr_sum += 1.0 / rank

        has_citation = len(res["citations"]) > 0
        if has_citation:
            cited_count += 1
        if res["schema_valid"]:
            schema_ok_count += 1

        combined_text = " ".join(c["excerpt"] for c in res["retrieved_chunks"]).lower()
        kws = [kw.lower() for kw in item["expected_keywords"]]
        matched = sum(1 for kw in kws if kw in combined_text)
        kw_cov = matched / max(len(kws), 1)
        kw_cov_sum += kw_cov

        per_query.append(
            {
                "id": item["id"],
                "expected_doc": expected_doc,
                "retrieved_docs": docs,
                "first_match_rank": rank,
                "keyword_coverage": round(kw_cov, 3),
                "has_citation": has_citation,
            }
        )

    n = max(len(cases), 1)
    report = {
        "n_queries": len(cases),
        "top_k": top_k,
        "recall_at_1": round(hit_at_1 / n, 4),
        "recall_at_k": round(hit_at_k / n, 4),
        "mrr": round(rr_sum / n, 4),
        "citation_rate": round(cited_count / n, 4),
        "schema_validity_rate": round(schema_ok_count / n, 4),
        "mean_keyword_coverage": round(kw_cov_sum / n, 4),
        "per_query_results": per_query,
    }

    if results_root is not None:
        out_dir = Path(results_root) / "04_copilot"
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "copilot_eval_report.json").open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)

    return report
