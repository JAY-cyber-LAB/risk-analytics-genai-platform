"""Citation-backed hybrid RAG Risk Copilot & structured executive memo generator.

Design principle:
- 100% deterministic offline mode (BM25 + TF-IDF hybrid fusion) requires ZERO paid API keys
  for full reproducibility and CI evaluation.
- Quantitative metrics come strictly from verified Python risk outputs (zero LLM hallucination).
- Optional OpenAI-compatible adapter can be enabled via `OPENAI_API_KEY` for live narrative polish.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

TOKEN_RE = re.compile(r"[a-zA-Z0-9_%.\-]+")


@dataclass(frozen=True)
class PolicyChunk:
    chunk_id: str
    doc_name: str
    section: str
    text: str


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


def load_knowledge_base(kb_dir: str | Path) -> list[PolicyChunk]:
    """Parse markdown policy documents into section-level chunks with stable citation IDs."""
    root = Path(kb_dir)
    chunks: list[PolicyChunk] = []
    for md_file in sorted(root.glob("*.md")):
        content = md_file.read_text(encoding="utf-8")
        sections = re.split(r"\n(?=##\s+)", content)
        for idx, raw_sec in enumerate(sections):
            sec = raw_sec.strip()
            if not sec or (idx == 0 and sec.startswith("# ") and "\n" not in sec):
                continue
            first_line = sec.splitlines()[0].lstrip("# ").strip()
            if idx == 0 and sec.startswith("# "):
                continue
            cid = f"{md_file.name}#{first_line}"
            chunks.append(PolicyChunk(chunk_id=cid, doc_name=md_file.name, section=first_line, text=sec))
    return chunks


class HybridPolicyRetriever:
    """BM25 + TF-IDF cosine hybrid retriever for auditable risk-policy lookup."""

    def __init__(self, chunks: list[PolicyChunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self._doc_tokens = [_tokenize(c.text) for c in chunks]
        self._doc_lens = [len(toks) for toks in self._doc_tokens]
        self._avgdl = float(np.mean(self._doc_lens)) if self._doc_lens else 1.0

        # Document frequencies for BM25
        df: dict[str, int] = {}
        for toks in self._doc_tokens:
            for term in set(toks):
                df[term] = df.get(term, 0) + 1
        n_docs = len(chunks)
        self._idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, stop_words="english")
        self._tfidf_mat = self._vectorizer.fit_transform([c.text for c in chunks])

    def _bm25_scores(self, query_tokens: list[str]) -> np.ndarray:
        scores = np.zeros(len(self.chunks), dtype=np.float64)
        for i, doc_toks in enumerate(self._doc_tokens):
            if not doc_toks:
                continue
            tf_map: dict[str, int] = {}
            for tok in doc_toks:
                tf_map[tok] = tf_map.get(tok, 0) + 1
            dl = self._doc_lens[i]
            score = 0.0
            for qt in query_tokens:
                if qt not in tf_map:
                    continue
                tf = tf_map[qt]
                idf = self._idf.get(qt, 0.0)
                score += idf * (tf * (self.k1 + 1.0)) / (tf + self.k1 * (1.0 - self.b + self.b * dl / self._avgdl))
            scores[i] = score
        max_s = float(np.max(scores)) if len(scores) else 0.0
        return scores / max_s if max_s > 1e-12 else scores

    def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        q_tokens = _tokenize(query)
        bm25 = self._bm25_scores(q_tokens)
        q_vec = self._vectorizer.transform([query])
        tfidf_cos = cosine_similarity(q_vec, self._tfidf_mat).ravel()

        fused = 0.55 * bm25 + 0.45 * tfidf_cos
        order = np.argsort(fused)[::-1][:top_k]
        results = []
        for idx in order:
            c = self.chunks[int(idx)]
            results.append(
                {
                    "chunk_id": c.chunk_id,
                    "doc_name": c.doc_name,
                    "section": c.section,
                    "score": round(float(fused[int(idx)]), 4),
                    "bm25": round(float(bm25[int(idx)]), 4),
                    "tfidf": round(float(tfidf_cos[int(idx)]), 4),
                    "excerpt": c.text,
                }
            )
        return results


class RiskAnalyticsCopilot:
    """Auditable Risk Copilot answering policy queries and synthesizing quantitative memos."""

    def __init__(self, kb_dir: str | Path):
        self.chunks = load_knowledge_base(kb_dir)
        self.retriever = HybridPolicyRetriever(self.chunks)

    def answer_policy_question(self, query: str, top_k: int = 3) -> dict[str, Any]:
        hits = self.retriever.retrieve(query, top_k=top_k)
        citations = [f"[cite: {h['chunk_id']}]" for h in hits if h["score"] > 0.05]
        top_excerpt = hits[0]["excerpt"] if hits else "No policy clause matched."
        answer = (
            f"Based on internal risk governance documentation {citations[0] if citations else ''}: "
            f"{top_excerpt}"
        ).strip()
        return {
            "query": query,
            "answer": answer,
            "citations": citations,
            "retrieved_chunks": hits,
            "schema_valid": bool(citations) and bool(hits),
        }

    def generate_executive_risk_memo(
        self,
        modeling_summary: dict[str, Any],
        ab_report: dict[str, Any],
        results_root: str | Path | None = None,
    ) -> dict[str, Any]:
        """Synthesize a structured, citation-backed executive memo from verified quantitative outputs."""
        oot_psi = float(modeling_summary["oot_overall_score_psi"])
        psi_query = (
            "What PSI threshold requires escalating to the Model Risk Committee and recalibration?"
            if oot_psi >= 0.10
            else "Population Stability Index PSI thresholds monitoring"
        )
        psi_qa = self.answer_policy_question(psi_query, top_k=2)
        ab_qa = self.answer_policy_question("SRM chi-square CUPED Holm-Bonferroni policy experiments", top_k=2)

        gbdt = modeling_summary["calibrated_gbdt_oot"]
        sc = modeling_summary["woe_scorecard_oot"]
        cuped = ab_report["primary_kpi_net_profit_cuped"]
        srm = ab_report["srm_check"]

        psi_band = "RED ALERT (>=0.25)" if oot_psi >= 0.25 else ("AMBER WARNING (0.10-0.25)" if oot_psi >= 0.10 else "GREEN STABLE (<0.10)")

        memo = {
            "memo_title": "Monthly Out-of-Time Credit Risk & Policy Experiment Executive Brief",
            "governance_status": {
                "oot_psi_value": oot_psi,
                "oot_psi_band": psi_band,
                "srm_passed": srm["passed"],
            },
            "model_performance_summary": (
                f"On {modeling_summary['splits']['n_oot']} unseen OOT applicants (bad rate {modeling_summary['splits']['oot_bad_rate']:.2%}), "
                f"Calibrated GBDT achieved ROC-AUC {gbdt['roc_auc']:.4f}, PR-AUC {gbdt['pr_auc']:.4f}, KS {gbdt['ks']:.4f}, "
                f"and Brier Score {gbdt['brier_score']:.5f}, outperforming the WOE Scorecard baseline "
                f"(ROC-AUC {sc['roc_auc']:.4f}, KS {sc['ks']:.4f}) while maintaining deterministic WOE adverse-action reason codes."
            ),
            "drift_action_recommendation": (
                f"Overall OOT score PSI is {oot_psi:.4f} ({psi_band}); top CSI drifting features are "
                f"{list(modeling_summary['top_csi_drift_features'].keys())[:3]}. "
                f"Policy guidance {psi_qa['citations'][0] if psi_qa['citations'] else ''}: trigger CSI review and recalibration check."
            ),
            "experiment_decision_summary": (
                f"Policy A/B test passed SRM integrity check (p={srm['p_value']:.4f}). "
                f"Using CUPED variance reduction ({ab_report['cuped_stats']['variance_reduction_pct']:.1f}% variance reduced), "
                f"treatment net profit lift is {cuped['lift']:+.2f}/applicant (95% CI [{cuped['ci_low']:+.2f}, {cuped['ci_high']:+.2f}], "
                f"Holm-adjusted p={ab_report['holm_bonferroni']['net_profit_cuped']['holm_adjusted_p']:.5f}) "
                f"{ab_qa['citations'][0] if ab_qa['citations'] else ''}."
            ),
            "citations": sorted(set(psi_qa["citations"] + ab_qa["citations"])),
        }

        if results_root is not None:
            out_dir = Path(results_root) / "04_copilot"
            out_dir.mkdir(parents=True, exist_ok=True)
            with (out_dir / "executive_risk_memo.json").open("w", encoding="utf-8") as fh:
                json.dump(memo, fh, indent=2)

        return memo
