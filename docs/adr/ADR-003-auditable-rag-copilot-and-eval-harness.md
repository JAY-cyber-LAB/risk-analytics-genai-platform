# ADR-003: Citation-Backed Auditable RAG Copilot with Quantitative Eval Harness

- **Status**: Accepted
- **Date**: 2026-12-31

## Context
Enterprise Risk & Compliance teams increasingly use GenAI to summarize monitoring alerts and answer policy questions, yet free-form LLM answers risk numerical hallucination and unverified regulatory advice.

## Decision
1. Ground policy QA in a deterministic hybrid retriever (BM25 + TF-IDF cosine fusion) over versioned markdown policy chunks, enforcing mandatory `[cite: doc_id#section]` citations and structured JSON memo schemas.
2. Separate numerical computation (Python/SQL risk engine) from narrative synthesis (Copilot), so zero numbers are invented by an LLM.
3. Provide an offline-reproducible mode (zero paid API key required for CI/reproducibility) alongside an optional OpenAI-compatible LLM adapter, gated by a 15-query quantitative Eval Harness (`Recall@3`, `MRR`, citation rate, keyword coverage).

## Trade-offs
- **Pros**: 100% deterministic CI testing, full auditability, zero risk of hallucinated model metrics.
- **Cons**: Offline template synthesis is less fluent than a frontier LLM, which is why the optional API adapter is cleanly pluggable.
