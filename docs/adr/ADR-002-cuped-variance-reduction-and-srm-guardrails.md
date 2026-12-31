# ADR-002: CUPED Variance Reduction & SRM Guardrails for Credit Policy A/B Tests

- **Status**: Accepted
- **Date**: 2026-12-31

## Context
Policy experiments in retail credit (e.g., risk-calibrated underwriting cutoffs) face high outcome variance due to heavy-tailed default losses and limited test traffic. Simultaneously, broken traffic splits (SRM) or unchecked multiple testing across guardrail KPIs frequently cause false launches.

## Decision
1. Gate all experiment analysis behind a **Sample Ratio Mismatch (SRM)** chi-square test (`p < 0.01` aborts interpretation).
2. Apply **CUPED** (`Y_cuped = Y - theta * (X - E[X])`) using strictly pre-assignment 90-day behavioral spend as covariate `X`, reporting empirical variance reduction %.
3. Apply **Holm-Bonferroni** family-wise error rate correction across simultaneous primary and guardrail metrics (Net Profit, Approval Rate, Bad Rate).

## Trade-offs
- **Pros**: Substantially narrows confidence intervals without increasing portfolio risk exposure; mathematically prevents p-hacking.
- **Cons**: Requires reliable, strictly pre-assignment covariate logging unaffected by treatment.
