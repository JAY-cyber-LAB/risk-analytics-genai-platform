# ADR-001: Out-of-Time Validation, WOE Scorecard + Calibrated GBDT, and PSI Drift Gates

- **Status**: Accepted
- **Date**: 2026-12-31

## Context
Credit portfolios suffer from class imbalance (~5–10% default), macroeconomic regime shifts, and strict regulatory explainability requirements (SR 11-7 / adverse-action notices). Random splits hide temporal drift, while uncalibrated tree models distort Expected Loss (`EL = PD * LGD * EAD`).

## Decision
1. Enforce a strict **Out-of-Time (OOT)** split (`months 1–13` development vs. `months 14–18` unseen OOT test).
2. Benchmark an interpretable **WOE + L2 Logistic Regression Scorecard** (with explicit Information Value feature screening and deterministic log-odds reason codes) against a **Calibrated Histogram GBDT** (Isotonic calibration).
3. Monitor monthly OOT score distribution shift via **Population Stability Index (PSI)** (`0.10` warn / `0.25` alert) and feature-level **CSI**.

## Trade-offs
- **Pros**: Balances regulatory auditability, probability calibration accuracy (Brier Score), and nonlinear discriminatory lift (ROC-AUC, PR-AUC, KS).
- **Cons**: WOE quantile binning discards intra-bin fine nonlinearities compared to GBDT, motivating the dual-model benchmark.
