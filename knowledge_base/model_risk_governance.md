# Model Risk Management & Validation Policy (SR 11-7 Aligned)

## Section 1: Out-of-Time Validation & Leakage Controls
All retail credit scoring models must undergo strict Out-of-Time (OOT) validation using origination cohorts strictly posterior to the training and hyperparameter-tuning window. Random cross-sectional train/test splitting is prohibited as the sole approval evidence because macroeconomic shifts and vintage seasoning effects are masked by random splits.

## Section 2: Population Stability Index (PSI) Thresholds
Monthly score and feature stability must be monitored using Population Stability Index (PSI) with 10 quantile bins anchored on the development sample:
- **PSI < 0.10 (Green)**: Distribution stable; normal monitoring continues.
- **0.10 <= PSI < 0.25 (Amber / Warning)**: Moderate population shift; trigger Characteristic Stability Index (CSI) root-cause review and recalibration check within 15 business days.
- **PSI >= 0.25 (Red / Action Required)**: Significant population shift; escalate to Model Risk Committee, review underwriting cutoffs, and initiate model re-estimation or recalibration.

## Section 3: Discriminatory Power & Probability Calibration
Under imbalanced credit portfolios (default rate below 10%), model validation must report both ROC-AUC and Precision-Recall AUC (PR-AUC), alongside Kolmogorov-Smirnov (KS) separation and Brier Score calibration error. Uncalibrated probability outputs must not be fed directly into Expected Loss (EL = PD * LGD * EAD) pricing formulas.
