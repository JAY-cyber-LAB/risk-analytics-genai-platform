# Credit Underwriting & Expected Loss Policy

## Section 1: Expected Loss & Risk-Adjusted Profit Formula
For each approved retail credit application, Expected Loss is computed as `EL = PD * LGD * EAD`, where `PD` is calibrated 12-month Probability of Default, `LGD` is Loss Given Default (standard retail unsecured assumption: 65%), and `EAD` is Exposure at Default (loan principal). Expected net profit balances performing interest margin (`14%` net spread) against expected credit loss.

## Section 2: High-Risk Behavioral Triggers & Explainability
Applications exhibiting two or more 30+ Days Past Due (`dpd30_count_6m >= 2`) events in the prior 6 months, utilization escalation (`util_trend_3m_vs_prev3m > 0.15`), or elevated Debt-to-Income (`debt_to_income > 0.45`) require adverse-action reason codes. Scorecard Weight-of-Evidence (WOE) log-odds contributions provide deterministic, regulator-auditable reason codes for credit denials.

## Section 3: Policy Cutoffs & Portfolio Guardrails
Approval-rate expansion experiments must define explicit bad-rate guardrails before launch. Any cutoff change projected to push portfolio OOT bad rate above 6.5% requires senior risk committee sign-off.
