# Experimentation & GenAI Governance Standards

## Section 1: A/B Testing Integrity & SRM Checks
All credit policy and pricing A/B tests must pass a Sample Ratio Mismatch (SRM) chi-square test (`p >= 0.01`) prior to interpreting treatment effects. Experiments failing SRM are invalid due to randomization or logging defects and must be halted immediately.

## Section 2: Variance Reduction & Multiple Testing
To detect modest profit lifts without over-exposing the portfolio to risk, analysts are encouraged to apply CUPED (Controlled-experiment Using Pre-Experiment Data) using strictly pre-assignment covariates (e.g., 90-day pre-experiment spend). When evaluating multiple primary and guardrail KPIs simultaneously, Holm-Bonferroni family-wise error correction must be reported alongside raw p-values.

## Section 3: Generative AI & LLM Audit Controls in Risk Analytics
Generative AI copilots used in Risk & Compliance workflows must operate as decision-support assistants with mandatory source citations (`[cite: doc_id#section]`), structured schema validation, and quantitative retrieval/faithfulness evaluation. Unaudited autonomous LLM credit approval or uncited regulatory advice is strictly prohibited (Tech Radar ring: Hold).
