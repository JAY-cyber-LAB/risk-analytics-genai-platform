-- Layer 1: ODS -> DWD (Cleaned application & behavioral repayment detail tables)
-- Compatible with SQLite 3.25+ and DuckDB (dbt-ready staging SQL)

DROP VIEW IF EXISTS dwd_applications;
CREATE VIEW dwd_applications AS
SELECT
    applicant_id,
    cohort_month,
    ROUND(MAX(annual_income, 1000.0), 2) AS annual_income,
    ROUND(MAX(loan_amount, 500.0), 2) AS loan_amount,
    ROUND(loan_amount / MAX(annual_income, 1000.0), 4) AS loan_to_income,
    ROUND(MIN(MAX(debt_to_income, 0.0), 1.5), 4) AS debt_to_income,
    ROUND(MIN(MAX(credit_utilization, 0.0), 1.5), 4) AS credit_utilization,
    credit_history_months,
    num_open_lines,
    recent_inquiries_6m,
    pre_experiment_spend_90d,
    is_default
FROM ods_applications
WHERE applicant_id IS NOT NULL;

DROP VIEW IF EXISTS dwd_behavioral_window;
CREATE VIEW dwd_behavioral_window AS
WITH tx_ranked AS (
    SELECT
        t.applicant_id,
        t.months_before_app,
        t.statement_balance,
        t.credit_limit,
        t.payment_amount,
        t.days_past_due,
        CASE WHEN t.credit_limit > 0 THEN t.statement_balance * 1.0 / t.credit_limit ELSE 0.0 END AS monthly_util,
        CASE WHEN t.statement_balance > 0 THEN t.payment_amount * 1.0 / t.statement_balance ELSE 1.0 END AS payment_ratio,
        AVG(CASE WHEN t.credit_limit > 0 THEN t.statement_balance * 1.0 / t.credit_limit ELSE 0.0 END)
            OVER (
                PARTITION BY t.applicant_id
                ORDER BY t.months_before_app DESC
                ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
            ) AS rolling_3m_util
    FROM ods_monthly_behavior t
)
SELECT
    applicant_id,
    COUNT(*) AS observed_months,
    ROUND(AVG(monthly_util), 4) AS avg_util_6m,
    ROUND(MAX(monthly_util), 4) AS max_util_6m,
    ROUND(AVG(CASE WHEN months_before_app <= 3 THEN monthly_util END), 4) AS avg_util_3m,
    ROUND(
        AVG(CASE WHEN months_before_app <= 3 THEN monthly_util END)
        - AVG(CASE WHEN months_before_app > 3 THEN monthly_util END),
        4
    ) AS util_trend_3m_vs_prev3m,
    ROUND(AVG(payment_ratio), 4) AS avg_payment_ratio_6m,
    SUM(CASE WHEN days_past_due >= 30 THEN 1 ELSE 0 END) AS dpd30_count_6m,
    MAX(days_past_due) AS max_dpd_6m,
    ROUND(MAX(rolling_3m_util), 4) AS peak_rolling_3m_util
FROM tx_ranked
GROUP BY applicant_id;
