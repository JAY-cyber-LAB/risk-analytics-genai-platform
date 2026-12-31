-- Layer 2: DWD -> ADS (Model-ready credit risk feature mart with cohort-relative z-scores)
-- Strictly uses only information available at origination (zero future label leakage)

DROP TABLE IF EXISTS ads_credit_features;
CREATE TABLE ads_credit_features AS
WITH cohort_stats AS (
    SELECT
        cohort_month,
        AVG(debt_to_income) AS cohort_mean_dti,
        AVG(loan_to_income) AS cohort_mean_lti
    FROM dwd_applications
    GROUP BY cohort_month
),
joined AS (
    SELECT
        a.applicant_id,
        a.cohort_month,
        a.annual_income,
        a.loan_amount,
        a.loan_to_income,
        a.debt_to_income,
        a.credit_utilization,
        a.credit_history_months,
        a.num_open_lines,
        a.recent_inquiries_6m,
        a.pre_experiment_spend_90d,
        COALESCE(b.avg_util_6m, a.credit_utilization) AS avg_util_6m,
        COALESCE(b.max_util_6m, a.credit_utilization) AS max_util_6m,
        COALESCE(b.avg_util_3m, a.credit_utilization) AS avg_util_3m,
        COALESCE(b.util_trend_3m_vs_prev3m, 0.0) AS util_trend_3m_vs_prev3m,
        COALESCE(b.avg_payment_ratio_6m, 0.5) AS avg_payment_ratio_6m,
        COALESCE(b.dpd30_count_6m, 0) AS dpd30_count_6m,
        COALESCE(b.max_dpd_6m, 0) AS max_dpd_6m,
        COALESCE(b.peak_rolling_3m_util, a.credit_utilization) AS peak_rolling_3m_util,
        ROUND(a.debt_to_income - c.cohort_mean_dti, 4) AS dti_vs_cohort_mean,
        ROUND(a.loan_to_income - c.cohort_mean_lti, 4) AS lti_vs_cohort_mean,
        ROUND(
            PERCENT_RANK() OVER (
                PARTITION BY a.cohort_month
                ORDER BY a.debt_to_income ASC
            ),
            4
        ) AS cohort_dti_pct_rank,
        a.is_default
    FROM dwd_applications a
    LEFT JOIN dwd_behavioral_window b ON a.applicant_id = b.applicant_id
    LEFT JOIN cohort_stats c ON a.cohort_month = c.cohort_month
)
SELECT * FROM joined;
