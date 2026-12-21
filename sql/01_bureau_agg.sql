-- ============================================================================
-- 01_bureau_agg.sql
-- 粒度：SK_ID_CURR（客户级）
-- 目的：从外部征信表 bureau 聚合历史授信、在贷余额、逾期与近1年征信活跃特征
-- 防膨胀原则：先按 SK_ID_CURR 严格聚合为一行一客，再与主表 LEFT JOIN
-- ============================================================================
DROP TABLE IF EXISTS mart_bureau_agg;

CREATE TABLE mart_bureau_agg AS
WITH ranked_bureau AS (
    SELECT
        sk_id_curr,
        sk_id_bureau,
        credit_active,
        days_credit,
        credit_day_overdue,
        COALESCE(amt_credit_sum, 0.0)         AS amt_credit_sum,
        COALESCE(amt_credit_sum_debt, 0.0)    AS amt_credit_sum_debt,
        COALESCE(amt_credit_sum_overdue, 0.0) AS amt_credit_sum_overdue,
        ROW_NUMBER() OVER (
            PARTITION BY sk_id_curr
            ORDER BY days_credit DESC, sk_id_bureau DESC
        ) AS rn_recent
    FROM raw_bureau
)
SELECT
    sk_id_curr,
    COUNT(*)                                                                AS bureau_loan_cnt,
    SUM(CASE WHEN credit_active = 'Active' THEN 1 ELSE 0 END)               AS bureau_active_cnt,
    SUM(CASE WHEN credit_active = 'Closed' THEN 1 ELSE 0 END)               AS bureau_closed_cnt,
    SUM(CASE WHEN credit_active = 'Active' THEN 1.0 ELSE 0.0 END)
        / NULLIF(COUNT(*), 0)                                               AS bureau_active_ratio,
    SUM(CASE WHEN days_credit >= -365 THEN 1 ELSE 0 END)                    AS bureau_loan_cnt_1y,
    SUM(CASE WHEN days_credit >= -180 THEN 1 ELSE 0 END)                    AS bureau_loan_cnt_180d,
    MAX(days_credit)                                                        AS bureau_last_credit_days,
    MIN(days_credit)                                                        AS bureau_first_credit_days,
    SUM(amt_credit_sum)                                                     AS bureau_total_credit,
    SUM(amt_credit_sum_debt)                                                AS bureau_total_debt,
    SUM(CASE WHEN credit_active = 'Active' THEN amt_credit_sum_debt ELSE 0.0 END)
                                                                            AS bureau_active_debt,
    SUM(amt_credit_sum_debt) / NULLIF(SUM(amt_credit_sum), 0)               AS bureau_debt_to_credit_ratio,
    SUM(amt_credit_sum_overdue)                                             AS bureau_total_overdue_amt,
    MAX(COALESCE(credit_day_overdue, 0))                                    AS bureau_max_overdue_days,
    SUM(CASE WHEN COALESCE(credit_day_overdue, 0) > 0
                  OR amt_credit_sum_overdue > 0 THEN 1 ELSE 0 END)          AS bureau_overdue_cnt,
    -- 最近 3 笔外部征信记录的在贷占比（窗口函数切片）
    AVG(CASE WHEN rn_recent <= 3 AND credit_active = 'Active' THEN 1.0
             WHEN rn_recent <= 3 THEN 0.0 END)                              AS bureau_recent3_active_ratio
FROM ranked_bureau
GROUP BY sk_id_curr;
