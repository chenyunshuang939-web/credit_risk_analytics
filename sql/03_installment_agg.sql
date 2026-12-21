-- ============================================================================
-- 03_installment_agg.sql
-- 粒度：SK_ID_CURR（客户级）
-- 目的：从千万级分期还款流水 installments_payments 计算逾期天数 DPD、不足额还款率、
--       多时间窗（近180天/365天）及最近6期还款恶化指标
-- 口径说明：days_instalment 与 days_entry_payment 均为相对当前申请日的负天数，
--           因此 dpd = GREATEST(days_entry_payment - days_instalment, 0) > 0 表示逾期。
-- ============================================================================
DROP TABLE IF EXISTS mart_installment_agg;

CREATE TABLE mart_installment_agg AS
WITH base_inst AS (
    SELECT
        sk_id_curr,
        sk_id_prev,
        days_instalment,
        days_entry_payment,
        COALESCE(amt_instalment, 0.0) AS amt_instalment,
        COALESCE(amt_payment, 0.0)    AS amt_payment,
        CASE
            WHEN days_entry_payment IS NOT NULL AND days_instalment IS NOT NULL
                 AND days_entry_payment > days_instalment
            THEN days_entry_payment - days_instalment
            ELSE 0.0
        END AS dpd,
        CASE
            WHEN COALESCE(amt_instalment, 0.0) > 0
                 AND COALESCE(amt_payment, 0.0) < amt_instalment - 1e-6
            THEN 1 ELSE 0
        END AS is_underpaid,
        ROW_NUMBER() OVER (
            PARTITION BY sk_id_curr
            ORDER BY days_instalment DESC, sk_id_prev DESC
        ) AS rn_recent
    FROM raw_installments_payments
)
SELECT
    sk_id_curr,
    COUNT(*)                                                                AS inst_cnt,
    COUNT(DISTINCT sk_id_prev)                                              AS inst_prev_loan_cnt,
    SUM(CASE WHEN dpd > 0 THEN 1 ELSE 0 END)                                AS inst_dpd_cnt,
    SUM(CASE WHEN dpd > 0 THEN 1.0 ELSE 0.0 END) / NULLIF(COUNT(*), 0)      AS inst_dpd_ratio,
    SUM(CASE WHEN dpd >= 7 THEN 1 ELSE 0 END)                               AS inst_dpd7_cnt,
    SUM(CASE WHEN dpd >= 30 THEN 1 ELSE 0 END)                              AS inst_dpd30_cnt,
    MAX(dpd)                                                                AS inst_max_dpd,
    AVG(dpd)                                                                AS inst_avg_dpd,
    SUM(is_underpaid) * 1.0 / NULLIF(COUNT(*), 0)                           AS inst_underpaid_ratio,
    SUM(amt_payment) / NULLIF(SUM(amt_instalment), 0)                       AS inst_total_pay_ratio,
    -- 近 180 天 / 近 365 天逾期率
    SUM(CASE WHEN days_instalment >= -180 AND dpd > 0 THEN 1.0 ELSE 0.0 END)
        / NULLIF(SUM(CASE WHEN days_instalment >= -180 THEN 1 ELSE 0 END), 0)
                                                                            AS inst_dpd_ratio_180d,
    SUM(CASE WHEN days_instalment >= -365 AND dpd > 0 THEN 1.0 ELSE 0.0 END)
        / NULLIF(SUM(CASE WHEN days_instalment >= -365 THEN 1 ELSE 0 END), 0)
                                                                            AS inst_dpd_ratio_365d,
    -- 最近 6 期平均逾期天数与逾期占比（捕捉近期还款恶化）
    AVG(CASE WHEN rn_recent <= 6 THEN dpd END)                              AS inst_recent6_avg_dpd,
    AVG(CASE WHEN rn_recent <= 6 AND dpd > 0 THEN 1.0
             WHEN rn_recent <= 6 THEN 0.0 END)                              AS inst_recent6_dpd_ratio
FROM base_inst
GROUP BY sk_id_curr;
