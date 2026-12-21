-- ============================================================================
-- 02_prev_app_agg.sql
-- 粒度：SK_ID_CURR（客户级）
-- 目的：从历史申请表 previous_application 提取申请频次、拒贷率、批核额/申请额比及近3次申请表现
-- ============================================================================
DROP TABLE IF EXISTS mart_prev_app_agg;

CREATE TABLE mart_prev_app_agg AS
WITH ranked_prev AS (
    SELECT
        sk_id_curr,
        sk_id_prev,
        name_contract_status,
        days_decision,
        COALESCE(amt_application, 0.0) AS amt_application,
        COALESCE(amt_credit, 0.0)      AS amt_credit,
        ROW_NUMBER() OVER (
            PARTITION BY sk_id_curr
            ORDER BY days_decision DESC, sk_id_prev DESC
        ) AS rn_recent
    FROM raw_previous_application
)
SELECT
    sk_id_curr,
    COUNT(*)                                                                AS prev_app_cnt,
    SUM(CASE WHEN name_contract_status = 'Approved' THEN 1 ELSE 0 END)      AS prev_approved_cnt,
    SUM(CASE WHEN name_contract_status = 'Refused'  THEN 1 ELSE 0 END)      AS prev_refused_cnt,
    SUM(CASE WHEN name_contract_status = 'Canceled' THEN 1 ELSE 0 END)      AS prev_canceled_cnt,
    SUM(CASE WHEN name_contract_status = 'Refused' THEN 1.0 ELSE 0.0 END)
        / NULLIF(COUNT(*), 0)                                               AS prev_refused_ratio,
    SUM(CASE WHEN name_contract_status = 'Approved' THEN 1.0 ELSE 0.0 END)
        / NULLIF(COUNT(*), 0)                                               AS prev_approved_ratio,
    SUM(CASE WHEN days_decision >= -365 THEN 1 ELSE 0 END)                  AS prev_app_cnt_1y,
    SUM(CASE WHEN days_decision >= -365 AND name_contract_status = 'Refused' THEN 1 ELSE 0 END)
                                                                            AS prev_refused_cnt_1y,
    MAX(days_decision)                                                      AS prev_last_decision_days,
    AVG(CASE WHEN amt_application > 0 THEN amt_credit / amt_application END)
                                                                            AS prev_avg_credit_to_app_ratio,
    -- 最近 3 次历史申请的拒贷率（捕捉近期风险恶化信号）
    AVG(CASE WHEN rn_recent <= 3 AND name_contract_status = 'Refused' THEN 1.0
             WHEN rn_recent <= 3 THEN 0.0 END)                              AS prev_recent3_refused_ratio
FROM ranked_prev
GROUP BY sk_id_curr;
