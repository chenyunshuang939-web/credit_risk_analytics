-- ============================================================================
-- 04_feature_mart.sql
-- 粒度：SK_ID_CURR（严格与 raw_application_train 行数 1:1 对齐）
-- 目的：合并申请主表与 3 张聚合特征表，清洗异常哨兵值（DAYS_EMPLOYED = 365243），
--       衍生核心风控比率特征（DTI、授信收入比、外部评分均值等）。
-- ============================================================================
DROP TABLE IF EXISTS mart_credit_features;

CREATE TABLE mart_credit_features AS
SELECT
    a.sk_id_curr,
    a.target,
    a.name_contract_type,
    a.code_gender,
    a.flag_own_car,
    a.flag_own_realty,
    a.cnt_children,
    a.amt_income_total,
    a.amt_credit,
    a.amt_annuity,
    a.amt_goods_price,
    a.name_income_type,
    a.name_education_type,
    a.name_family_status,
    a.name_housing_type,

    -- 年龄与工龄清洗：Home Credit 中 DAYS_EMPLOYED = 365243 为无业/退休异常占位符
    ROUND(CAST(-a.days_birth / 365.25 AS DECIMAL(10, 2)), 2)                 AS age_years,
    CASE WHEN a.days_employed = 365243 THEN 1 ELSE 0 END                     AS days_employed_anom_flag,
    CASE WHEN a.days_employed = 365243 THEN NULL
         ELSE ROUND(CAST(-a.days_employed / 365.25 AS DECIMAL(10, 2)), 2) END AS employed_years,

    -- 核心申请比率特征
    a.amt_credit  / NULLIF(a.amt_income_total, 0)                            AS credit_to_income_ratio,
    a.amt_annuity / NULLIF(a.amt_income_total, 0)                            AS annuity_to_income_ratio,
    a.amt_annuity / NULLIF(a.amt_credit, 0)                                  AS annuity_to_credit_ratio,
    a.amt_credit  / NULLIF(a.amt_goods_price, 0)                             AS credit_to_goods_ratio,

    -- 外部评分（缺失保留，同时构造均值与可用个数）
    a.ext_source_1,
    a.ext_source_2,
    a.ext_source_3,
    (COALESCE(a.ext_source_1, 0) + COALESCE(a.ext_source_2, 0) + COALESCE(a.ext_source_3, 0))
        / NULLIF(
            (CASE WHEN a.ext_source_1 IS NOT NULL THEN 1 ELSE 0 END)
          + (CASE WHEN a.ext_source_2 IS NOT NULL THEN 1 ELSE 0 END)
          + (CASE WHEN a.ext_source_3 IS NOT NULL THEN 1 ELSE 0 END), 0
        )                                                                    AS ext_source_mean,
    (CASE WHEN a.ext_source_1 IS NOT NULL THEN 1 ELSE 0 END)
      + (CASE WHEN a.ext_source_2 IS NOT NULL THEN 1 ELSE 0 END)
      + (CASE WHEN a.ext_source_3 IS NOT NULL THEN 1 ELSE 0 END)             AS ext_source_cnt,
    COALESCE(a.amt_req_credit_bureau_year, 0)                                AS bureau_inq_1y,

    -- 外部征信表特征（无记录标记 has_bureau_record = 0）
    CASE WHEN b.sk_id_curr IS NOT NULL THEN 1 ELSE 0 END                     AS has_bureau_record,
    COALESCE(b.bureau_loan_cnt, 0)                                           AS bureau_loan_cnt,
    COALESCE(b.bureau_active_cnt, 0)                                         AS bureau_active_cnt,
    b.bureau_active_ratio,
    COALESCE(b.bureau_loan_cnt_1y, 0)                                        AS bureau_loan_cnt_1y,
    COALESCE(b.bureau_loan_cnt_180d, 0)                                      AS bureau_loan_cnt_180d,
    b.bureau_last_credit_days,
    COALESCE(b.bureau_total_credit, 0.0)                                     AS bureau_total_credit,
    COALESCE(b.bureau_total_debt, 0.0)                                       AS bureau_total_debt,
    b.bureau_debt_to_credit_ratio,
    COALESCE(b.bureau_total_overdue_amt, 0.0)                                AS bureau_total_overdue_amt,
    COALESCE(b.bureau_max_overdue_days, 0)                                   AS bureau_max_overdue_days,
    COALESCE(b.bureau_overdue_cnt, 0)                                        AS bureau_overdue_cnt,
    b.bureau_recent3_active_ratio,

    -- 历史申请表特征
    CASE WHEN p.sk_id_curr IS NOT NULL THEN 1 ELSE 0 END                     AS has_prev_app_record,
    COALESCE(p.prev_app_cnt, 0)                                              AS prev_app_cnt,
    COALESCE(p.prev_approved_cnt, 0)                                         AS prev_approved_cnt,
    COALESCE(p.prev_refused_cnt, 0)                                          AS prev_refused_cnt,
    p.prev_refused_ratio,
    p.prev_approved_ratio,
    COALESCE(p.prev_app_cnt_1y, 0)                                           AS prev_app_cnt_1y,
    COALESCE(p.prev_refused_cnt_1y, 0)                                       AS prev_refused_cnt_1y,
    p.prev_avg_credit_to_app_ratio,
    p.prev_recent3_refused_ratio,

    -- 分期还款流水特征
    CASE WHEN i.sk_id_curr IS NOT NULL THEN 1 ELSE 0 END                     AS has_inst_record,
    COALESCE(i.inst_cnt, 0)                                                  AS inst_cnt,
    COALESCE(i.inst_dpd_cnt, 0)                                              AS inst_dpd_cnt,
    i.inst_dpd_ratio,
    COALESCE(i.inst_dpd7_cnt, 0)                                             AS inst_dpd7_cnt,
    COALESCE(i.inst_dpd30_cnt, 0)                                            AS inst_dpd30_cnt,
    COALESCE(i.inst_max_dpd, 0.0)                                            AS inst_max_dpd,
    COALESCE(i.inst_avg_dpd, 0.0)                                            AS inst_avg_dpd,
    i.inst_underpaid_ratio,
    i.inst_total_pay_ratio,
    i.inst_dpd_ratio_180d,
    i.inst_dpd_ratio_365d,
    i.inst_recent6_avg_dpd,
    i.inst_recent6_dpd_ratio

FROM raw_application_train a
LEFT JOIN mart_bureau_agg      b ON a.sk_id_curr = b.sk_id_curr
LEFT JOIN mart_prev_app_agg    p ON a.sk_id_curr = p.sk_id_curr
LEFT JOIN mart_installment_agg i ON a.sk_id_curr = i.sk_id_curr;
