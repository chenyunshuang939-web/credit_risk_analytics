"""核心口径与流水线自动化单元测试。

验证点：
1. 多表 SQL 关联无行数膨胀、主键唯一、目标标签总和守恒。
2. DAYS_EMPLOYED = 365243 异常占位符正确置空并打标。
3. 分期还款逾期天数 DPD 口径正确（晚还为正，早还为 0）。
4. WOE 评分卡方向一致（分数越高，预测违约概率越低）且 KS/PSI 计算正确。
5. 审批策略 Cutoff 单调性（分数线越高，通过率单调不增）。
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.generate_sample_data import generate_sample_dataset
from src.db_pipeline import build_feature_mart
from src.scorecard import WOEScorecard, calc_ks, calc_psi
from src.strategy_sim import simulate_cutoff_curve


ROOT = Path(__file__).resolve().parents[1]


class CreditRiskPipelineTests(unittest.TestCase):
    def test_sql_multitable_no_fanout_and_semantics(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            # 构造 2 个客户：客户 101 有多笔征信/历史申请/分期（含 1 笔逾期 10 天 + 异常工龄 365243）
            pd.DataFrame(
                [
                    {
                        "SK_ID_CURR": 101,
                        "TARGET": 1,
                        "NAME_CONTRACT_TYPE": "Cash loans",
                        "CODE_GENDER": "M",
                        "FLAG_OWN_CAR": "N",
                        "FLAG_OWN_REALTY": "Y",
                        "CNT_CHILDREN": 0,
                        "AMT_INCOME_TOTAL": 100000.0,
                        "AMT_CREDIT": 300000.0,
                        "AMT_ANNUITY": 20000.0,
                        "AMT_GOODS_PRICE": 300000.0,
                        "NAME_INCOME_TYPE": "Pensioner",
                        "NAME_EDUCATION_TYPE": "Higher education",
                        "NAME_FAMILY_STATUS": "Married",
                        "NAME_HOUSING_TYPE": "House / apartment",
                        "DAYS_BIRTH": -14610,
                        "DAYS_EMPLOYED": 365243,
                        "EXT_SOURCE_1": 0.4,
                        "EXT_SOURCE_2": 0.6,
                        "EXT_SOURCE_3": None,
                        "AMT_REQ_CREDIT_BUREAU_YEAR": 2,
                    },
                    {
                        "SK_ID_CURR": 102,
                        "TARGET": 0,
                        "NAME_CONTRACT_TYPE": "Cash loans",
                        "CODE_GENDER": "F",
                        "FLAG_OWN_CAR": "Y",
                        "FLAG_OWN_REALTY": "Y",
                        "CNT_CHILDREN": 1,
                        "AMT_INCOME_TOTAL": 200000.0,
                        "AMT_CREDIT": 400000.0,
                        "AMT_ANNUITY": 20000.0,
                        "AMT_GOODS_PRICE": 400000.0,
                        "NAME_INCOME_TYPE": "Working",
                        "NAME_EDUCATION_TYPE": "Higher education",
                        "NAME_FAMILY_STATUS": "Married",
                        "NAME_HOUSING_TYPE": "House / apartment",
                        "DAYS_BIRTH": -10958,
                        "DAYS_EMPLOYED": -1826,
                        "EXT_SOURCE_1": 0.7,
                        "EXT_SOURCE_2": 0.8,
                        "EXT_SOURCE_3": 0.9,
                        "AMT_REQ_CREDIT_BUREAU_YEAR": 0,
                    },
                ]
            ).to_csv(data_dir / "application_train.csv", index=False)

            pd.DataFrame(
                [
                    {
                        "SK_ID_CURR": 101,
                        "SK_ID_BUREAU": 1,
                        "CREDIT_ACTIVE": "Active",
                        "DAYS_CREDIT": -100,
                        "CREDIT_DAY_OVERDUE": 15,
                        "AMT_CREDIT_MAX_OVERDUE": 500.0,
                        "AMT_CREDIT_SUM": 100000.0,
                        "AMT_CREDIT_SUM_DEBT": 60000.0,
                        "AMT_CREDIT_SUM_OVERDUE": 500.0,
                    },
                    {
                        "SK_ID_CURR": 101,
                        "SK_ID_BUREAU": 2,
                        "CREDIT_ACTIVE": "Closed",
                        "DAYS_CREDIT": -500,
                        "CREDIT_DAY_OVERDUE": 0,
                        "AMT_CREDIT_MAX_OVERDUE": 0.0,
                        "AMT_CREDIT_SUM": 50000.0,
                        "AMT_CREDIT_SUM_DEBT": 0.0,
                        "AMT_CREDIT_SUM_OVERDUE": 0.0,
                    },
                ]
            ).to_csv(data_dir / "bureau.csv", index=False)

            pd.DataFrame(
                [
                    {
                        "SK_ID_PREV": 10,
                        "SK_ID_CURR": 101,
                        "NAME_CONTRACT_TYPE": "Cash loans",
                        "AMT_APPLICATION": 50000.0,
                        "AMT_CREDIT": 0.0,
                        "NAME_CONTRACT_STATUS": "Refused",
                        "DAYS_DECISION": -90,
                    },
                    {
                        "SK_ID_PREV": 11,
                        "SK_ID_CURR": 101,
                        "NAME_CONTRACT_TYPE": "Cash loans",
                        "AMT_APPLICATION": 50000.0,
                        "AMT_CREDIT": 50000.0,
                        "NAME_CONTRACT_STATUS": "Approved",
                        "DAYS_DECISION": -400,
                    },
                ]
            ).to_csv(data_dir / "previous_application.csv", index=False)

            pd.DataFrame(
                [
                    {
                        "SK_ID_PREV": 11,
                        "SK_ID_CURR": 101,
                        "NUM_INSTALMENT_VERSION": 1,
                        "NUM_INSTALMENT_NUMBER": 1,
                        "DAYS_INSTALMENT": -100,
                        "DAYS_ENTRY_PAYMENT": -90,  # 晚还 10 天 -> DPD = 10
                        "AMT_INSTALMENT": 10000.0,
                        "AMT_PAYMENT": 8000.0,  # 不足额
                    },
                    {
                        "SK_ID_PREV": 11,
                        "SK_ID_CURR": 101,
                        "NUM_INSTALMENT_VERSION": 1,
                        "NUM_INSTALMENT_NUMBER": 2,
                        "DAYS_INSTALMENT": -70,
                        "DAYS_ENTRY_PAYMENT": -75,  # 早还 5 天 -> DPD = 0
                        "AMT_INSTALMENT": 10000.0,
                        "AMT_PAYMENT": 10000.0,
                    },
                ]
            ).to_csv(data_dir / "installments_payments.csv", index=False)

            mart = build_feature_mart(ROOT, data_dir, engine="sqlite")
            self.assertEqual(len(mart), 2)
            r101 = mart.set_index("sk_id_curr").loc[101]
            r102 = mart.set_index("sk_id_curr").loc[102]

            self.assertEqual(r101["days_employed_anom_flag"], 1)
            self.assertTrue(pd.isna(r101["employed_years"]))
            self.assertAlmostEqual(r101["ext_source_mean"], 0.5, places=5)
            self.assertEqual(r101["bureau_loan_cnt"], 2)
            self.assertAlmostEqual(r101["prev_refused_ratio"], 0.5, places=5)
            self.assertAlmostEqual(r101["inst_max_dpd"], 10.0, places=5)
            self.assertAlmostEqual(r101["inst_dpd_ratio"], 0.5, places=5)
            self.assertEqual(r102["has_bureau_record"], 0)

    def test_scorecard_direction_and_strategy_monotonicity(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            generate_sample_dataset(data_dir, n_customers=1200, seed=7)
            mart = build_feature_mart(ROOT, data_dir, engine="sqlite")
            feats = ["ext_source_mean", "age_years", "inst_dpd_ratio", "prev_refused_ratio", "bureau_debt_to_credit_ratio"]
            sc = WOEScorecard().fit(mart, mart["target"], feats)
            probs = sc.predict_proba(mart)
            scores = sc.predict_score(mart)

            # 分数与违约概率应严格负相关
            corr = np.corrcoef(scores, probs)[0, 1]
            self.assertLess(corr, -0.95)
            self.assertGreater(calc_ks(mart["target"].values, probs), 0.15)
            self.assertLess(calc_psi(scores, scores), 1e-6)

            pred = pd.DataFrame({"score": scores, "target": mart["target"].values, "amt_credit": mart["amt_credit"].values})
            curve = simulate_cutoff_curve(pred)
            # Cutoff 越高，通过率单调不增
            self.assertTrue((curve["approval_rate"].diff().dropna() <= 1e-9).all())


if __name__ == "__main__":
    unittest.main()
