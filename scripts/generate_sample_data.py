"""生成与 Kaggle Home Credit Default Risk 完全同构的 4 张模拟测试表。

用途：在尚未下载 2.6GB 真实 Kaggle 数据前，用于本地快速验证 PostgreSQL/SQLite 流水线、
单元测试和 Streamlit 交互看板。正式写进简历前，请务必替换为真实 Kaggle 数据运行！
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_sample_dataset(out_dir: Path, n_customers: int = 4000, seed: int = 42) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    sk_ids = np.arange(100001, 100001 + n_customers)

    # 潜在风险因子（用于构造真实的跨表风险信号）
    latent_risk = rng.normal(0.0, 1.0, size=n_customers)

    ext1 = np.clip(0.55 - 0.16 * latent_risk + rng.normal(0, 0.12, n_customers), 0.02, 0.98)
    ext2 = np.clip(0.52 - 0.18 * latent_risk + rng.normal(0, 0.11, n_customers), 0.02, 0.98)
    ext3 = np.clip(0.50 - 0.17 * latent_risk + rng.normal(0, 0.12, n_customers), 0.02, 0.98)
    ext1[rng.random(n_customers) < 0.35] = np.nan
    ext3[rng.random(n_customers) < 0.18] = np.nan

    age_years = np.clip(rng.normal(41, 11, n_customers) - 2.5 * latent_risk, 21, 68)
    days_birth = (-age_years * 365.25).astype(int)
    days_employed = (-np.clip(rng.exponential(2000, n_customers), 30, 12000)).astype(int)
    # 注入与真实 Home Credit 一致的 365243 异常占位符（约 15%）
    days_employed[rng.random(n_customers) < 0.15] = 365243

    income = np.round(np.exp(rng.normal(11.9, 0.45, n_customers)), -2)
    credit = np.round(income * np.clip(rng.normal(3.2, 1.2, n_customers) + 0.3 * latent_risk, 0.5, 10.0), -2)
    annuity = np.round(credit * rng.uniform(0.04, 0.09, n_customers), -1)
    goods_price = np.round(credit * rng.uniform(0.85, 1.0, n_customers), -2)

    # 1. bureau（约 85% 客户有外部征信记录，每人 1-6 笔）
    bureau_rows = []
    bid = 5000001
    bureau_risk_signal = np.zeros(n_customers)
    for idx, cid in enumerate(sk_ids):
        if rng.random() < 0.15:
            continue
        k = int(rng.integers(1, 7))
        for _ in range(k):
            days_c = int(-rng.integers(10, 2500))
            active = "Active" if rng.random() < (0.35 + 0.10 * np.tanh(latent_risk[idx])) else "Closed"
            c_sum = float(np.round(rng.uniform(30000, 400000), 2))
            debt_ratio = float(np.clip(0.35 + 0.20 * latent_risk[idx] + rng.normal(0, 0.15), 0.0, 1.1)) if active == "Active" else 0.0
            c_debt = float(np.round(c_sum * debt_ratio, 2))
            has_od = rng.random() < (0.04 + 0.06 * max(latent_risk[idx], 0))
            od_days = int(rng.integers(5, 90)) if has_od else 0
            od_amt = float(np.round(c_sum * rng.uniform(0.02, 0.2), 2)) if has_od else 0.0
            if has_od:
                bureau_risk_signal[idx] += 0.5
            bureau_rows.append(
                (cid, bid, active, days_c, od_days, od_amt, c_sum, c_debt, od_amt)
            )
            bid += 1

    # 2. previous_application（约 90% 客户有历史申请，每人 1-5 笔）
    prev_rows = []
    pid = 2000001
    prev_ref_signal = np.zeros(n_customers)
    for idx, cid in enumerate(sk_ids):
        if rng.random() < 0.10:
            continue
        k = int(rng.integers(1, 6))
        for _ in range(k):
            days_d = int(-rng.integers(15, 1800))
            p_refuse = float(np.clip(0.14 + 0.12 * latent_risk[idx], 0.02, 0.75))
            r = rng.random()
            if r < p_refuse:
                status = "Refused"
                prev_ref_signal[idx] += 0.35
            elif r < p_refuse + 0.12:
                status = "Canceled"
            else:
                status = "Approved"
            app_amt = float(np.round(rng.uniform(20000, 350000), 2))
            cred_amt = float(np.round(app_amt * rng.uniform(0.85, 1.1), 2)) if status == "Approved" else 0.0
            prev_rows.append((pid, cid, "Cash loans", app_amt, cred_amt, status, days_d))
            pid += 1

    # 3. installments_payments（约 90% 客户有分期还款流水，每人 6-18 期）
    inst_rows = []
    dpd_signal = np.zeros(n_customers)
    for idx, cid in enumerate(sk_ids):
        if rng.random() < 0.10:
            continue
        k = int(rng.integers(6, 19))
        prev_id_for_c = 3000000 + idx
        for m in range(1, k + 1):
            due_day = -30 * m
            p_late = float(np.clip(0.08 + 0.08 * latent_risk[idx], 0.01, 0.65))
            late_days = int(rng.integers(1, 35)) if rng.random() < p_late else -int(rng.integers(0, 8))
            pay_day = due_day + late_days
            amt_inst = float(np.round(rng.uniform(4000, 25000), 2))
            underpay = rng.random() < (0.05 + 0.05 * max(latent_risk[idx], 0))
            amt_pay = float(np.round(amt_inst * rng.uniform(0.5, 0.95), 2)) if underpay else amt_inst
            if late_days > 0:
                dpd_signal[idx] += 0.15
            inst_rows.append((prev_id_for_c, cid, 1.0, m, due_day, pay_day, amt_inst, amt_pay))

    # 综合潜变量与跨表行为生成违约标签（整体违约率约 8%–9%，贴近真实 Home Credit 的 8.07%）
    logits = (
        -2.75
        + 0.70 * latent_risk
        + 0.45 * np.clip(bureau_risk_signal, 0, 2)
        + 0.35 * np.clip(prev_ref_signal, 0, 2)
        + 0.45 * np.clip(dpd_signal, 0, 2)
    )
    prob = 1.0 / (1.0 + np.exp(-logits))
    target = (rng.random(n_customers) < prob).astype(int)

    app_df = pd.DataFrame(
        {
            "SK_ID_CURR": sk_ids,
            "TARGET": target,
            "NAME_CONTRACT_TYPE": rng.choice(["Cash loans", "Revolving loans"], size=n_customers, p=[0.90, 0.10]),
            "CODE_GENDER": rng.choice(["F", "M"], size=n_customers, p=[0.65, 0.35]),
            "FLAG_OWN_CAR": rng.choice(["Y", "N"], size=n_customers, p=[0.34, 0.66]),
            "FLAG_OWN_REALTY": rng.choice(["Y", "N"], size=n_customers, p=[0.69, 0.31]),
            "CNT_CHILDREN": rng.choice([0, 1, 2, 3], size=n_customers, p=[0.70, 0.20, 0.08, 0.02]),
            "AMT_INCOME_TOTAL": income,
            "AMT_CREDIT": credit,
            "AMT_ANNUITY": annuity,
            "AMT_GOODS_PRICE": goods_price,
            "NAME_INCOME_TYPE": rng.choice(
                ["Working", "Commercial associate", "Pensioner", "State servant"],
                size=n_customers,
                p=[0.52, 0.23, 0.18, 0.07],
            ),
            "NAME_EDUCATION_TYPE": rng.choice(
                ["Secondary / secondary special", "Higher education", "Incomplete higher"],
                size=n_customers,
                p=[0.71, 0.25, 0.04],
            ),
            "NAME_FAMILY_STATUS": rng.choice(
                ["Married", "Single / not married", "Civil marriage", "Separated"],
                size=n_customers,
                p=[0.64, 0.16, 0.12, 0.08],
            ),
            "NAME_HOUSING_TYPE": rng.choice(
                ["House / apartment", "With parents", "Rented apartment"],
                size=n_customers,
                p=[0.88, 0.07, 0.05],
            ),
            "DAYS_BIRTH": days_birth,
            "DAYS_EMPLOYED": days_employed,
            "EXT_SOURCE_1": np.round(ext1, 4),
            "EXT_SOURCE_2": np.round(ext2, 4),
            "EXT_SOURCE_3": np.round(ext3, 4),
            "AMT_REQ_CREDIT_BUREAU_YEAR": rng.poisson(1.8, size=n_customers),
        }
    )

    bureau_df = pd.DataFrame(
        bureau_rows,
        columns=[
            "SK_ID_CURR",
            "SK_ID_BUREAU",
            "CREDIT_ACTIVE",
            "DAYS_CREDIT",
            "CREDIT_DAY_OVERDUE",
            "AMT_CREDIT_MAX_OVERDUE",
            "AMT_CREDIT_SUM",
            "AMT_CREDIT_SUM_DEBT",
            "AMT_CREDIT_SUM_OVERDUE",
        ],
    )
    prev_df = pd.DataFrame(
        prev_rows,
        columns=[
            "SK_ID_PREV",
            "SK_ID_CURR",
            "NAME_CONTRACT_TYPE",
            "AMT_APPLICATION",
            "AMT_CREDIT",
            "NAME_CONTRACT_STATUS",
            "DAYS_DECISION",
        ],
    )
    inst_df = pd.DataFrame(
        inst_rows,
        columns=[
            "SK_ID_PREV",
            "SK_ID_CURR",
            "NUM_INSTALMENT_VERSION",
            "NUM_INSTALMENT_NUMBER",
            "DAYS_INSTALMENT",
            "DAYS_ENTRY_PAYMENT",
            "AMT_INSTALMENT",
            "AMT_PAYMENT",
        ],
    )

    app_df.to_csv(out_dir / "application_train.csv", index=False)
    bureau_df.to_csv(out_dir / "bureau.csv", index=False)
    prev_df.to_csv(out_dir / "previous_application.csv", index=False)
    inst_df.to_csv(out_dir / "installments_payments.csv", index=False)
    print(
        f"模拟样本已生成至 {out_dir}:\n"
        f"  application_train: {len(app_df):,} 行 (违约率 {app_df['TARGET'].mean():.2%})\n"
        f"  bureau: {len(bureau_df):,} 行\n"
        f"  previous_application: {len(prev_df):,} 行\n"
        f"  installments_payments: {len(inst_df):,} 行"
    )


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    generate_sample_dataset(root / "data/sample")
