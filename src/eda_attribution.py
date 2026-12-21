"""风险归因探索分析（EDA）与统计学显著性检验。

输出：
- outputs/pbi_risk_attribution.csv：可直接导入 Power BI 的多维度违约率归因表（含 95% Wilson 置信区间与相对风险倍数）
- outputs/eda_summary.json：整体概览与卡方检验 p 值
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """二项比例的 95% Wilson 置信区间（小样本下比正态近似更稳健）。"""
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def _prepare_segments(df: pd.DataFrame) -> pd.DataFrame:
    seg = df.copy()
    seg["age_band"] = pd.cut(
        seg["age_years"],
        bins=[0, 25, 35, 45, 55, 120],
        labels=["<=25", "26-35", "36-45", "46-55", "55+"],
    ).astype(str)
    seg["dti_band"] = pd.cut(
        seg["annuity_to_income_ratio"],
        bins=[-np.inf, 0.10, 0.20, 0.30, 0.50, np.inf],
        labels=["<=10%", "10%-20%", "20%-30%", "30%-50%", ">50%"],
    ).astype(str)
    seg["prior_dpd_flag"] = np.where(
        seg["has_inst_record"] == 0,
        "无分期历史",
        np.where(seg["inst_dpd_cnt"] > 0, "历史有逾期(DPD>0)", "历史无逾期"),
    )
    seg["prior_refusal_flag"] = np.where(
        seg["has_prev_app_record"] == 0,
        "无历史申请",
        np.where(seg["prev_refused_cnt"] > 0, "历史曾被拒贷", "历史无拒贷"),
    )
    seg["bureau_debt_band"] = pd.cut(
        seg["bureau_debt_to_credit_ratio"],
        bins=[-np.inf, 0.0, 0.3, 0.6, 0.85, np.inf],
        labels=["0%", "0-30%", "30-60%", "60-85%", ">85%"],
    ).astype(str)
    seg.loc[seg["bureau_debt_to_credit_ratio"].isna(), "bureau_debt_band"] = "无外部征信"
    return seg


def run_eda_attribution(df: pd.DataFrame, out_dir: Path) -> Tuple[pd.DataFrame, dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    seg = _prepare_segments(df)
    overall_bad_rate = float(seg["target"].mean())

    dimensions = [
        ("name_contract_type", "合同类型"),
        ("age_band", "年龄分段"),
        ("dti_band", "月供收入比(DTI)"),
        ("prior_dpd_flag", "历史分期逾期情况"),
        ("prior_refusal_flag", "历史申请拒贷情况"),
        ("bureau_debt_band", "外部征信负债率"),
        ("name_education_type", "学历层次"),
        ("flag_own_realty", "是否有房产"),
    ]

    rows: List[dict] = []
    chi2_results: List[dict] = []

    for col, label in dimensions:
        if col not in seg.columns:
            continue
        series = seg[col].fillna("MISSING").astype(str)
        ct = pd.crosstab(series, seg["target"])
        p_val = float("nan")
        if ct.shape[0] >= 2 and ct.shape[1] == 2:
            _, p_val, _, _ = chi2_contingency(ct)
        chi2_results.append({"dimension": label, "column": col, "chi2_p_value": p_val})

        grouped = (
            seg.assign(_grp=series)
            .groupby("_grp", as_index=False)
            .agg(
                applicants=("target", "size"),
                bad_cnt=("target", "sum"),
                avg_credit=("amt_credit", "mean"),
                avg_income=("amt_income_total", "mean"),
            )
        )
        grouped["bad_rate"] = grouped["bad_cnt"] / grouped["applicants"]
        grouped["share"] = grouped["applicants"] / len(seg)
        grouped["risk_lift"] = grouped["bad_rate"] / overall_bad_rate if overall_bad_rate > 0 else np.nan

        for _, r in grouped.iterrows():
            lo, hi = wilson_ci(int(r["bad_cnt"]), int(r["applicants"]))
            rows.append(
                {
                    "dimension": label,
                    "column": col,
                    "segment": r["_grp"],
                    "applicants": int(r["applicants"]),
                    "share": float(r["share"]),
                    "bad_cnt": int(r["bad_cnt"]),
                    "bad_rate": float(r["bad_rate"]),
                    "bad_rate_ci_low": lo,
                    "bad_rate_ci_high": hi,
                    "risk_lift": float(r["risk_lift"]),
                    "avg_credit": float(r["avg_credit"]),
                    "avg_income": float(r["avg_income"]),
                    "chi2_p_value": p_val,
                }
            )

    attr_df = pd.DataFrame(rows)
    attr_df.to_csv(out_dir / "pbi_risk_attribution.csv", index=False, encoding="utf-8-sig")

    summary = {
        "total_applicants": int(len(df)),
        "total_defaults": int(df["target"].sum()),
        "overall_default_rate": overall_bad_rate,
        "days_employed_anomaly_rate": float(df["days_employed_anom_flag"].mean())
        if "days_employed_anom_flag" in df.columns
        else None,
        "bureau_coverage_rate": float(df["has_bureau_record"].mean())
        if "has_bureau_record" in df.columns
        else None,
        "prev_app_coverage_rate": float(df["has_prev_app_record"].mean())
        if "has_prev_app_record" in df.columns
        else None,
        "installment_coverage_rate": float(df["has_inst_record"].mean())
        if "has_inst_record" in df.columns
        else None,
        "chi2_tests": chi2_results,
    }
    (out_dir / "eda_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return attr_df, summary
