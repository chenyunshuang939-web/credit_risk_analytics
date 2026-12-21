"""审批策略 Cutoff 与净收益测算模块 + 核心可视化图表生成。

把风控模型从“指标评估（AUC/KS）”推进到“商业决策（通过率-坏账率-净收益权衡）”，
并输出 Power BI 汇总表与可直接嵌入报告/作品集的高清图表。
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def simulate_cutoff_curve(
    pred_df: pd.DataFrame,
    interest_yield: float = 0.14,
    lgd: float = 0.65,
    op_cost_per_loan: float = 500.0,
) -> pd.DataFrame:
    """按不同评分卡切点（Cutoff）模拟审批通过率、坏账率与预期净收益。"""
    scores = pred_df["score"].values
    y = pred_df["target"].values
    amt = pred_df["amt_credit"].fillna(pred_df["amt_credit"].median()).values
    total_n = len(pred_df)
    total_bad = max(int(y.sum()), 1)

    low = int(np.floor(np.quantile(scores, 0.02) / 10) * 10)
    high = int(np.ceil(np.quantile(scores, 0.98) / 10) * 10)
    cutoffs = list(range(low, high + 1, 10))
    if not cutoffs:
        cutoffs = [500, 550, 600, 650]

    rows = []
    for c in cutoffs:
        approved = scores >= c
        n_app = int(approved.sum())
        if n_app == 0:
            continue
        n_rej = total_n - n_app
        app_bad = int(y[approved].sum())
        rej_bad = int(y[~approved].sum())
        app_amt = float(amt[approved].sum())
        good_amt = float(amt[approved & (y == 0)].sum())
        bad_amt = float(amt[approved & (y == 1)].sum())

        interest_income = good_amt * interest_yield
        credit_loss = bad_amt * lgd
        op_cost = n_app * op_cost_per_loan
        net_profit = interest_income - credit_loss - op_cost

        rows.append(
            {
                "cutoff_score": c,
                "approval_rate": n_app / total_n,
                "approved_cnt": n_app,
                "rejected_cnt": n_rej,
                "approved_bad_rate": app_bad / n_app,
                "rejected_bad_rate": (rej_bad / n_rej) if n_rej > 0 else 0.0,
                "bad_capture_rate": rej_bad / total_bad,
                "approved_amount": app_amt,
                "interest_income": interest_income,
                "credit_loss": credit_loss,
                "net_profit": net_profit,
                "roi": net_profit / app_amt if app_amt > 0 else 0.0,
            }
        )
    return pd.DataFrame(rows)


def run_strategy_analysis(
    pred_df: pd.DataFrame,
    iv_df: pd.DataFrame,
    decile_df: pd.DataFrame,
    out_dir: Path,
    interest_yield: float = 0.14,
    lgd: float = 0.65,
    op_cost_per_loan: float = 500.0,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    curve = simulate_cutoff_curve(pred_df, interest_yield=interest_yield, lgd=lgd, op_cost_per_loan=op_cost_per_loan)
    curve.to_csv(out_dir / "pbi_strategy_curve.csv", index=False, encoding="utf-8-sig")

    best_row = curve.loc[curve["net_profit"].idxmax()]
    all_pass = curve.iloc[0]

    # LGD 敏感性分析（检验不同回收率假设下最优切点是否稳健）
    sens_rows = []
    for lgd_val in [0.50, 0.65, 0.80]:
        c_tmp = simulate_cutoff_curve(pred_df, interest_yield=interest_yield, lgd=lgd_val, op_cost_per_loan=op_cost_per_loan)
        b_tmp = c_tmp.loc[c_tmp["net_profit"].idxmax()]
        sens_rows.append(
            {
                "interest_yield": interest_yield,
                "lgd": lgd_val,
                "optimal_cutoff": int(b_tmp["cutoff_score"]),
                "approval_rate": float(b_tmp["approval_rate"]),
                "approved_bad_rate": float(b_tmp["approved_bad_rate"]),
                "bad_capture_rate": float(b_tmp["bad_capture_rate"]),
                "net_profit": float(b_tmp["net_profit"]),
                "roi": float(b_tmp["roi"]),
            }
        )
    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(out_dir / "strategy_sensitivity.csv", index=False, encoding="utf-8-sig")

    # 三级审批分层摘要（自动拒绝 / 人工复核 / 自动通过）
    opt_c = int(best_row["cutoff_score"])
    gray_high = opt_c + 40
    tiers = np.select(
        [pred_df["score"] < opt_c, pred_df["score"] < gray_high],
        ["1_Auto_Reject", "2_Manual_Review"],
        default="3_Auto_Approve",
    )
    tier_tbl = (
        pred_df.assign(decision_tier=tiers)
        .groupby("decision_tier", as_index=False)
        .agg(
            applicants=("target", "size"),
            bad_cnt=("target", "sum"),
            avg_score=("score", "mean"),
            avg_credit=("amt_credit", "mean"),
        )
    )
    tier_tbl["share"] = tier_tbl["applicants"] / len(pred_df)
    tier_tbl["bad_rate"] = tier_tbl["bad_cnt"] / tier_tbl["applicants"]
    tier_tbl.to_csv(out_dir / "pbi_decision_tiers.csv", index=False, encoding="utf-8-sig")

    _plot_charts(curve, iv_df, decile_df, opt_c, out_dir)

    summary = {
        "assumptions": {
            "interest_yield": interest_yield,
            "lgd": lgd,
            "op_cost_per_loan": op_cost_per_loan,
        },
        "optimal_cutoff": opt_c,
        "optimal_approval_rate": float(best_row["approval_rate"]),
        "optimal_approved_bad_rate": float(best_row["approved_bad_rate"]),
        "optimal_bad_capture_rate": float(best_row["bad_capture_rate"]),
        "optimal_net_profit": float(best_row["net_profit"]),
        "baseline_all_pass_bad_rate": float(pred_df["target"].mean()),
        "baseline_lowest_cutoff_profit": float(all_pass["net_profit"]),
        "profit_improvement_vs_no_cutoff": float(best_row["net_profit"] - all_pass["net_profit"]),
    }
    return curve, sens_df, summary


def _plot_charts(
    curve: pd.DataFrame, iv_df: pd.DataFrame, decile_df: pd.DataFrame, opt_c: int, out_dir: Path
) -> None:
    plt.rcParams.update({"figure.dpi": 140, "axes.spines.top": False, "axes.spines.right": False})

    # 1. Top 12 特征 IV 柱状图
    top_iv = iv_df.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    colors = ["#1f6f78" if v >= 0.1 else "#6ba3be" for v in top_iv["iv"]]
    ax.barh(top_iv["feature"], top_iv["iv"], color=colors)
    ax.axvline(0.02, color="#d97742", linestyle="--", linewidth=1, label="IV = 0.02 threshold")
    ax.axvline(0.10, color="#9e2a2b", linestyle=":", linewidth=1, label="IV = 0.10 medium power")
    ax.set_xlabel("Information Value (IV)")
    ax.set_title("Top 12 Risk Features by Information Value (Train Set)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "woe_iv_top_features.png")
    plt.close(fig)

    # 2. 评分卡十分位违约率与累计坏账捕获率图
    fig, ax1 = plt.subplots(figsize=(9, 4.5))
    x = decile_df["decile"]
    ax1.bar(x, decile_df["bad_rate"] * 100, color="#2a7b88", alpha=0.85, label="Decile Bad Rate (%)")
    ax1.set_xlabel("Risk Decile (1 = Highest Risk / Lowest Score)")
    ax1.set_ylabel("Default Rate (%)", color="#2a7b88")
    ax1.set_xticks(x)
    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x, decile_df["cum_bad_capture"] * 100, color="#d97742", marker="o", linewidth=2, label="Cumulative Bad Capture (%)")
    ax2.set_ylabel("Cumulative Bad Capture (%)", color="#d97742")
    ax1.set_title("Scorecard Risk Rank-Ordering & Cumulative Bad Capture (Test Set)")
    fig.tight_layout()
    fig.savefig(out_dir / "ks_lift_curve.png")
    plt.close(fig)

    # 3. 策略 Cutoff：通过率 vs 坏账率 vs 预期净收益曲线
    fig, ax1 = plt.subplots(figsize=(9.5, 4.6))
    ax1.plot(curve["cutoff_score"], curve["net_profit"] / 1e6, color="#1f6f78", linewidth=2.2, label="Expected Net Profit (Million)")
    ax1.axvline(opt_c, color="#9e2a2b", linestyle="--", linewidth=1.3, label=f"Optimal Cutoff = {opt_c}")
    ax1.set_xlabel("Scorecard Cutoff (Approve if Score >= Cutoff)")
    ax1.set_ylabel("Expected Net Profit (Million)", color="#1f6f78")
    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(curve["cutoff_score"], curve["approval_rate"] * 100, color="#3b82f6", linestyle="-.", label="Approval Rate (%)")
    ax2.plot(curve["cutoff_score"], curve["approved_bad_rate"] * 100, color="#d97742", linestyle=":", linewidth=2, label="Approved Bad Rate (%)")
    ax2.set_ylabel("Rate (%)")
    ax1.set_title("Approval Strategy Tradeoff: Net Profit, Approval Rate & Bad Rate")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "strategy_profit_curve.png")
    plt.close(fig)
