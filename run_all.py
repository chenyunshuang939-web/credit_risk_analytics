"""多表个人信贷风控建模与审批策略分析 — 主入口。

用法示例：
  1. 正式运行（PostgreSQL + 真实 Kaggle Home Credit 数据，放入 data/raw/）：
     python run_all.py --engine postgresql --data-dir data/raw
  2. 快速本地演示（使用模拟样本 + SQLite/DuckDB）：
     python scripts/generate_sample_data.py
     python run_all.py --engine sqlite --data-dir data/sample
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.db_pipeline import build_feature_mart
from src.eda_attribution import run_eda_attribution
from src.lgbm_benchmark import run_tree_benchmark
from src.scorecard import evaluate_scorecard_and_export
from src.strategy_sim import run_strategy_analysis

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None


CANDIDATE_FEATURES = [
    # 申请主表基础与比率特征
    "age_years",
    "employed_years",
    "days_employed_anom_flag",
    "credit_to_income_ratio",
    "annuity_to_income_ratio",
    "annuity_to_credit_ratio",
    "credit_to_goods_ratio",
    "ext_source_1",
    "ext_source_2",
    "ext_source_3",
    "ext_source_mean",
    "ext_source_cnt",
    "bureau_inq_1y",
    "name_contract_type",
    "code_gender",
    "flag_own_car",
    "flag_own_realty",
    "name_education_type",
    "name_income_type",
    # 外部征信表特征
    "has_bureau_record",
    "bureau_loan_cnt",
    "bureau_active_cnt",
    "bureau_active_ratio",
    "bureau_loan_cnt_1y",
    "bureau_loan_cnt_180d",
    "bureau_last_credit_days",
    "bureau_debt_to_credit_ratio",
    "bureau_total_overdue_amt",
    "bureau_max_overdue_days",
    "bureau_overdue_cnt",
    "bureau_recent3_active_ratio",
    # 历史申请表特征
    "has_prev_app_record",
    "prev_app_cnt",
    "prev_refused_cnt",
    "prev_refused_ratio",
    "prev_approved_ratio",
    "prev_app_cnt_1y",
    "prev_refused_cnt_1y",
    "prev_avg_credit_to_app_ratio",
    "prev_recent3_refused_ratio",
    # 千万级分期还款流水特征
    "has_inst_record",
    "inst_cnt",
    "inst_dpd_cnt",
    "inst_dpd_ratio",
    "inst_dpd7_cnt",
    "inst_dpd30_cnt",
    "inst_max_dpd",
    "inst_avg_dpd",
    "inst_underpaid_ratio",
    "inst_total_pay_ratio",
    "inst_dpd_ratio_180d",
    "inst_dpd_ratio_365d",
    "inst_recent6_avg_dpd",
    "inst_recent6_dpd_ratio",
]


def write_report(
    out_dir: Path,
    engine: str,
    data_dir: Path,
    eda_summary: dict,
    sc_metrics: dict,
    tree_metrics: dict,
    strategy_summary: dict,
) -> None:
    txt = f"""# 多表个人信贷风控建模与审批策略分析报告

运行引擎：`{engine}` | 数据目录：`{data_dir.name}`

## 1. 数据规模与多表质量对账
- 有效申请样本数：**{eda_summary['total_applicants']:,}**；违约样本数：**{eda_summary['total_defaults']:,}**；整体违约率：**{eda_summary['overall_default_rate']:.2%}**。
- `DAYS_EMPLOYED = 365243` 异常占位符占比：**{(eda_summary['days_employed_anomaly_rate'] or 0):.2%}**（已清洗为 `NULL` 并保留异常标志位）。
- 外部征信表覆盖率：**{(eda_summary['bureau_coverage_rate'] or 0):.2%}**；历史申请覆盖率：**{(eda_summary['prev_app_coverage_rate'] or 0):.2%}**；分期还款流水覆盖率：**{(eda_summary['installment_coverage_rate'] or 0):.2%}**。
- 多表 SQL 聚合均先按 `sk_id_curr` 降维再左连接，已通过主键唯一性与目标标签总和对账（见 `sql_reconciliation.json`）。

## 2. 模型效果对比（测试集 20% 分层留出）
| 模型 | 特征数 | Test AUC | Test KS | Test Brier | Top 10% Lift | Top 20% 坏账捕获率 |
|---|---:|---:|---:|---:|---:|---:|
| {sc_metrics['model']} | {sc_metrics['selected_features_cnt']} | {sc_metrics['test_auc']:.4f} | {sc_metrics['test_ks']:.4f} | {sc_metrics['test_brier']:.4f} | {sc_metrics['top10_lift']:.2f}x | {sc_metrics['top20_bad_capture']:.2%} |
| {tree_metrics['model']} | {tree_metrics['selected_features_cnt']} | {tree_metrics['test_auc']:.4f} | {tree_metrics['test_ks']:.4f} | {tree_metrics['test_brier']:.4f} | {tree_metrics['top10_lift']:.2f}x | {tree_metrics['top20_bad_capture']:.2%} |

- 评分卡训练/测试分数 PSI：**{sc_metrics['train_test_psi']:.4f}**（`< 0.10` 表示分数分布稳定；分客群稳定性详见 `stability_psi.csv`）。

## 3. 审批策略 Cutoff 与净收益测算
- 基准假设：年化利息收益率 `{strategy_summary['assumptions']['interest_yield']:.0%}`，违约损失率 LGD `{strategy_summary['assumptions']['lgd']:.0%}`，单笔运营/审核成本 `{strategy_summary['assumptions']['op_cost_per_loan']:,.0f}`。
- 推荐最优切点（Cutoff）：**{strategy_summary['optimal_cutoff']} 分**。
  - 预计通过率：**{strategy_summary['optimal_approval_rate']:.2%}**
  - 通过客群违约率：**{strategy_summary['optimal_approved_bad_rate']:.2%}**（较全量放款违约率 `{strategy_summary['baseline_all_pass_bad_rate']:.2%}` 显著下降）
  - 坏账拦截率：**{strategy_summary['optimal_bad_capture_rate']:.2%}**
  - 模拟测试集净收益：**{strategy_summary['optimal_net_profit']:,.0f}**（不同 LGD 假设下的敏感性分析见 `strategy_sensitivity.csv`）。

## 4. 口径边界与局限
1. Home Credit 数据集采用相对申请日的天数，不含真实日历年份，因此未构造跨年份 OOT 切分，改用分层留出与分客群 PSI 校验稳定性。
2. 净收益测算依赖利息收益率与 LGD 业务假设，用于策略权衡演示与敏感性分析，上线前需接入真实资金成本与历史回收率校准。
3. 评分卡侧重可解释与监管透明，树模型作为非线性性能上限参照；生产环境可采用“硬规则拦截 + 评分卡分层 + 树模型灰区复核”的组合架构。
"""
    (out_dir / "analysis_report.md").write_text(txt, encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parent
    if load_dotenv is not None:
        load_dotenv(root / ".env")

    parser = argparse.ArgumentParser(description="多表个人信贷风控建模与审批策略分析流水线")
    parser.add_argument(
        "--engine",
        default=os.getenv("DB_ENGINE", "mysql"),
        choices=["mysql", "postgresql", "duckdb", "sqlite"],
        help="SQL 执行引擎（支持 mysql / postgresql / duckdb / sqlite）",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=root / "data/raw",
        help="包含 4 张 Home Credit CSV 的目录路径",
    )
    parser.add_argument("--test-size", type=float, default=0.20, help="分层测试集比例")
    args = parser.parse_args()

    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = args.data_dir if args.data_dir.is_absolute() else (root / args.data_dir)

    print(f"=== Step 1/5: 多表导入与 SQL 宽表构建 ({args.engine}) ===")
    df = build_feature_mart(root, data_dir, engine=args.engine)

    print("=== Step 2/5: 多维度风险归因与卡方检验 ===")
    _, eda_summary = run_eda_attribution(df, out_dir)

    print("=== Step 3/5: 分层切分与 WOE/IV 评分卡建模 ===")
    train_df, test_df = train_test_split(
        df, test_size=args.test_size, stratify=df["target"], random_state=42
    )
    sc, sc_metrics, pred_df = evaluate_scorecard_and_export(
        train_df, test_df, CANDIDATE_FEATURES, out_dir
    )

    print("=== Step 4/5: 树模型对照与特征重要性 ===")
    tree_metrics, p_tree, _ = run_tree_benchmark(
        train_df, test_df, CANDIDATE_FEATURES, out_dir
    )
    pred_df["pd_tree"] = p_tree
    pred_df.to_csv(out_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")

    comp_df = pd.DataFrame([sc_metrics, tree_metrics])
    comp_df.to_csv(out_dir / "model_comparison.csv", index=False, encoding="utf-8-sig")

    print("=== Step 5/5: 审批策略 Cutoff 测算与图表生成 ===")
    deciles = pd.read_csv(out_dir / "pbi_scorecard_deciles.csv")
    _, _, strategy_summary = run_strategy_analysis(pred_df, sc.iv_summary, deciles, out_dir)

    try:
        rel_data_dir = data_dir.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        rel_data_dir = data_dir.name

    manifest = {
        "engine": args.engine,
        "data_dir": rel_data_dir,
        "eda": eda_summary,
        "models": [sc_metrics, tree_metrics],
        "strategy": strategy_summary,
    }
    (out_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_report(out_dir, args.engine, data_dir, eda_summary, sc_metrics, tree_metrics, strategy_summary)

    print("\n流水线运行完成！核心产出位于 outputs/ 目录。")
    print("启动交互式策略看板：streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
