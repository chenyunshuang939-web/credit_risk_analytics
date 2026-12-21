"""多表个人信贷风控与审批策略模拟器（Streamlit 交互看板）。

启动方式：
    streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.strategy_sim import simulate_cutoff_curve

OUT_DIR = ROOT / "outputs"

st.set_page_config(page_title="个人信贷风控与审批策略看板", layout="wide")
st.title("个人信贷多表风控建模与审批策略模拟器")
st.caption("数据架构：PostgreSQL 4表宽表聚合 + WOE/IV 逻辑回归评分卡 + 树模型对照 + 策略 ROI 测算")

if not (OUT_DIR / "run_manifest.json").exists():
    st.error("未检测到运行产出 `outputs/run_manifest.json`，请先运行 `python run_all.py`。")
    st.stop()

manifest = json.loads((OUT_DIR / "run_manifest.json").read_text(encoding="utf-8"))
attr_df = pd.read_csv(OUT_DIR / "pbi_risk_attribution.csv")
decile_df = pd.read_csv(OUT_DIR / "pbi_scorecard_deciles.csv")
comp_df = pd.read_csv(OUT_DIR / "model_comparison.csv")
psi_df = pd.read_csv(OUT_DIR / "stability_psi.csv")
iv_df = pd.read_csv(OUT_DIR / "feature_iv_summary.csv")
pred_df = pd.read_csv(OUT_DIR / "test_predictions.csv")

eda = manifest["eda"]
sc_m = manifest["models"][0]

# 顶部核心 KPI
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("样本申请总数", f"{eda['total_applicants']:,}")
c2.metric("整体违约率", f"{eda['overall_default_rate']:.2%}")
c3.metric("评分卡 Test AUC", f"{sc_m['test_auc']:.4f}")
c4.metric("评分卡 Test KS", f"{sc_m['test_ks']:.4f}")
c5.metric("Top 10% 风险 Lift", f"{sc_m['top10_lift']:.2f}x")

tab1, tab2, tab3 = st.tabs(["1. 风险归因总览", "2. 评分卡与模型监控", "3. 审批策略 ROI 模拟器"])

with tab1:
    st.subheader("多维度违约率归因（含 95% Wilson 置信区间与卡方检验）")
    dims = attr_df["dimension"].unique().tolist()
    selected_dim = st.selectbox("选择风险分析维度", dims, index=0)
    sub = attr_df[attr_df["dimension"] == selected_dim].sort_values("bad_rate", ascending=False)

    p_val = sub["chi2_p_value"].iloc[0]
    st.info(f"当前维度：**{selected_dim}** | 卡方独立性检验 p 值：`{p_val:.4e}`（p < 0.05 说明组间违约率差异统计显著）")

    col_a, col_b = st.columns([3, 2])
    with col_a:
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=sub["segment"],
                y=sub["bad_rate"] * 100,
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=(sub["bad_rate_ci_high"] - sub["bad_rate"]) * 100,
                    arrayminus=(sub["bad_rate"] - sub["bad_rate_ci_low"]) * 100,
                ),
                marker_color="#1f6f78",
                name="违约率 (%)",
            )
        )
        fig.add_hline(
            y=eda["overall_default_rate"] * 100,
            line_dash="dash",
            line_color="#d97742",
            annotation_text="整体均值",
        )
        fig.update_layout(yaxis_title="违约率 (%)", xaxis_title=selected_dim, height=400)
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        show_cols = ["segment", "applicants", "share", "bad_rate", "risk_lift"]
        st.dataframe(
            sub[show_cols].style.format(
                {"applicants": "{:,}", "share": "{:.1%}", "bad_rate": "{:.2%}", "risk_lift": "{:.2f}x"}
            ),
            use_container_width=True,
            height=400,
        )

with tab2:
    st.subheader("模型性能对照（可解释评分卡 vs 树模型）")
    st.dataframe(comp_df, use_container_width=True)

    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("**评分卡测试集十分位风险排序（Decile 1 = 最高风险）**")
        fig_dec = go.Figure()
        fig_dec.add_trace(go.Bar(x=decile_df["decile"], y=decile_df["bad_rate"] * 100, name="分段违约率 (%)", marker_color="#2a7b88"))
        fig_dec.add_trace(
            go.Scatter(
                x=decile_df["decile"],
                y=decile_df["cum_bad_capture"] * 100,
                name="累计坏账捕获率 (%)",
                yaxis="y2",
                mode="lines+markers",
                line=dict(color="#d97742", width=2.5),
            )
        )
        fig_dec.update_layout(
            xaxis_title="风险十分位（1=分数最低）",
            yaxis=dict(title="分段违约率 (%)"),
            yaxis2=dict(title="累计坏账捕获率 (%)", overlaying="y", side="right"),
            height=380,
        )
        st.plotly_chart(fig_dec, use_container_width=True)

    with col_r:
        st.markdown("**Top 12 高区分度特征（IV 值）**")
        fig_iv = px.bar(
            iv_df.head(12).iloc[::-1],
            x="iv",
            y="feature",
            orientation="h",
            color_discrete_sequence=["#1f6f78"],
        )
        fig_iv.update_layout(xaxis_title="Information Value (IV)", yaxis_title="", height=380)
        st.plotly_chart(fig_iv, use_container_width=True)

    st.markdown("**分客群稳定性校验（PSI < 0.1 稳定）**")
    st.dataframe(
        psi_df.style.format({"bad_rate": "{:.2%}", "auc": "{:.4f}", "ks": "{:.4f}", "psi_vs_train": "{:.4f}"}),
        use_container_width=True,
    )

with tab3:
    st.subheader("审批策略 Cutoff 与净收益实时模拟器")
    st.markdown("拖动下方业务假设与分数阈值，实时权衡 **放款通过率、通过后违约率与预期净收益**：")

    s1, s2, s3, s4 = st.columns(4)
    yield_rate = s1.slider("年化利息收益率 (%)", 6.0, 24.0, 14.0, 1.0) / 100.0
    lgd_rate = s2.slider("违约损失率 LGD (%)", 30.0, 90.0, 65.0, 5.0) / 100.0
    op_cost = s3.slider("单笔运营/审核成本", 0, 3000, 500, 100)

    sim_curve = simulate_cutoff_curve(pred_df, interest_yield=yield_rate, lgd=lgd_rate, op_cost_per_loan=float(op_cost))
    opt_row = sim_curve.loc[sim_curve["net_profit"].idxmax()]
    min_c, max_c = int(sim_curve["cutoff_score"].min()), int(sim_curve["cutoff_score"].max())
    chosen_cutoff = s4.slider("审批通过分数线 (Cutoff)", min_c, max_c, int(opt_row["cutoff_score"]), 10)

    cur_row = sim_curve.iloc[(sim_curve["cutoff_score"] - chosen_cutoff).abs().argsort()[:1]].iloc[0]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("预计通过率", f"{cur_row['approval_rate']:.2%}")
    k2.metric("通过客群违约率", f"{cur_row['approved_bad_rate']:.2%}", f"{(cur_row['approved_bad_rate'] - pred_df['target'].mean())*100:+.2f} pp")
    k3.metric("坏账拦截率", f"{cur_row['bad_capture_rate']:.2%}")
    k4.metric("测试集预期净收益", f"{cur_row['net_profit']:,.0f}", f"最优切点: {int(opt_row['cutoff_score'])}分")

    fig_sim = go.Figure()
    fig_sim.add_trace(
        go.Scatter(
            x=sim_curve["cutoff_score"],
            y=sim_curve["net_profit"] / 1e6,
            name="预期净收益 (百万)",
            line=dict(color="#1f6f78", width=3),
        )
    )
    fig_sim.add_trace(
        go.Scatter(
            x=sim_curve["cutoff_score"],
            y=sim_curve["approval_rate"] * 100,
            name="通过率 (%)",
            yaxis="y2",
            line=dict(color="#3b82f6", dash="dash"),
        )
    )
    fig_sim.add_trace(
        go.Scatter(
            x=sim_curve["cutoff_score"],
            y=sim_curve["approved_bad_rate"] * 100,
            name="通过客群违约率 (%)",
            yaxis="y2",
            line=dict(color="#d97742", dash="dot"),
        )
    )
    fig_sim.add_vline(x=chosen_cutoff, line_color="#9e2a2b", line_dash="dash", annotation_text=f"当前切点 {chosen_cutoff}")
    fig_sim.update_layout(
        xaxis_title="评分卡切点 Cutoff（Score >= Cutoff 通过）",
        yaxis=dict(title="预期净收益 (百万)"),
        yaxis2=dict(title="比率 (%)", overlaying="y", side="right"),
        height=430,
    )
    st.plotly_chart(fig_sim, use_container_width=True)
