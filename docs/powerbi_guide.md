# Power BI Desktop 接入与三页看板搭建指南

运行 `python run_all.py` 后，`outputs/` 目录会自动生成 4 张可直接导入 Power BI 的汇总表（均已完成口径对账）：
- `outputs/pbi_risk_attribution.csv`：多维度违约率归因表
- `outputs/pbi_scorecard_deciles.csv`：评分卡十分位风险排序与累计坏账捕获表
- `outputs/pbi_strategy_curve.csv`：审批 Cutoff 策略收益权衡曲线表
- `outputs/pbi_decision_tiers.csv`：三级审批分层汇总表

## 页 1：风险归因总览
- 数据源：`pbi_risk_attribution`
- 切片器：`dimension`（单选，如“历史分期逾期情况”“外部征信负债率”“月供收入比(DTI)”）
- 视觉对象：
  - 簇状柱形图：X 轴 `segment`，Y 轴 `bad_rate`（设为百分比），加整体违约率恒定线。
  - 表格：`segment`、`applicants`、`share`、`bad_rate`、`risk_lift`、`chi2_p_value`。

## 页 2：评分卡效果监控
- 数据源：`pbi_scorecard_deciles`
- 折线和簇状柱形图：
  - 共享轴：`decile`（1 = 最高风险，10 = 最低风险）
  - 列值：`bad_rate`（分段违约率）
  - 行值：`cum_bad_capture`（累计坏账捕获率）
- 核心 DAX 度量值（表名 `pbi_scorecard_deciles`）：
```dax
Total Applicants = SUM(pbi_scorecard_deciles[applicants])
Total Defaults = SUM(pbi_scorecard_deciles[bad_cnt])
Overall Bad Rate = DIVIDE([Total Defaults], [Total Applicants])
Top10pct Bad Capture = CALCULATE(MAX(pbi_scorecard_deciles[cum_bad_capture]), pbi_scorecard_deciles[decile] = 1)
```

## 页 3：审批策略与收益权衡
- 数据源：`pbi_strategy_curve` 与 `pbi_decision_tiers`
- 折线图：X 轴 `cutoff_score`，Y 轴 `net_profit`，次坐标轴 `approval_rate` 与 `approved_bad_rate`。
- 堆积条形图：基于 `pbi_decision_tiers`，展示自动拒绝 / 人工复核 / 自动通过三层客群占比与违约率对比。
