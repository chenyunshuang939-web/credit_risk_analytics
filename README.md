# 多表个人信贷风控建模与审批策略分析

面向数据分析 / 风控策略 / 金融数据分析求职的端到端实战项目：**PostgreSQL 多表复杂 SQL 宽表构建 + 统计学风险归因 + WOE/IV 逻辑回归评分卡 + LightGBM 对照 + 审批 Cutoff 收益权衡测算 + Streamlit/Power BI 交互看板**。

---

## 1. 数据准备（Kaggle Home Credit Default Risk）

1. 前往 Kaggle 下载官方公开数据集：<https://www.kaggle.com/competitions/home-credit-default-risk/data>
2. 解压后，将以下 **4 张核心表** 放入 `data/raw/` 目录：
   - `application_train.csv`（申请主表，30.7 万行）
   - `bureau.csv`（外部征信记录，171 万行）
   - `previous_application.csv`（历史申请记录，167 万行）
   - `installments_payments.csv`（分期还款流水，1,360 万行）

> 尚未下载大文件前，可先运行 `python scripts/generate_sample_data.py` 生成同构模拟样本，用于验证环境与跑通全流程；**写入简历的数字必须使用真实 Kaggle 数据运行产出**。

---

## 2. 环境安装与 PostgreSQL 配置

### 安装依赖
```bash
pip install -r requirements.txt
```

### 配置本地 PostgreSQL
1. 在 pgAdmin 或 psql 中创建一个空数据库（例如 `credit_risk`）：
   ```sql
   CREATE DATABASE credit_risk;
   ```
2. 将根目录 `.env.example` 复制为 `.env`，填入你的本机 PostgreSQL 连接信息（`.env` 已在 `.gitignore` 中忽略，不会泄露密码）：
   ```ini
   PG_HOST=localhost
   PG_PORT=5432
   PG_DATABASE=credit_risk
   PG_USER=postgres
   PG_PASSWORD=你的本机密码
   DB_ENGINE=postgresql
   ```

---

## 3. 一键运行流水线与交互看板

### 正式运行（PostgreSQL + 真实 Kaggle 数据）
```bash
python run_all.py --engine postgresql --data-dir data/raw
```

### 本地无库快速演示（模拟样本 + SQLite）
```bash
python scripts/generate_sample_data.py
python run_all.py --engine sqlite --data-dir data/sample
```

### 启动 Streamlit 交互式审批策略模拟器
```bash
streamlit run dashboard/app.py
```

### 运行单元测试（防 Join 膨胀、DPD/异常值口径、评分卡单调性校验）
```bash
python -m unittest discover -s tests -v
```

---

## 4. 项目结构与核心产出

- `sql/01_bureau_agg.sql` ~ `04_feature_mart.sql`：PostgreSQL 多表聚合与窗口函数特征宽表（采用原生 `COPY` 导入千万级流水，并内置主键唯一性与目标标签总和对账）。
- `src/eda_attribution.py`：多维度违约率归因、95% Wilson 置信区间与卡方独立性检验。
- `src/scorecard.py`：缺失值单独成箱的 WOE/IV 分箱、去共线性筛选、逻辑回归标准评分卡（PDO=50, Base=600）、十分位 Lift 与分客群 PSI 稳定性校验。
- `src/lgbm_benchmark.py`：LightGBM + SHAP 性能上限对照（未安装 LightGBM 时自动降级为 sklearn HistGradientBoosting）。
- `src/strategy_sim.py`：审批 Cutoff 通过率/坏账率/净收益测算、三级审批分层与 LGD 敏感性分析。
- `dashboard/app.py`：3 页交互式 Streamlit 策略看板（支持实时拖动收益率、LGD 与 Cutoff 滑块）。
- `docs/powerbi_guide.md`：Power BI Desktop 接入 `outputs/pbi_*.csv` 的三页搭建与 DAX 指南。
