"""多表数据库导入与 SQL 宽表构建流水线。

支持两种执行引擎：
- postgresql（默认，正式分析推荐）：使用 PostgreSQL 原生 COPY 批量高速导入千万级流水表，
  然后依次执行 sql/01~04 分析脚本构建 mart_credit_features 宽表。
- duckdb（零配置快速验证备选）：复用完全相同的 4 份标准 SQL，适合无库快速测试或演示。
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List

import pandas as pd

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None


REQUIRED_FILES = {
    "raw_application_train": "application_train.csv",
    "raw_bureau": "bureau.csv",
    "raw_previous_application": "previous_application.csv",
    "raw_installments_payments": "installments_payments.csv",
}

# 显式声明核心字段类型，其余非核心列在 PostgreSQL 中统一以 TEXT 导入以保证兼容真实 Kaggle 全列 CSV
NUMERIC_COLS = {
    "target",
    "cnt_children",
    "amt_income_total",
    "amt_credit",
    "amt_annuity",
    "amt_goods_price",
    "days_birth",
    "days_employed",
    "ext_source_1",
    "ext_source_2",
    "ext_source_3",
    "amt_req_credit_bureau_year",
    "days_credit",
    "credit_day_overdue",
    "amt_credit_max_overdue",
    "amt_credit_sum",
    "amt_credit_sum_debt",
    "amt_credit_sum_overdue",
    "amt_application",
    "days_decision",
    "num_instalment_version",
    "num_instalment_number",
    "days_instalment",
    "days_entry_payment",
    "amt_instalment",
    "amt_payment",
}

INT_ID_COLS = {"sk_id_curr", "sk_id_prev", "sk_id_bureau"}


def _infer_pg_type(col_lower: str) -> str:
    if col_lower in INT_ID_COLS:
        return "BIGINT"
    if col_lower in NUMERIC_COLS:
        return "DOUBLE PRECISION"
    return "TEXT"


def _check_input_files(data_dir: Path) -> Dict[str, Path]:
    paths: Dict[str, Path] = {}
    missing: List[str] = []
    for table_name, filename in REQUIRED_FILES.items():
        fpath = data_dir / filename
        if not fpath.exists():
            missing.append(str(fpath))
        paths[table_name] = fpath
    if missing:
        raise FileNotFoundError(
            "缺少原始数据文件，请先从 Kaggle 下载 Home Credit Default Risk 并放入目录：\n"
            + "\n".join(f"  - {m}" for m in missing)
            + "\n或运行 `python scripts/generate_sample_data.py` 生成模拟样本测试流水线。"
        )
    return paths


def _run_postgresql(root: Path, paths: Dict[str, Path], out_dir: Path) -> pd.DataFrame:
    import psycopg2

    if load_dotenv is not None:
        load_dotenv(root / ".env")

    conn = psycopg2.connect(
        host=os.getenv("PG_HOST", "localhost"),
        port=int(os.getenv("PG_PORT", "5432")),
        dbname=os.getenv("PG_DATABASE", "credit_risk"),
        user=os.getenv("PG_USER", "postgres"),
        password=os.getenv("PG_PASSWORD", ""),
    )
    conn.autocommit = False

    try:
        with conn.cursor() as cur:
            for table_name, csv_path in paths.items():
                headers = list(pd.read_csv(csv_path, nrows=0).columns)
                cols_lower = [c.strip().lower() for c in headers]
                col_defs = ", ".join(f'"{c}" {_infer_pg_type(c)}' for c in cols_lower)
                cur.execute(f"DROP TABLE IF EXISTS {table_name};")
                cur.execute(f"CREATE TABLE {table_name} ({col_defs});")
                # 使用 PostgreSQL 原生 COPY 高速导入（支持千万级流水表）
                with csv_path.open("r", encoding="utf-8") as f:
                    cur.copy_expert(
                        f"COPY {table_name} FROM STDIN WITH (FORMAT CSV, HEADER TRUE, NULL '')",
                        f,
                    )
                if "sk_id_curr" in cols_lower:
                    cur.execute(f"CREATE INDEX idx_{table_name}_sk_id_curr ON {table_name} (sk_id_curr);")
                conn.commit()
                print(f"[PostgreSQL] 已导入表 {table_name} <- {csv_path.name}")

            for sql_file in sorted((root / "sql").glob("*.sql")):
                sql_text = sql_file.read_text(encoding="utf-8")
                cur.execute(sql_text)
                conn.commit()
                print(f"[PostgreSQL] 已执行 SQL: {sql_file.name}")

            # 宽表行数与主键唯一性对账
            recon = _reconcile_sql(cur)
            (out_dir / "sql_reconciliation.json").write_text(
                json.dumps(recon, ensure_ascii=False, indent=2), encoding="utf-8"
            )

            cur.execute("SELECT * FROM mart_credit_features ORDER BY sk_id_curr;")
            col_names = [desc[0] for desc in cur.description]
            rows = cur.fetchall()
            df = pd.DataFrame(rows, columns=col_names)
    finally:
        conn.close()

    return df


def _run_duckdb(root: Path, paths: Dict[str, Path], out_dir: Path) -> pd.DataFrame:
    import duckdb

    db_path = out_dir / "credit_risk.duckdb"
    con = duckdb.connect(str(db_path))
    try:
        for table_name, csv_path in paths.items():
            headers = list(pd.read_csv(csv_path, nrows=0).columns)
            select_exprs = ", ".join(
                f'"{h}" AS "{h.strip().lower()}"' for h in headers
            )
            csv_str = str(csv_path).replace("\\", "/")
            con.execute(f"DROP TABLE IF EXISTS {table_name};")
            con.execute(
                f"CREATE TABLE {table_name} AS SELECT {select_exprs} FROM read_csv_auto('{csv_str}', header=true);"
            )
            print(f"[DuckDB] 已导入表 {table_name} <- {csv_path.name}")

        for sql_file in sorted((root / "sql").glob("*.sql")):
            sql_text = sql_file.read_text(encoding="utf-8")
            con.execute(sql_text)
            print(f"[DuckDB] 已执行 SQL: {sql_file.name}")

        recon = _reconcile_sql(con)
        (out_dir / "sql_reconciliation.json").write_text(
            json.dumps(recon, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        df = con.execute("SELECT * FROM mart_credit_features ORDER BY sk_id_curr;").df()
    finally:
        con.close()

    return df


def _reconcile_sql(cursor_or_con) -> dict:
    """校验多表 JOIN 后是否存在行数膨胀、主键重复或目标标签总和偏差。"""
    def fetch_one(query: str):
        res = cursor_or_con.execute(query)
        return res.fetchone() if res is not None else cursor_or_con.fetchone()

    raw_rows, raw_distinct, raw_target_sum = fetch_one(
        "SELECT COUNT(*), COUNT(DISTINCT sk_id_curr), SUM(target) FROM raw_application_train;"
    )
    mart_rows, mart_distinct, mart_target_sum = fetch_one(
        "SELECT COUNT(*), COUNT(DISTINCT sk_id_curr), SUM(target) FROM mart_credit_features;"
    )
    recon = {
        "raw_application_rows": int(raw_rows),
        "raw_distinct_customers": int(raw_distinct),
        "mart_rows": int(mart_rows),
        "mart_distinct_customers": int(mart_distinct),
        "raw_target_sum": int(raw_target_sum),
        "mart_target_sum": int(mart_target_sum),
        "row_count_match": int(raw_rows) == int(mart_rows),
        "primary_key_unique": int(mart_rows) == int(mart_distinct),
        "target_sum_match": int(raw_target_sum) == int(mart_target_sum),
    }
    if not (recon["row_count_match"] and recon["primary_key_unique"] and recon["target_sum_match"]):
        raise AssertionError(f"SQL 多表关联对账失败（可能存在 Join 膨胀）: {recon}")
    return recon


def _infer_mysql_type(col_lower: str) -> str:
    if col_lower in INT_ID_COLS:
        return "BIGINT"
    if col_lower in NUMERIC_COLS:
        return "DOUBLE"
    return "VARCHAR(255)"


def _split_sql_statements(sql_text: str) -> List[str]:
    cleaned_lines = [line for line in sql_text.splitlines() if not line.strip().startswith("--")]
    cleaned = "\n".join(cleaned_lines)
    return [stmt.strip() for stmt in cleaned.split(";") if stmt.strip()]


def _run_mysql(root: Path, paths: Dict[str, Path], out_dir: Path) -> pd.DataFrame:
    import pymysql

    if load_dotenv is not None:
        load_dotenv(root / ".env")

    conn = pymysql.connect(
        host=os.getenv("MYSQL_HOST", "localhost"),
        port=int(os.getenv("MYSQL_PORT", "3306")),
        database=os.getenv("MYSQL_DATABASE", "credit_risk"),
        user=os.getenv("MYSQL_USER", "root"),
        password=os.getenv("MYSQL_PASSWORD", ""),
        charset="utf8mb4",
        local_infile=True,
        autocommit=False,
    )

    try:
        with conn.cursor() as cur:
            # 尝试在会话级允许大表导入与聚合
            for table_name, csv_path in paths.items():
                headers = list(pd.read_csv(csv_path, nrows=0).columns)
                cols_lower = [c.strip().lower() for c in headers]
                col_defs = ", ".join(f"`{c}` {_infer_mysql_type(c)}" for c in cols_lower)
                cur.execute(f"DROP TABLE IF EXISTS `{table_name}`;")
                cur.execute(f"CREATE TABLE `{table_name}` ({col_defs}) ENGINE=InnoDB;")

                csv_posix = str(csv_path.resolve()).replace("\\", "/")
                var_list = ", ".join(f"@v{i}" for i in range(len(cols_lower)))
                set_clauses = ", ".join(
                    f"`{c}` = NULLIF(TRIM(TRAILING '\\r' FROM @v{i}), '')"
                    for i, c in enumerate(cols_lower)
                )
                load_sql = (
                    f"LOAD DATA LOCAL INFILE '{csv_posix}' "
                    f"INTO TABLE `{table_name}` "
                    f"FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '\"' "
                    f"LINES TERMINATED BY '\\n' IGNORE 1 LINES "
                    f"({var_list}) SET {set_clauses};"
                )
                try:
                    cur.execute(load_sql)
                    conn.commit()
                    print(f"[MySQL] 已通过 LOAD DATA 高速导入 {table_name} <- {csv_path.name}")
                except Exception as exc:
                    conn.rollback()
                    print(
                        f"[MySQL] LOAD DATA 未开启（{exc}），自动切换分批导入（如需提速可在 MySQL 执行 SET GLOBAL local_infile = 1;）..."
                    )
                    placeholders = ", ".join(["%s"] * len(cols_lower))
                    col_list_sql = ", ".join(f"`{c}`" for c in cols_lower)
                    insert_sql = f"INSERT INTO `{table_name}` ({col_list_sql}) VALUES ({placeholders})"
                    total_inserted = 0
                    for chunk in pd.read_csv(csv_path, chunksize=50000, low_memory=False):
                        chunk.columns = cols_lower
                        chunk = chunk.where(pd.notna(chunk), None)
                        cur.executemany(insert_sql, chunk.itertuples(index=False, name=None))
                        conn.commit()
                        total_inserted += len(chunk)
                    print(f"[MySQL] 已分批导入 {table_name} ({total_inserted:,} 行)")

                if "sk_id_curr" in cols_lower:
                    cur.execute(f"CREATE INDEX idx_{table_name}_sk ON `{table_name}` (`sk_id_curr`);")
                    conn.commit()

            for sql_file in sorted((root / "sql").glob("*.sql")):
                sql_text = sql_file.read_text(encoding="utf-8")
                for stmt in _split_sql_statements(sql_text):
                    cur.execute(stmt)
                conn.commit()
                print(f"[MySQL] 已执行 SQL: {sql_file.name}")

            recon = _reconcile_sql(cur)
            (out_dir / "sql_reconciliation.json").write_text(
                json.dumps(recon, ensure_ascii=False, indent=2), encoding="utf-8"
            )

            cur.execute("SELECT * FROM mart_credit_features ORDER BY sk_id_curr;")
            col_names = [desc[0] for desc in cur.description]
            rows = cur.fetchall()
            df = pd.DataFrame(rows, columns=col_names)
    finally:
        conn.close()

    return df


def _run_sqlite(root: Path, paths: Dict[str, Path], out_dir: Path) -> pd.DataFrame:
    """零外部依赖的 SQLite 执行路径，仅用于单元测试或无 PostgreSQL/DuckDB 时的快速校验。"""
    import sqlite3

    db_path = out_dir / "credit_risk_test.sqlite"
    con = sqlite3.connect(str(db_path))
    try:
        for table_name, csv_path in paths.items():
            df_raw = pd.read_csv(csv_path)
            df_raw.columns = [c.strip().lower() for c in df_raw.columns]
            df_raw.to_sql(table_name, con, if_exists="replace", index=False)
            if "sk_id_curr" in df_raw.columns:
                con.execute(f"CREATE INDEX IF NOT EXISTS idx_{table_name}_sk ON {table_name} (sk_id_curr);")
            print(f"[SQLite] 已导入表 {table_name} <- {csv_path.name}")

        for sql_file in sorted((root / "sql").glob("*.sql")):
            sql_text = sql_file.read_text(encoding="utf-8")
            con.executescript(sql_text)
            print(f"[SQLite] 已执行 SQL: {sql_file.name}")

        recon = _reconcile_sql(con.cursor())
        (out_dir / "sql_reconciliation.json").write_text(
            json.dumps(recon, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        df = pd.read_sql_query("SELECT * FROM mart_credit_features ORDER BY sk_id_curr;", con)
    finally:
        con.close()

    return df


def build_feature_mart(root: Path, data_dir: Path, engine: str = "postgresql") -> pd.DataFrame:
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = _check_input_files(data_dir)

    engine_lower = engine.lower().strip()
    if engine_lower == "mysql":
        df = _run_mysql(root, paths, out_dir)
    elif engine_lower == "postgresql":
        df = _run_postgresql(root, paths, out_dir)
    elif engine_lower == "duckdb":
        df = _run_duckdb(root, paths, out_dir)
    elif engine_lower == "sqlite":
        df = _run_sqlite(root, paths, out_dir)
    else:
        raise ValueError(f"不支持的数据库引擎: {engine}（支持 mysql / postgresql / duckdb / sqlite）")

    # 优先保存 parquet（体积小、类型准），缺少 pyarrow 时降级为 csv
    try:
        df.to_parquet(out_dir / "feature_mart.parquet", index=False)
    except Exception:
        df.to_csv(out_dir / "feature_mart.csv", index=False, encoding="utf-8-sig")

    return df
