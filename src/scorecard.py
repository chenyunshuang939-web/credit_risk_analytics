"""可解释信贷评分卡模块：WOE/IV 分箱 + 逻辑回归标准评分卡 + KS/PSI 稳定性评估。

核心设计：
1. 缺失值单独成箱（MISSING），保留“无征信/无历史记录”本身的风险信号。
2. 仅在训练集上拟合分箱边界与 WOE 映射，严格避免测试集信息泄露。
3. 使用标准行业刻度将违约对数几率转换为评分卡分数（PDO=50，BaseScore=600，BaseOdds=1/15）。
4. 输出 Power BI 可直接读取的评分十分位监控表与分客群 PSI 稳定性表。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve


EPS = 1e-6


def calc_ks(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(np.abs(tpr - fpr)))


def calc_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """计算群体稳定性指标 PSI（<0.1 稳定，0.1-0.25 轻度漂移，>0.25 显著漂移）。"""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    exp_cnt, _ = np.histogram(expected, bins=edges)
    act_cnt, _ = np.histogram(actual, bins=edges)
    exp_pct = np.clip(exp_cnt / max(len(expected), 1), EPS, 1.0)
    act_pct = np.clip(act_cnt / max(len(actual), 1), EPS, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


@dataclass
class BinRule:
    feature: str
    is_numeric: bool
    edges: List[float]
    woe_map: Dict[str, float]
    iv: float
    bin_table: pd.DataFrame


class WOEScorecard:
    def __init__(
        self,
        max_bins: int = 5,
        min_iv: float = 0.02,
        max_corr: float = 0.85,
        pdo: float = 50.0,
        base_score: float = 600.0,
        base_odds: float = 1.0 / 15.0,
    ):
        self.max_bins = max_bins
        self.min_iv = min_iv
        self.max_corr = max_corr
        self.pdo = pdo
        self.base_score = base_score
        self.base_odds = base_odds
        self.factor = pdo / np.log(2.0)
        self.offset = base_score + self.factor * np.log(base_odds)
        self.rules: Dict[str, BinRule] = {}
        self.selected_features: List[str] = []
        self.model = LogisticRegression(C=0.5, max_iter=1000, random_state=42)
        self.iv_summary: pd.DataFrame = pd.DataFrame()
        self.scorecard_table: pd.DataFrame = pd.DataFrame()

    def _assign_bin(self, s: pd.Series, rule: BinRule) -> pd.Series:
        if rule.is_numeric:
            binned = pd.cut(s, bins=rule.edges, include_lowest=True).astype(object)
            binned = binned.where(s.notna(), "MISSING").astype(str)
            return binned
        vals = s.fillna("MISSING").astype(str)
        return vals.where(vals.isin(rule.woe_map), "OTHER")

    def _fit_single_feature(self, s: pd.Series, y: pd.Series, feat: str) -> BinRule:
        is_num = pd.api.types.is_numeric_dtype(s)
        edges: List[float] = []
        if is_num:
            non_null = s.dropna()
            q = np.linspace(0, 1, self.max_bins + 1)
            raw_edges = np.unique(np.quantile(non_null, q))
            if len(raw_edges) >= 3:
                edges = [-np.inf] + list(raw_edges[1:-1]) + [np.inf]
            else:
                # 零膨胀或极端偏态数值特征（如逾期金额、DPD>=30 次数）：按“<=最小值(通常为0) vs >最小值”切两箱，避免退化成高基数类别过拟合
                pivot = float(non_null.min()) if len(non_null) else 0.0
                if (non_null > pivot).any():
                    edges = [-np.inf, pivot, np.inf]
                else:
                    edges = [-np.inf, np.inf]
            bins = pd.cut(s, bins=edges, include_lowest=True).astype(object)
            bins = bins.where(s.notna(), "MISSING").astype(str)
        else:
            raw_cat = s.fillna("MISSING").astype(str)
            min_cnt = max(20, int(0.01 * len(s)))
            vc = raw_cat.value_counts()
            rare = vc[vc < min_cnt].index
            bins = raw_cat.where(~raw_cat.isin(rare), "OTHER")

        tmp = pd.DataFrame({"bin": bins, "y": y.values})
        agg = tmp.groupby("bin", as_index=False).agg(total=("y", "size"), bad=("y", "sum"))
        agg["good"] = agg["total"] - agg["bad"]
        # 拉普拉斯平滑 (+0.5)，防止小分箱出现 0 违约导致极端 WOE
        total_bad = float(agg["bad"].sum()) + 0.5 * len(agg)
        total_good = float(agg["good"].sum()) + 0.5 * len(agg)
        agg["bad_dist"] = (agg["bad"] + 0.5) / total_bad
        agg["good_dist"] = (agg["good"] + 0.5) / total_good
        agg["bad_rate"] = agg["bad"] / agg["total"]
        # WOE = ln(Good% / Bad%)，数值越大代表信用越好（风险越低）
        agg["woe"] = np.log(agg["good_dist"] / agg["bad_dist"])
        agg["iv_contrib"] = (agg["good_dist"] - agg["bad_dist"]) * agg["woe"]
        agg["feature"] = feat
        iv = float(agg["iv_contrib"].sum())
        woe_map = dict(zip(agg["bin"], agg["woe"]))
        return BinRule(feature=feat, is_numeric=is_num, edges=edges, woe_map=woe_map, iv=iv, bin_table=agg)

    def transform_woe(self, X: pd.DataFrame, features: List[str] | None = None) -> pd.DataFrame:
        feats = features if features is not None else self.selected_features
        out = pd.DataFrame(index=X.index)
        for f in feats:
            rule = self.rules[f]
            bins = self._assign_bin(X[f], rule)
            out[f] = bins.map(rule.woe_map).fillna(0.0).astype(float)
        return out

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series, candidate_features: List[str]) -> "WOEScorecard":
        iv_rows = []
        for f in candidate_features:
            if f not in X_train.columns:
                continue
            if X_train[f].nunique(dropna=True) <= 1:
                continue
            rule = self._fit_single_feature(X_train[f], y_train, f)
            self.rules[f] = rule
            iv_rows.append({"feature": f, "iv": rule.iv, "n_bins": len(rule.bin_table)})

        self.iv_summary = pd.DataFrame(iv_rows).sort_values("iv", ascending=False).reset_index(drop=True)
        strong = self.iv_summary.loc[self.iv_summary["iv"] >= self.min_iv, "feature"].tolist()
        if not strong:
            strong = self.iv_summary.head(8)["feature"].tolist()

        # 按 IV 从高到低贪心去共线性
        woe_all = self.transform_woe(X_train, strong)
        corr_matrix = woe_all.corr().abs()
        kept: List[str] = []
        for f in strong:
            if all(corr_matrix.loc[f, k] < self.max_corr for k in kept):
                kept.append(f)
        self.selected_features = kept

        X_woe = woe_all[self.selected_features]
        self.model.fit(X_woe, y_train)

        # 生成可落地评分卡刻度表
        # log(p / (1-p)) = b0 + sum(bi * woe_i)，Score = Offset - Factor * log(p/(1-p))
        b0 = float(self.model.intercept_[0])
        coefs = self.model.coef_[0]
        base_points = self.offset - self.factor * b0
        sc_rows = [
            {
                "feature": "BASE_SCORE",
                "bin": "ALL",
                "total": int(len(y_train)),
                "bad_rate": float(y_train.mean()),
                "woe": 0.0,
                "coef": b0,
                "points": round(base_points, 2),
                "iv": np.nan,
            }
        ]
        for f, coef in zip(self.selected_features, coefs):
            rule = self.rules[f]
            for _, r in rule.bin_table.iterrows():
                pts = -self.factor * float(coef) * float(r["woe"])
                sc_rows.append(
                    {
                        "feature": f,
                        "bin": r["bin"],
                        "total": int(r["total"]),
                        "bad_rate": float(r["bad_rate"]),
                        "woe": float(r["woe"]),
                        "coef": float(coef),
                        "points": round(pts, 2),
                        "iv": round(rule.iv, 4),
                    }
                )
        self.scorecard_table = pd.DataFrame(sc_rows)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        X_woe = self.transform_woe(X)
        return self.model.predict_proba(X_woe)[:, 1]

    def predict_score(self, X: pd.DataFrame) -> np.ndarray:
        p = np.clip(self.predict_proba(X), EPS, 1.0 - EPS)
        log_odds = np.log(p / (1.0 - p))
        return np.round(self.offset - self.factor * log_odds, 1)


def build_decile_table(y_true: np.ndarray, y_prob: np.ndarray, scores: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame({"y": y_true, "prob": y_prob, "score": scores})
    # 按违约概率从高到低分 10 组（Decile 1 = 最高风险，分数最低）
    df["decile"] = pd.qcut(df["prob"].rank(method="first", ascending=False), 10, labels=range(1, 11)).astype(int)
    tbl = (
        df.groupby("decile", as_index=False)
        .agg(
            applicants=("y", "size"),
            bad_cnt=("y", "sum"),
            min_score=("score", "min"),
            max_score=("score", "max"),
            avg_prob=("prob", "mean"),
        )
        .sort_values("decile")
    )
    tbl["bad_rate"] = tbl["bad_cnt"] / tbl["applicants"]
    overall_bad_rate = max(float(df["y"].mean()), EPS)
    total_bad = max(float(df["y"].sum()), 1.0)
    tbl["lift"] = tbl["bad_rate"] / overall_bad_rate
    tbl["cum_bad_capture"] = tbl["bad_cnt"].cumsum() / total_bad
    tbl["cum_population"] = tbl["applicants"].cumsum() / len(df)
    return tbl


def evaluate_scorecard_and_export(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    candidate_features: List[str],
    out_dir: Path,
) -> Tuple[WOEScorecard, dict, pd.DataFrame]:
    out_dir.mkdir(parents=True, exist_ok=True)
    sc = WOEScorecard().fit(train_df, train_df["target"], candidate_features)

    p_train = sc.predict_proba(train_df)
    p_test = sc.predict_proba(test_df)
    s_train = sc.predict_score(train_df)
    s_test = sc.predict_score(test_df)

    deciles = build_decile_table(test_df["target"].values, p_test, s_test)
    top10_lift = float(deciles.loc[deciles["decile"] == 1, "lift"].iloc[0])
    top20_capture = float(deciles.loc[deciles["decile"] == 2, "cum_bad_capture"].iloc[0])

    # 分客群 PSI 与 KS 稳定性检验
    stability_rows = [
        {
            "slice": "Overall (Train vs Test)",
            "n_samples": int(len(test_df)),
            "bad_rate": float(test_df["target"].mean()),
            "auc": float(roc_auc_score(test_df["target"], p_test)),
            "ks": calc_ks(test_df["target"].values, p_test),
            "psi_vs_train": calc_psi(s_train, s_test),
        }
    ]
    for col, label in [("name_contract_type", "合同类型"), ("has_inst_record", "是否有分期记录")]:
        if col not in test_df.columns:
            continue
        for val, grp in test_df.groupby(col):
            if grp["target"].nunique() < 2 or len(grp) < 50:
                continue
            p_g = sc.predict_proba(grp)
            s_g = sc.predict_score(grp)
            stability_rows.append(
                {
                    "slice": f"{label}={val}",
                    "n_samples": int(len(grp)),
                    "bad_rate": float(grp["target"].mean()),
                    "auc": float(roc_auc_score(grp["target"], p_g)),
                    "ks": calc_ks(grp["target"].values, p_g),
                    "psi_vs_train": calc_psi(s_train, s_g),
                }
            )
    stability_df = pd.DataFrame(stability_rows)

    sc.iv_summary.to_csv(out_dir / "feature_iv_summary.csv", index=False, encoding="utf-8-sig")
    sc.scorecard_table.to_csv(out_dir / "scorecard_points.csv", index=False, encoding="utf-8-sig")
    deciles.to_csv(out_dir / "pbi_scorecard_deciles.csv", index=False, encoding="utf-8-sig")
    stability_df.to_csv(out_dir / "stability_psi.csv", index=False, encoding="utf-8-sig")

    metrics = {
        "model": "WOE_Logistic_Scorecard",
        "selected_features_cnt": len(sc.selected_features),
        "train_auc": float(roc_auc_score(train_df["target"], p_train)),
        "test_auc": float(roc_auc_score(test_df["target"], p_test)),
        "test_ks": calc_ks(test_df["target"].values, p_test),
        "test_brier": float(brier_score_loss(test_df["target"], p_test)),
        "top10_lift": top10_lift,
        "top20_bad_capture": top20_capture,
        "train_test_psi": calc_psi(s_train, s_test),
    }

    pred_df = test_df[["sk_id_curr", "target", "amt_credit", "name_contract_type"]].copy()
    pred_df["pd_scorecard"] = p_test
    pred_df["score"] = s_test
    return sc, metrics, pred_df
