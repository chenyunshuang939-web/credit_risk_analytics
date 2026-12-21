"""树模型对照模块：LightGBM + SHAP（未安装 lightgbm 时自动降级为 sklearn HistGradientBoosting）。

用于与可解释的 WOE 逻辑回归评分卡在同一切分集上做 apples-to-apples 性能对比，
帮助面试时讲清“可解释性 vs 预测上限”的工业界取舍。
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import brier_score_loss, roc_auc_score

from src.scorecard import build_decile_table, calc_ks


def _encode_features(
    train_df: pd.DataFrame, test_df: pd.DataFrame, features: List[str]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    X_tr = train_df[features].copy()
    X_te = test_df[features].copy()
    for col in features:
        if not pd.api.types.is_numeric_dtype(X_tr[col]):
            cats = pd.Index(X_tr[col].fillna("MISSING").astype(str).unique())
            cat_map = {v: i for i, v in enumerate(cats)}
            X_tr[col] = X_tr[col].fillna("MISSING").astype(str).map(cat_map).fillna(-1).astype(float)
            X_te[col] = X_te[col].fillna("MISSING").astype(str).map(cat_map).fillna(-1).astype(float)
        else:
            X_tr[col] = pd.to_numeric(X_tr[col], errors="coerce")
            X_te[col] = pd.to_numeric(X_te[col], errors="coerce")
    return X_tr, X_te


def run_tree_benchmark(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    candidate_features: List[str],
    out_dir: Path,
) -> Tuple[dict, np.ndarray, pd.DataFrame]:
    out_dir.mkdir(parents=True, exist_ok=True)
    features = [f for f in candidate_features if f in train_df.columns]
    X_tr, X_te = _encode_features(train_df, test_df, features)
    y_tr = train_df["target"].values
    y_te = test_df["target"].values

    used_model_name = "LightGBM"
    imp_method = "SHAP"

    try:
        import lightgbm as lgb

        model = lgb.LGBMClassifier(
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=31,
            subsample_for_bin=50000,
            colsample_bytree=0.8,
            subsample=0.8,
            min_child_samples=50,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(X_tr, y_tr)
        p_tr = model.predict_proba(X_tr)[:, 1]
        p_te = model.predict_proba(X_te)[:, 1]

        try:
            import shap

            sample_n = min(2000, len(X_te))
            X_shap = X_te.sample(sample_n, random_state=42)
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(X_shap)
            if isinstance(sv, list):
                sv = sv[1]
            imp_vals = np.abs(sv).mean(axis=0)
        except Exception:
            imp_method = "LightGBM_Gain"
            imp_vals = model.booster_.feature_importance(importance_type="gain")
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier

        used_model_name = "HistGradientBoosting_Fallback"
        imp_method = "Permutation_AUC"
        model = HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=40,
            random_state=42,
        )
        model.fit(X_tr, y_tr)
        p_tr = model.predict_proba(X_tr)[:, 1]
        p_te = model.predict_proba(X_te)[:, 1]

        sample_n = min(1500, len(X_te))
        idx = np.random.default_rng(42).choice(len(X_te), size=sample_n, replace=False)
        perm = permutation_importance(
            model, X_te.iloc[idx], y_te[idx], scoring="roc_auc", n_repeats=3, random_state=42
        )
        imp_vals = perm.importances_mean

    deciles = build_decile_table(y_te, p_te, 1.0 - p_te)
    imp_df = (
        pd.DataFrame({"feature": features, "importance": imp_vals, "method": imp_method})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    imp_df.to_csv(out_dir / "feature_importance.csv", index=False, encoding="utf-8-sig")

    metrics = {
        "model": used_model_name,
        "selected_features_cnt": len(features),
        "train_auc": float(roc_auc_score(y_tr, p_tr)),
        "test_auc": float(roc_auc_score(y_te, p_te)),
        "test_ks": calc_ks(y_te, p_te),
        "test_brier": float(brier_score_loss(y_te, p_te)),
        "top10_lift": float(deciles.loc[deciles["decile"] == 1, "lift"].iloc[0]),
        "top20_bad_capture": float(deciles.loc[deciles["decile"] == 2, "cum_bad_capture"].iloc[0]),
        "train_test_psi": np.nan,
    }
    return metrics, p_te, imp_df
