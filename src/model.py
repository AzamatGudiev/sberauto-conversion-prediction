"""
Model training, evaluation and persistence for СберАвтоподписка conversion model.
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Any

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score
from sklearn.dummy import DummyClassifier
import lightgbm as lgb

MODEL_PATH = Path(__file__).parent.parent / "models" / "model.pkl"
MODEL_PATH.parent.mkdir(exist_ok=True)


# ── Baseline ──────────────────────────────────────────────────────────────────
def baseline_roc_auc(X: pd.DataFrame, y: pd.Series) -> float:
    clf = DummyClassifier(strategy="stratified", random_state=42)
    scores = cross_val_score(clf, X, y, cv=5, scoring="roc_auc")
    return float(scores.mean())


# ── LightGBM model ────────────────────────────────────────────────────────────
def train(df: pd.DataFrame) -> tuple[Any, float]:
    """
    Train LightGBM on `df` (must have 'target' column).
    Returns (fitted model, mean CV ROC-AUC).
    """
    from src.features import get_feature_columns

    feat_cols = get_feature_columns(df)
    X = df[feat_cols]
    y = df["target"]

    # Identify categorical columns for LightGBM
    cat_cols = [c for c in feat_cols if hasattr(X[c], "cat")]

    params = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "max_depth": -1,
        "min_child_samples": 50,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "lambda_l1": 0.1,
        "lambda_l2": 0.1,
        "n_estimators": 500,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }

    clf = lgb.LGBMClassifier(**params)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(clf, X, y,
                              cv=cv, scoring="roc_auc",
                              fit_params={"categorical_feature": cat_cols})
    cv_auc = float(scores.mean())
    print(f"CV ROC-AUC: {cv_auc:.4f} ± {scores.std():.4f}")

    # Final fit on all data
    clf.fit(X, y, categorical_feature=cat_cols)
    return clf, cv_auc


def save_model(model: Any, feature_cols: list[str]) -> None:
    joblib.dump({"model": model, "features": feature_cols}, MODEL_PATH)
    print(f"Model saved → {MODEL_PATH}")


def load_model() -> tuple[Any, list[str]]:
    obj = joblib.load(MODEL_PATH)
    return obj["model"], obj["features"]


def predict_proba(model: Any, feature_cols: list[str],
                  session_data: dict) -> float:
    """
    Single-session prediction.
    `session_data` is a dict matching ga_sessions columns + hit aggregates.
    Returns probability [0, 1] of target action.
    """
    row = pd.DataFrame([session_data])

    # Apply same categorical dtype
    for col in ["utm_source", "utm_medium", "device_category",
                "device_browser", "geo_city"]:
        if col in row.columns:
            row[col] = row[col].astype("category")

    # Ensure all feature columns present
    for col in feature_cols:
        if col not in row.columns:
            row[col] = np.nan

    X = row[feature_cols]
    prob = model.predict_proba(X)[0][1]
    return float(prob)
