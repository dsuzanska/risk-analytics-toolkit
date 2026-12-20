"""Baseline risk model with metrics and explanations.

Explanations use permutation importance by default (no extra dependency).
If ``shap`` is installed, ``shap_values`` gives per-row explanations too.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import DatasetConfig


@dataclass
class ModelResult:
    pipeline: Pipeline
    auc: float
    gini: float
    brier: float
    importance: pd.DataFrame
    X_test: pd.DataFrame
    y_test: pd.Series
    scores: np.ndarray


def build_pipeline(cfg: DatasetConfig, df: pd.DataFrame) -> Pipeline:
    num = [c for c in cfg.numeric if c in df]
    cat = [c for c in cfg.categorical if c in df]
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), cat),
    ])
    return Pipeline([("pre", pre), ("model", LogisticRegression(max_iter=1000))])


def train_model(df: pd.DataFrame, cfg: DatasetConfig, random_state: int = 42) -> ModelResult:
    if not cfg.target:
        raise ValueError("Config has no target; modelling needs one")
    features = [c for c in cfg.feature_columns() if c in df]
    X = df[features]
    y = (df[cfg.target] == cfg.positive_label).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=random_state)
    pipe = build_pipeline(cfg, df).fit(X_train, y_train)
    scores = pipe.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, scores)
    perm = permutation_importance(pipe, X_test, y_test, scoring="roc_auc",
                                  n_repeats=5, random_state=random_state)
    importance = (pd.DataFrame({"feature": features, "importance": perm.importances_mean,
                                "std": perm.importances_std})
                  .sort_values("importance", ascending=False).reset_index(drop=True))
    return ModelResult(pipe, auc, 2 * auc - 1, brier_score_loss(y_test, scores),
                       importance, X_test, y_test, scores)


def shap_values(result: ModelResult, max_rows: int = 200):
    """Per-row SHAP values (optional: ``pip install shap``)."""
    try:
        import shap
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("Install the optional extra: pip install shap") from exc
    X = result.X_test.head(max_rows)
    pre = result.pipeline.named_steps["pre"]
    explainer = shap.LinearExplainer(result.pipeline.named_steps["model"], pre.transform(X))
    return explainer(pre.transform(X)), pre.get_feature_names_out()
