"""Risk models: an interpretable baseline and a challenger, with metrics and explanations.

- ``logistic_regression``: the baseline a bank can explain line by line.
- ``gradient_boosting``: a challenger that can catch non-linear effects.

Both are trained on the same split, so the comparison is fair. Explanations
use SHAP if it is installed and fall back to permutation importance.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import DatasetConfig

MODEL_NAMES = {
    "logistic_regression": "Logistic regression",
    "gradient_boosting": "Gradient boosting",
}


@dataclass
class ModelResult:
    name: str
    pipeline: Pipeline
    auc: float
    gini: float
    ks: float
    brier: float
    importance: pd.DataFrame
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_test: pd.Series
    scores: np.ndarray
    train_scores: np.ndarray
    importance_method: str = "permutation"

    @property
    def label(self) -> str:
        return MODEL_NAMES.get(self.name, self.name)


def _estimator(kind: str, random_state: int):
    if kind == "logistic_regression":
        return LogisticRegression(max_iter=1000)
    if kind == "gradient_boosting":
        return GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                          subsample=0.8, random_state=random_state)
    raise ValueError(f"Unknown model {kind!r}; choose from {sorted(MODEL_NAMES)}")


def build_pipeline(cfg: DatasetConfig, df: pd.DataFrame, kind: str = "logistic_regression",
                   random_state: int = 42) -> Pipeline:
    num = [c for c in cfg.numeric if c in df]
    cat = [c for c in cfg.categorical if c in df]
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore", sparse_output=False)), cat),
    ])
    return Pipeline([("pre", pre), ("model", _estimator(kind, random_state))])


def split(df: pd.DataFrame, cfg: DatasetConfig, random_state: int = 42):
    if not cfg.target:
        raise ValueError("Config has no target; modelling needs one")
    features = [c for c in cfg.feature_columns() if c in df]
    y = (df[cfg.target] == cfg.positive_label).astype(int)
    return train_test_split(df[features], y, test_size=0.3, stratify=y, random_state=random_state)


def ks_statistic(y_true, scores) -> float:
    """Kolmogorov-Smirnov: max distance between score distributions of goods and bads."""
    fpr, tpr, _ = roc_curve(y_true, scores)
    return float(np.max(tpr - fpr))


def train_model(df: pd.DataFrame, cfg: DatasetConfig, kind: str = "logistic_regression",
                random_state: int = 42, explain: bool = True) -> ModelResult:
    X_train, X_test, y_train, y_test = split(df, cfg, random_state)
    pipe = build_pipeline(cfg, df, kind, random_state).fit(X_train, y_train)
    scores = pipe.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, scores)
    result = ModelResult(kind, pipe, auc, 2 * auc - 1, ks_statistic(y_test, scores),
                         brier_score_loss(y_test, scores), pd.DataFrame(),
                         X_train, X_test, y_test, scores, pipe.predict_proba(X_train)[:, 1])
    if explain:
        result.importance, result.importance_method = explain_model(result, random_state)
    return result


def train_models(df: pd.DataFrame, cfg: DatasetConfig, kinds=tuple(MODEL_NAMES),
                 random_state: int = 42) -> dict[str, ModelResult]:
    return {k: train_model(df, cfg, k, random_state) for k in kinds}


def compare_models(models: dict[str, ModelResult]) -> pd.DataFrame:
    rows = [{"model": m.label, "auc": round(m.auc, 3), "gini": round(m.gini, 3),
             "ks": round(m.ks, 3), "brier": round(m.brier, 3)} for m in models.values()]
    return pd.DataFrame(rows).sort_values("gini", ascending=False).reset_index(drop=True)


# --- explanations -----------------------------------------------------------

def _original_feature(transformed: str, features: list[str]) -> str:
    """Map 'cat__housing_rent' or 'num__age' back to the source column."""
    name = transformed.split("__", 1)[-1]
    for f in sorted(features, key=len, reverse=True):
        if name == f or name.startswith(f + "_"):
            return f
    return name


def shap_importance(result: ModelResult, max_rows: int = 300) -> pd.DataFrame:
    """Mean |SHAP| per source column (one-hot columns are summed back together)."""
    import shap  # optional dependency

    pre = result.pipeline.named_steps["pre"]
    model = result.pipeline.named_steps["model"]
    X = pre.transform(result.X_test.head(max_rows))
    background = pre.transform(result.X_train.head(100))
    if isinstance(model, GradientBoostingClassifier):
        values = shap.TreeExplainer(model).shap_values(X)
    else:
        values = shap.LinearExplainer(model, background).shap_values(X)
    values = np.asarray(values)
    if values.ndim == 3:  # some versions return one array per class
        values = values[..., 1]
    names = [_original_feature(n, list(result.X_test.columns)) for n in pre.get_feature_names_out()]
    # Sum signed SHAP values of a column's one-hot parts first (additivity), then take |.|:
    # summing absolute values would inflate categorical columns with many levels.
    per_col = pd.DataFrame(values, columns=names).T.groupby(level=0).sum().T.abs()
    out = per_col.mean().rename("importance").rename_axis("feature").reset_index()
    out["std"] = per_col.std().values
    return out.sort_values("importance", ascending=False).reset_index(drop=True)


def permutation_importance_frame(result: ModelResult, random_state: int = 42) -> pd.DataFrame:
    perm = permutation_importance(result.pipeline, result.X_test, result.y_test,
                                  scoring="roc_auc", n_repeats=5, random_state=random_state)
    return (pd.DataFrame({"feature": list(result.X_test.columns),
                          "importance": perm.importances_mean, "std": perm.importances_std})
            .sort_values("importance", ascending=False).reset_index(drop=True))


def explain_model(result: ModelResult, random_state: int = 42) -> tuple[pd.DataFrame, str]:
    try:
        return shap_importance(result), "shap"
    except ImportError:
        return permutation_importance_frame(result, random_state), "permutation"
