"""Risk models: an interpretable baseline and a challenger, with metrics and explanations.

- ``logistic_regression``: the baseline a bank can explain line by line.
- ``gradient_boosting``: a challenger that can catch non-linear effects.

Both see the same split. The choice between them uses cross-validation on the training
data; the test set is only used to report the result. Explanations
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
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import DatasetConfig

MODEL_NAMES = {
    "logistic_regression": "Logistic regression",
    "gradient_boosting": "Gradient boosting",
}


MATERIAL_GAIN = 0.03  # Gini a challenger must add before it replaces the baseline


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
    cv_gini: float | None = None  # mean over folds of the training data
    cv_std: float | None = None

    @property
    def label(self) -> str:
        return MODEL_NAMES.get(self.name, self.name)


def _estimator(kind: str, random_state: int):
    if kind == "logistic_regression":
        # Regularisation strength is picked by log loss, so the probabilities stay realistic
        # when there are many categories and few records.
        folds = StratifiedKFold(5, shuffle=True, random_state=random_state)
        return LogisticRegressionCV(alphas=np.logspace(-1, 3, 9), cv=folds, scoring="neg_log_loss",
                                    max_iter=2000)
    if kind == "gradient_boosting":
        return GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                          subsample=0.8, random_state=random_state)
    raise ValueError(f"Unknown model {kind!r}; choose from {sorted(MODEL_NAMES)}")


def build_pipeline(cfg: DatasetConfig, df: pd.DataFrame, kind: str = "logistic_regression",
                   random_state: int = 42) -> Pipeline:
    features = cfg.feature_columns()
    num = [c for c in cfg.numeric if c in features and c in df]
    cat = [c for c in cfg.categorical if c in features and c in df]
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore", sparse_output=False)), cat),
    ])
    return Pipeline([("pre", pre), ("model", _estimator(kind, random_state))])


def check_target(df: pd.DataFrame, cfg: DatasetConfig, min_cases: int = 20) -> str | None:
    """Explain in one sentence why the target cannot be modelled, or return None."""
    if not cfg.target:
        return None
    if not [c for c in cfg.feature_columns() if c in df]:
        return "No usable feature columns were found."
    known = df[cfg.target].dropna()
    positives = int((known == cfg.positive_label).sum())
    if min(positives, len(known) - positives) < min_cases:
        return (f"'{cfg.target}' has {positives} positive and {len(known) - positives} other cases; "
                f"at least {min_cases} of each are needed to train and test a model.")
    return None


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
    folds = min(5, int(y_train.value_counts().min()))
    if folds >= 2:
        cv = StratifiedKFold(folds, shuffle=True, random_state=random_state)
        ginis = 2 * cross_val_score(build_pipeline(cfg, df, kind, random_state), X_train, y_train,
                                    scoring="roc_auc", cv=cv) - 1
        result.cv_gini, result.cv_std = float(ginis.mean()), float(ginis.std())
    if explain:
        result.importance, result.importance_method = explain_model(result, random_state)
    return result


def train_models(df: pd.DataFrame, cfg: DatasetConfig, kinds=tuple(MODEL_NAMES),
                 random_state: int = 42) -> dict[str, ModelResult]:
    return {k: train_model(df, cfg, k, random_state) for k in kinds}


def cv_gain(base: ModelResult, challenger: ModelResult) -> float:
    """Gini gained in cross-validation, from the rounded values that the report shows."""
    return round(round(challenger.cv_gini, 3) - round(base.cv_gini, 3), 3)


def choose_model(models: dict[str, ModelResult]) -> ModelResult | None:
    """Keep the interpretable baseline unless the challenger gains materially in cross-validation."""
    base, challenger = models.get("logistic_regression"), models.get("gradient_boosting")
    if base and challenger:
        if None in (base.cv_gini, challenger.cv_gini):
            return base
        return challenger if cv_gain(base, challenger) >= MATERIAL_GAIN else base
    return base or challenger


def compare_models(models: dict[str, ModelResult]) -> pd.DataFrame:
    rows = [{"model": m.label,
             "cv_gini": None if m.cv_gini is None else round(m.cv_gini, 3),
             "cv_std": None if m.cv_std is None else round(m.cv_std, 3), "auc": round(m.auc, 3), "gini": round(m.gini, 3),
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
