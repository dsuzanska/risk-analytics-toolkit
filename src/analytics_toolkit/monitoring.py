"""Population Stability Index (PSI): has the population moved since the model was built?

PSI = sum((actual% - expected%) * ln(actual% / expected%)) over bins.
Common rule of thumb in credit risk: < 0.10 stable, 0.10-0.25 monitor,
> 0.25 significant shift (investigate, possibly recalibrate or rebuild).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DatasetConfig

STABLE, MONITOR = 0.10, 0.25
EPS = 1e-4


def status(value: float) -> str:
    if value < STABLE:
        return "stable"
    return "monitor" if value < MONITOR else "significant shift"


def _psi_from_shares(expected: pd.Series, actual: pd.Series) -> float:
    e, a = expected.clip(lower=EPS), actual.clip(lower=EPS)
    return float(((a - e) * np.log(a / e)).sum())


def psi_numeric(expected, actual, bins: int = 10) -> float:
    expected = pd.Series(expected, dtype=float).dropna()
    actual = pd.Series(actual, dtype=float).dropna()
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e = pd.cut(expected, edges).value_counts(normalize=True, sort=False)
    a = pd.cut(actual, edges).value_counts(normalize=True, sort=False)
    return _psi_from_shares(e, a.reindex(e.index, fill_value=0))


def psi_categorical(expected, actual) -> float:
    e = pd.Series(expected).astype(str).value_counts(normalize=True)
    a = pd.Series(actual).astype(str).value_counts(normalize=True)
    cats = e.index.union(a.index)
    return _psi_from_shares(e.reindex(cats, fill_value=0), a.reindex(cats, fill_value=0))


def psi_table(reference: pd.DataFrame, current: pd.DataFrame, cfg: DatasetConfig) -> pd.DataFrame:
    rows = []
    for col in cfg.numeric:
        if col in reference and col in current:
            rows.append({"feature": col, "psi": psi_numeric(reference[col], current[col])})
    for col in cfg.categorical:
        if col in reference and col in current:
            rows.append({"feature": col, "psi": psi_categorical(reference[col], current[col])})
    out = pd.DataFrame(rows, columns=["feature", "psi"])
    out["psi"] = out["psi"].round(3)
    out["status"] = out["psi"].map(status)
    return out.sort_values("psi", ascending=False).reset_index(drop=True)


def score_psi(pipeline, reference: pd.DataFrame, current: pd.DataFrame) -> float:
    """PSI of model scores: the single number a model monitoring report leads with."""
    cols = list(pipeline.feature_names_in_)
    return round(psi_numeric(pipeline.predict_proba(reference[cols])[:, 1],
                             pipeline.predict_proba(current[cols])[:, 1]), 3)
