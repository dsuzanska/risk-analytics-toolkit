"""Unsupervised anomaly detection (Isolation Forest), e.g. for transaction screening.

No labels are needed to rank records. If the data has a label (say, confirmed fraud),
the result also reports how many of the flagged records were real cases, compared
with picking the same number at random.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import DatasetConfig


@dataclass
class AnomalyResult:
    scores: pd.Series  # higher = more unusual
    flagged: pd.Series  # bool, top `anomaly_share` of records
    top: pd.DataFrame  # the most unusual records, for review
    precision: float | None = None  # share of flagged that are labelled positive
    recall: float | None = None  # share of all positives that were flagged
    base_rate: float | None = None  # precision you would get by chance

    @property
    def lift(self) -> float | None:
        if self.precision is None or not self.base_rate:
            return None
        return self.precision / self.base_rate


def detect(df: pd.DataFrame, cfg: DatasetConfig, random_state: int = 42,
           top_n: int = 15) -> AnomalyResult:
    num = [c for c in cfg.anomaly_features if c in df and df[c].dtype.kind in "if"]
    cat = [c for c in cfg.anomaly_features if c in df and c not in num]
    if not num and not cat:
        raise ValueError("None of the anomaly_features are in the data")
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore", sparse_output=False)), cat),
    ])
    pipe = Pipeline([("pre", pre), ("model", IsolationForest(
        n_estimators=300, contamination=cfg.anomaly_share, random_state=random_state))])
    pipe.fit(df[num + cat])
    scores = pd.Series(-pipe.score_samples(df[num + cat]), index=df.index, name="anomaly_score")
    cutoff = scores.quantile(1 - cfg.anomaly_share)
    flagged = scores >= cutoff

    show = [*cfg.id_columns, *num, *cat] + ([cfg.target] if cfg.target in df else [])
    top = df.loc[scores.nlargest(top_n).index, [c for c in show if c in df]].copy()
    top.insert(0, "anomaly_score", scores.loc[top.index].round(3))
    result = AnomalyResult(scores, flagged, top.reset_index(drop=True))

    if cfg.target and cfg.target in df:
        y = df[cfg.target] == cfg.positive_label
        result.base_rate = float(y.mean())
        result.precision = float(y[flagged].mean()) if flagged.any() else 0.0
        result.recall = float(flagged[y].mean()) if y.any() else np.nan
    return result
