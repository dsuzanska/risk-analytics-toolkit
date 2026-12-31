"""Unsupervised segmentation (k-means on scaled numeric features)."""

from __future__ import annotations

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import DatasetConfig


def segment(df: pd.DataFrame, cfg: DatasetConfig, random_state: int = 42) -> tuple[pd.Series, pd.DataFrame]:
    features = [c for c in (cfg.segment_features or cfg.numeric) if c in df]
    if not features:
        raise ValueError("No numeric features available for segmentation")
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         KMeans(n_clusters=min(cfg.n_segments, len(df)), n_init=10, random_state=random_state))
    labels = pd.Series(pipe.fit_predict(df[features]), index=df.index, name="segment")
    summary = df[features].groupby(labels).median()
    summary.insert(0, "n", labels.value_counts().sort_index())
    if cfg.target and cfg.target in df:
        summary["target_rate"] = (df[cfg.target] == cfg.positive_label).groupby(labels).mean()
    return labels, summary.reset_index()
