"""Exploratory analysis focused on the target: where is the risk concentrated?"""

from __future__ import annotations

import pandas as pd

from .config import DatasetConfig


def target_rate_by_category(df: pd.DataFrame, cfg: DatasetConfig, column: str) -> pd.DataFrame:
    y = (df[cfg.target] == cfg.positive_label).astype(int)
    out = y.groupby(df[column], observed=True).agg(["count", "mean"]).rename(
        columns={"count": "n", "mean": "target_rate"})
    return out.sort_values("target_rate", ascending=False).reset_index()


def numeric_by_target(df: pd.DataFrame, cfg: DatasetConfig) -> pd.DataFrame:
    y = (df[cfg.target] == cfg.positive_label).map({True: "positive", False: "negative"})
    cols = [c for c in cfg.numeric if c in df]
    return df[cols].groupby(y).median().T.rename_axis("feature").reset_index()


def correlations(df: pd.DataFrame, cfg: DatasetConfig) -> pd.DataFrame:
    cols = [c for c in cfg.numeric if c in df]
    return df[cols].corr().round(3)
