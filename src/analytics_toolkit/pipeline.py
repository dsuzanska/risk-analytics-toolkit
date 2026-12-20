"""Run every step for one dataset and collect the results."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from . import eda, fairness, modeling, profiling, quality, segmentation
from .config import DatasetConfig
from .data_io import load_table


@dataclass
class AnalysisResult:
    config: DatasetConfig
    n_rows: int
    profile: pd.DataFrame
    issues: pd.DataFrame
    segments: pd.DataFrame | None = None
    model: modeling.ModelResult | None = None
    fairness: pd.DataFrame | None = None
    target_by_category: dict[str, pd.DataFrame] = field(default_factory=dict)


def run_analysis(cfg: DatasetConfig, df: pd.DataFrame | None = None) -> AnalysisResult:
    if df is None:
        if not cfg.path:
            raise ValueError("Pass a DataFrame or set 'path' in the config")
        df = load_table(cfg.path)
    result = AnalysisResult(
        config=cfg, n_rows=len(df),
        profile=profiling.profile(df),
        issues=quality.issues_frame(quality.check_quality(df, cfg)),
    )
    if cfg.numeric or cfg.segment_features:
        _, result.segments = segmentation.segment(df, cfg)
    if cfg.target and cfg.target in df:
        result.target_by_category = {c: eda.target_rate_by_category(df, cfg, c)
                                     for c in cfg.categorical if c in df}
        result.model = modeling.train_model(df, cfg)
        result.fairness = fairness.group_rates(result.model, df, cfg)
    return result
