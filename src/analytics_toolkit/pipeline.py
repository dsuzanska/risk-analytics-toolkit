"""Run every step for one dataset and collect the results."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import eda, fairness, modeling, monitoring, profiling, quality, segmentation
from .config import DatasetConfig
from .data_io import load_table


@dataclass
class AnalysisResult:
    config: DatasetConfig
    n_rows: int
    profile: pd.DataFrame
    issues: pd.DataFrame
    target_rate: float | None = None
    segments: pd.DataFrame | None = None
    models: dict[str, modeling.ModelResult] = field(default_factory=dict)
    comparison: pd.DataFrame | None = None
    fairness: pd.DataFrame | None = None
    psi: pd.DataFrame | None = None
    score_psi: float | None = None
    target_by_category: dict[str, pd.DataFrame] = field(default_factory=dict)

    @property
    def model(self) -> modeling.ModelResult | None:
        """The baseline (logistic regression), or the only model trained."""
        return self.models.get("logistic_regression") or next(iter(self.models.values()), None)

    @property
    def best_model(self) -> modeling.ModelResult | None:
        return max(self.models.values(), key=lambda m: m.gini) if self.models else None


def run_analysis(cfg: DatasetConfig, df: pd.DataFrame | None = None,
                 current: pd.DataFrame | None = None,
                 model_kinds=tuple(modeling.MODEL_NAMES)) -> AnalysisResult:
    """``current``: a later sample for drift monitoring (defaults to cfg.monitoring_path)."""
    if df is None:
        if not cfg.path:
            raise ValueError("Pass a DataFrame or set 'path' in the config")
        df = load_table(cfg.path)
    if current is None and cfg.monitoring_path and Path(cfg.monitoring_path).exists():
        current = load_table(cfg.monitoring_path)

    result = AnalysisResult(
        config=cfg, n_rows=len(df),
        profile=profiling.profile(df),
        issues=quality.issues_frame(quality.check_quality(df, cfg)),
    )
    if cfg.numeric or cfg.segment_features:
        _, result.segments = segmentation.segment(df, cfg)
    if cfg.target and cfg.target in df:
        result.target_rate = float((df[cfg.target] == cfg.positive_label).mean())
        result.target_by_category = {c: eda.target_rate_by_category(df, cfg, c)
                                     for c in cfg.categorical if c in df}
        result.models = {k: modeling.train_model(df, cfg, k) for k in model_kinds}
        result.comparison = modeling.compare_models(result.models)
        result.fairness = fairness.group_rates(result.best_model, df, cfg)
    if current is not None:
        result.psi = monitoring.psi_table(df, current, cfg)
        if result.model is not None:
            result.score_psi = monitoring.score_psi(result.model.pipeline, df, current)
    return result
