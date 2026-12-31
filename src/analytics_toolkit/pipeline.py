"""Run every step for one dataset and collect the results."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import anomaly, calibration, cleaning, decisions, eda, fairness, modeling, monitoring, profiling, quality, rules, segmentation
from .config import DatasetConfig
from .data_io import load_table


@dataclass
class AnalysisResult:
    config: DatasetConfig
    n_rows: int  # raw records
    n_clean: int  # records used after cleaning
    profile: pd.DataFrame
    issues: pd.DataFrame
    cleaning_log: list[str] = field(default_factory=list)
    target_rate: float | None = None
    segments: pd.DataFrame | None = None
    models: dict[str, modeling.ModelResult] = field(default_factory=dict)
    comparison: pd.DataFrame | None = None
    fairness: pd.DataFrame | None = None
    decisions: pd.DataFrame | None = None  # cost of different cut-offs
    psi: pd.DataFrame | None = None
    score_psi: float | None = None
    calibration: pd.DataFrame | None = None  # deciles of the best model
    bands: pd.DataFrame | None = None  # rating grades of the best model
    ece: float | None = None
    hl_pvalue: float | None = None
    anomalies: anomaly.AnomalyResult | None = None
    rules: rules.RuleResult | None = None
    target_by_category: dict[str, pd.DataFrame] = field(default_factory=dict)

    @property
    def model(self) -> modeling.ModelResult | None:
        """The baseline (logistic regression), or the only model trained."""
        return self.models.get("logistic_regression") or next(iter(self.models.values()), None)

    @property
    def best_model(self) -> modeling.ModelResult | None:
        """The recommended model, chosen by cross-validation (see modeling.choose_model)."""
        return modeling.choose_model(self.models)

    @property
    def threshold(self) -> float:
        """Score from which a case counts as risky."""
        return 0.5 if self.config.cost_ratio is None else decisions.cutoff(self.config.cost_ratio)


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

    # Profile and checks describe the raw data; everything after works on the cleaned copy.
    raw = df
    df, cleaning_log = cleaning.clean(raw, cfg)
    if current is not None:
        current, _ = cleaning.clean(current, cfg)
    if df.empty:
        raise ValueError("The file has no usable rows")
    problem = modeling.check_target(df, cfg) if cfg.target in df else None
    if problem:
        raise ValueError(problem)
    result = AnalysisResult(
        config=cfg, n_rows=len(raw), n_clean=len(df),
        profile=profiling.profile(raw),
        issues=quality.issues_frame(quality.check_quality(raw, cfg)),
        cleaning_log=cleaning_log,
    )
    if cfg.numeric or cfg.segment_features:
        _, result.segments = segmentation.segment(df, cfg)
    if cfg.target and cfg.target in df:
        result.target_rate = float((df[cfg.target] == cfg.positive_label).mean())
        result.target_by_category = {c: eda.target_rate_by_category(df, cfg, c)
                                     for c in cfg.categorical if c in df}
        result.models = {k: modeling.train_model(df, cfg, k) for k in model_kinds}
        result.comparison = modeling.compare_models(result.models)
        best = result.best_model
        result.fairness = fairness.group_rates(best, df, cfg, result.threshold)
        if cfg.cost_ratio is not None:
            result.decisions = decisions.compare_policies(best.y_test, best.scores, cfg.cost_ratio)
    if result.models and cfg.report_template != "transactions":  # PD grades: credit only
        best = result.best_model
        result.calibration = calibration.calibration_table(best.y_test, best.scores)
        result.ece = calibration.expected_calibration_error(best.y_test, best.scores)
        result.bands = calibration.score_bands(best.y_test, best.scores, cfg.n_grades)
        result.hl_pvalue = calibration.hosmer_lemeshow(best.y_test, best.scores)
    if cfg.anomaly_features:
        result.anomalies = anomaly.detect(df, cfg)
    if cfg.rules:
        result.rules = rules.evaluate(df, cfg, tuple(result.models),
                                      result.best_model.name if result.models else None,
                                      result.anomalies.scores if result.anomalies else None)
    if current is not None:
        result.psi = monitoring.psi_table(df, current, cfg)
        if result.model is not None:
            result.score_psi = monitoring.score_psi(result.best_model.pipeline, df, current)
    return result
