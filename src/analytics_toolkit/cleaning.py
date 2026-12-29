"""Minimal, logged cleaning between the quality checks and the models.

The quality report describes the raw data. Models must not learn from records the
report calls wrong, and a duplicate must not sit in both training and test set.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DatasetConfig


def clean(df: pd.DataFrame, cfg: DatasetConfig) -> tuple[pd.DataFrame, list[str]]:
    """Return a cleaned copy and a log of what changed. Missing values are imputed later."""
    log: list[str] = []
    out = df.drop_duplicates()
    if len(out) < len(df):
        log.append(f"{len(df) - len(out)} exact duplicate rows removed")
    for col in cfg.id_columns:
        if col in out:
            repeated = out[col].notna() & out[col].duplicated()
            if repeated.any():
                out = out[~repeated]
                log.append(f"{int(repeated.sum())} rows with a repeated '{col}' removed (first kept)")
    out = out.reset_index(drop=True)
    for rule in cfg.range_rules:
        if rule.column not in out:
            continue
        values = pd.to_numeric(out[rule.column], errors="coerce").astype(float)
        bad = pd.Series(False, index=out.index)
        if rule.min is not None:
            bad |= values < rule.min
        if rule.max is not None:
            bad |= values > rule.max
        if bad.any():
            out[rule.column] = values.mask(bad, np.nan)
            log.append(f"{int(bad.sum())} impossible values in '{rule.column}' set to missing")
    if cfg.target and cfg.target in out and out[cfg.target].isna().any():
        n = int(out[cfg.target].isna().sum())
        out = out[out[cfg.target].notna()].reset_index(drop=True)
        log.append(f"{n} rows without a value in '{cfg.target}' removed")
    return out, log
