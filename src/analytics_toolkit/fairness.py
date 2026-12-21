"""Group comparison of model outcomes for protected attributes."""

from __future__ import annotations

import pandas as pd

from .config import DatasetConfig
from .modeling import ModelResult


def group_rates(result: ModelResult, df: pd.DataFrame, cfg: DatasetConfig,
                threshold: float = 0.5) -> pd.DataFrame:
    rows = []
    flagged = pd.Series(result.scores >= threshold, index=result.X_test.index)
    for attr in cfg.protected_attributes:
        if attr not in df:
            continue
        groups = df.loc[result.X_test.index, attr]
        rates = flagged.groupby(groups, observed=True).mean()
        sizes = groups.value_counts()
        for group, rate in rates.items():
            rows.append({"attribute": attr, "group": group, "n": int(sizes[group]),
                         "flag_rate": rate,
                         "gap_to_max_pp": round((rates.max() - rate) * 100, 1)})
    return pd.DataFrame(rows, columns=["attribute", "group", "n", "flag_rate", "gap_to_max_pp"])
