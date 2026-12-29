"""Compare model outcomes between groups of a protected attribute.

Protected attributes are never model features (see DatasetConfig.feature_columns).
Gaps can still appear, because other features may act as proxies.
"""

from __future__ import annotations

import pandas as pd
from scipy.stats import chi2_contingency

from .config import DatasetConfig
from .modeling import ModelResult

MIN_GROUP = 30  # smaller groups are listed but not compared


def group_rates(result: ModelResult, df: pd.DataFrame, cfg: DatasetConfig,
                threshold: float = 0.5) -> pd.DataFrame:
    """Per group on the test set: size, share flagged as risky and observed rate."""
    rows = []
    test = pd.DataFrame({"flagged": result.scores >= threshold, "y": result.y_test})
    for attr in cfg.protected_attributes:
        if attr not in df:
            continue
        for group, part in test.groupby(df.loc[test.index, attr], observed=True):
            rows.append({"attribute": attr, "group": str(group), "n": len(part),
                         "flag_rate": float(part["flagged"].mean()),
                         "observed_rate": float(part["y"].mean())})
    return pd.DataFrame(rows, columns=["attribute", "group", "n", "flag_rate", "observed_rate"])


def gap_test(groups: pd.DataFrame) -> tuple[float, float] | None:
    """(largest gap in percentage points, chi-square p-value), or None if not comparable."""
    big = groups[groups["n"] >= MIN_GROUP]
    if len(big) < 2:
        return None
    gap = (big["flag_rate"].max() - big["flag_rate"].min()) * 100
    flagged = (big["flag_rate"] * big["n"]).round()
    table = pd.DataFrame({"flagged": flagged, "rest": big["n"] - flagged})
    if (table.sum() == 0).any():
        return float(gap), 1.0
    return float(gap), float(chi2_contingency(table)[1])
