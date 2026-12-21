"""Rule-based data quality checks. Each finding is an Issue with a severity."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import pandas as pd

from .config import DatasetConfig


class Severity(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass
class Issue:
    check: str
    column: str | None
    severity: Severity
    message: str
    affected_rows: int = 0


def check_quality(df: pd.DataFrame, cfg: DatasetConfig) -> list[Issue]:
    issues: list[Issue] = []
    expected = set(cfg.feature_columns()) | set(cfg.id_columns) | ({cfg.target} if cfg.target else set())
    for col in sorted(expected - set(df.columns)):
        issues.append(Issue("missing_column", col, Severity.HIGH, "Column from config is not in the data"))

    for col in df.columns:
        share = df[col].isna().mean()
        if share > cfg.max_missing_share:
            issues.append(Issue("missing_values", col, Severity.HIGH,
                                f"{share:.0%} missing (limit {cfg.max_missing_share:.0%})",
                                int(df[col].isna().sum())))
        elif share > 0:
            issues.append(Issue("missing_values", col, Severity.LOW, f"{share:.1%} missing",
                                int(df[col].isna().sum())))
        if df[col].nunique(dropna=True) <= 1:
            issues.append(Issue("constant_column", col, Severity.MEDIUM, "Only one distinct value"))

    dupes = int(df.duplicated().sum())
    if dupes:
        issues.append(Issue("duplicate_rows", None, Severity.MEDIUM, f"{dupes} exact duplicate rows", dupes))
    for id_col in cfg.id_columns:
        if id_col in df and df[id_col].duplicated().any():
            n = int(df[id_col].duplicated().sum())
            issues.append(Issue("duplicate_id", id_col, Severity.HIGH, f"{n} repeated IDs", n))

    for rule in cfg.range_rules:
        if rule.column not in df:
            continue
        s = pd.to_numeric(df[rule.column], errors="coerce")
        bad = pd.Series(False, index=s.index)
        if rule.min is not None:
            bad |= s < rule.min
        if rule.max is not None:
            bad |= s > rule.max
        if bad.any():
            bounds = " and ".join(b for b in (f">= {rule.min:g}" if rule.min is not None else "",
                                               f"<= {rule.max:g}" if rule.max is not None else "") if b)
            issues.append(Issue("out_of_range", rule.column, Severity.HIGH,
                                f"{int(bad.sum())} values break the rule {bounds}", int(bad.sum())))

    if cfg.target and cfg.target in df:
        rate = (df[cfg.target] == cfg.positive_label).mean()
        if rate < 0.02 or rate > 0.98:
            issues.append(Issue("target_imbalance", cfg.target, Severity.MEDIUM,
                                f"Positive class share is {rate:.1%}; metrics need care"))
    return issues


def issues_frame(issues: list[Issue]) -> pd.DataFrame:
    return pd.DataFrame([{**i.__dict__, "severity": i.severity.value} for i in issues],
                        columns=["check", "column", "severity", "message", "affected_rows"])
