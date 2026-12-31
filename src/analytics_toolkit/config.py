"""Dataset configuration: the only place that knows about a specific dataset."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class RangeRule:
    column: str
    min: float | None = None
    max: float | None = None


@dataclass
class Condition:
    """Limits are inclusive. Set at least one of them."""
    column: str
    min: float | None = None
    max: float | None = None
    any_of: list[Any] | None = None
    none_of: list[Any] | None = None

    def __post_init__(self):
        if self.min is self.max is self.any_of is self.none_of is None:
            raise ValueError(f"The condition on '{self.column}' has no limit")


@dataclass
class Rule:
    """An alert rule: applies when all conditions are met."""
    name: str
    when: list[Condition]

    def __post_init__(self):
        if not self.when:
            raise ValueError(f"Rule '{self.name}' has no conditions")


@dataclass
class DatasetConfig:
    name: str
    title: str | None = None  # shown in the app and in reports
    path: str | None = None
    monitoring_path: str | None = None  # a later sample of the same data, for PSI
    target: str | None = None
    positive_label: Any = 1
    id_columns: list[str] = field(default_factory=list)
    categorical: list[str] = field(default_factory=list)
    numeric: list[str] = field(default_factory=list)
    segment_features: list[str] = field(default_factory=list)
    n_segments: int = 4
    protected_attributes: list[str] = field(default_factory=list)
    range_rules: list[RangeRule] = field(default_factory=list)
    max_missing_share: float = 0.2
    anomaly_features: list[str] = field(default_factory=list)  # empty = no anomaly step
    anomaly_share: float = 0.02  # share of records to flag as unusual
    rules: list[Rule] = field(default_factory=list)  # empty = no rule step
    rules_note: str | None = None  # what a reader must know about the rule results
    report_template: str = "credit_risk"  # credit_risk | transactions | generic
    n_grades: int = 7  # rating grades; fewer for small samples
    cost_ratio: float | None = None  # cost of a missed bad case / cost of a rejected good one
    target_name: str = "default"  # used in report text: "default rate", "fraud rate"

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "DatasetConfig":
        raw = dict(raw)
        raw["range_rules"] = [RangeRule(**r) for r in raw.get("range_rules", [])]
        raw["rules"] = [Rule(r["name"], [Condition(**c) for c in r["when"]])
                        for r in raw.get("rules", [])]
        known = set(cls.__dataclass_fields__)
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**raw)

    def feature_columns(self) -> list[str]:
        """Model inputs. Protected attributes are never among them."""
        return [c for c in [*self.numeric, *self.categorical] if c not in self.protected_attributes]

    @property
    def label(self) -> str:
        return self.title or self.name


def load_config(path: str | Path) -> DatasetConfig:
    path = Path(path)
    with path.open(encoding="utf-8") as fh:
        cfg = DatasetConfig.from_dict(yaml.safe_load(fh))
    root = path.parent.parent  # data paths are relative to the project root
    for attr in ("path", "monitoring_path"):
        value = getattr(cfg, attr)
        if value and not Path(value).is_absolute():
            setattr(cfg, attr, str((root / value).resolve()))
    return cfg


def infer_config(df, name: str = "uploaded", target: str | None = None) -> DatasetConfig:
    """Build a config for a file with no YAML: guess column types from dtypes."""
    ids = [c for c in df.columns if c != target and len(df) > 20 and df[c].is_unique and df[c].dtype.kind not in "f"
           and (df[c].dtype.kind not in "iu" or str(c).lower().endswith("id"))]
    cols = [c for c in df.columns if c != target and c not in ids]
    numeric = [c for c in cols if df[c].dtype.kind in "iuf"]
    categorical = [c for c in cols if c not in numeric and df[c].nunique() <= 50]
    return DatasetConfig(name=name, target=target, id_columns=ids, numeric=numeric,
                         categorical=categorical, segment_features=numeric[:5],
                         report_template="generic", target_name="positive")
