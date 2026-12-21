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
class DatasetConfig:
    name: str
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
    report_template: str = "management"

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "DatasetConfig":
        raw = dict(raw)
        raw["range_rules"] = [RangeRule(**r) for r in raw.get("range_rules", [])]
        known = set(cls.__dataclass_fields__)
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**raw)

    def feature_columns(self) -> list[str]:
        return [*self.numeric, *self.categorical]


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
    cols = [c for c in df.columns if c != target]
    numeric = [c for c in cols if df[c].dtype.kind in "if"]
    categorical = [c for c in cols if c not in numeric and df[c].nunique() <= 50]
    return DatasetConfig(name=name, target=target, numeric=numeric,
                         categorical=categorical, segment_features=numeric[:5])
