"""Load CSV, Excel or Parquet into a DataFrame."""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

import pandas as pd

SUPPORTED = {".csv", ".xlsx", ".xls", ".parquet"}


def load_table(source: str | Path | BinaryIO, filename: str | None = None) -> pd.DataFrame:
    name = filename or str(source)
    suffix = Path(name).suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(source, sep=None, engine="python")  # sniffs , or ;
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(source)
    if suffix == ".parquet":
        return pd.read_parquet(source)
    raise ValueError(f"Unsupported file type {suffix!r}; use one of {sorted(SUPPORTED)}")
