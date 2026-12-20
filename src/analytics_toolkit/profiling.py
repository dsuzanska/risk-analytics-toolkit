"""Column profile: what is in the data before anything else happens."""

from __future__ import annotations

import pandas as pd


def profile(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        s = df[col]
        numeric = s.dtype.kind in "if"
        rows.append({
            "column": col,
            "dtype": str(s.dtype),
            "missing": int(s.isna().sum()),
            "missing_share": round(float(s.isna().mean()), 4),
            "unique": int(s.nunique(dropna=True)),
            "min": s.min() if numeric else None,
            "median": s.median() if numeric else None,
            "max": s.max() if numeric else None,
            "top_value": str(s.mode(dropna=True).iloc[0]) if s.notna().any() else None,
        })
    return pd.DataFrame(rows)
