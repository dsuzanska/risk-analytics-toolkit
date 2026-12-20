"""Download the open Statlog (German Credit) dataset from the UCI repository.

Source: Hofmann, H. (1994). Statlog (German Credit Data). UCI Machine Learning
Repository, https://doi.org/10.24432/C5NC77, licence CC BY 4.0.
Usage: python scripts/download_german_credit.py  ->  data/raw/german_credit.csv
"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip"
COLUMNS = [
    "checking_status", "duration", "credit_history", "purpose", "credit_amount",
    "savings", "employment_since", "installment_rate", "personal_status_sex",
    "other_debtors", "residence_since", "property", "age", "other_installment_plans",
    "housing", "existing_credits", "job", "num_dependents", "telephone",
    "foreign_worker", "class",
]


def main(out: str = "data/raw/german_credit.csv") -> None:
    with urllib.request.urlopen(URL, timeout=60) as resp:
        archive = zipfile.ZipFile(io.BytesIO(resp.read()))
    with archive.open("german.data") as fh:
        df = pd.read_csv(fh, sep=" ", header=None, names=COLUMNS)
    df["bad_credit"] = (df.pop("class") == 2).astype(int)  # 1 = good, 2 = bad in the source
    df.insert(0, "application_id", range(1, len(df) + 1))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"wrote {out} ({len(df)} rows)")


if __name__ == "__main__":
    main()
