"""Download the open South German Credit data (corrected version) from UCI.

Source: South German Credit (UPDATE), UCI Machine Learning Repository, 2020,
https://doi.org/10.24432/C5QG88, licence CC BY 4.0. It replaces the well-known
"Statlog German Credit" file, whose code table contains severe errors.

Changes made here: English column names, readable labels instead of codes, an ID,
an age group, and a flag that is 1 for a bad credit (the source uses 1 = good).

Usage: python scripts/download_german_credit.py  ->  data/open/german_credit.csv
"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/573/south+german+credit+update.zip"
COLUMNS = {
    "laufkont": "checking_account", "laufzeit": "duration_months", "moral": "credit_history",
    "verw": "purpose", "hoehe": "amount_dm", "sparkont": "savings",
    "beszeit": "employed_since", "rate": "installment_rate", "famges": "personal_status_sex",
    "buerge": "other_debtors", "wohnzeit": "residence_since", "verm": "property",
    "alter": "age", "weitkred": "other_installment_plans", "wohn": "housing",
    "bishkred": "number_credits", "beruf": "job", "pers": "people_liable",
    "telef": "telephone", "gastarb": "foreign_worker", "kredit": "credit_risk",
}
# Labels from codetable.txt in the archive
LABELS = {
    "checking_account": {1: "no account", 2: "below 0 DM", 3: "0-200 DM",
                         4: "200+ DM or salary account"},
    "credit_history": {0: "past payment delays", 1: "critical account / credits elsewhere",
                       2: "no credits / all paid back", 3: "current credits paid duly",
                       4: "all credits here paid duly"},
    "purpose": {0: "other", 1: "new car", 2: "used car", 3: "furniture", 4: "radio / TV",
                5: "appliances", 6: "repairs", 7: "education", 8: "vacation",
                9: "retraining", 10: "business"},
    "savings": {1: "unknown / none", 2: "below 100 DM", 3: "100-500 DM", 4: "500-1000 DM",
                5: "1000+ DM"},
    "employed_since": {1: "unemployed", 2: "under 1 year", 3: "1-4 years", 4: "4-7 years",
                       5: "7+ years"},
    "installment_rate": {1: "35%+ of income", 2: "25-35%", 3: "20-25%", 4: "below 20%"},
    "personal_status_sex": {1: "male divorced/separated", 2: "female non-single or male single",
                            3: "male married/widowed", 4: "female single"},
    "other_debtors": {1: "none", 2: "co-applicant", 3: "guarantor"},
    "residence_since": {1: "under 1 year", 2: "1-4 years", 3: "4-7 years", 4: "7+ years"},
    "property": {1: "unknown / none", 2: "car or other", 3: "savings plan / life insurance",
                 4: "real estate"},
    "other_installment_plans": {1: "bank", 2: "stores", 3: "none"},
    "housing": {1: "for free", 2: "rent", 3: "own"},
    "number_credits": {1: "1", 2: "2-3", 3: "4-5", 4: "6+"},
    "job": {1: "unskilled non-resident", 2: "unskilled resident", 3: "skilled",
            4: "management / self-employed"},
    "people_liable": {1: "3 or more", 2: "0 to 2"},
    "telephone": {1: "no", 2: "yes"},
    "foreign_worker": {1: "yes", 2: "no"},
}


def convert(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.rename(columns=COLUMNS)
    for col, labels in LABELS.items():
        unknown = set(df[col]) - set(labels)
        if unknown:
            raise ValueError(f"Unexpected codes in {col}: {sorted(unknown)}")
        df[col] = df[col].map(labels)
    df["age_group"] = pd.cut(df["age"], [0, 25, 200], labels=["25 or younger", "over 25"])
    df["bad_credit"] = 1 - df.pop("credit_risk")
    df.insert(0, "application_id", [f"A{i:04d}" for i in range(1, len(df) + 1)])
    return df


def main(out: str = "data/open/german_credit.csv") -> None:
    with urllib.request.urlopen(URL, timeout=60) as resp:
        archive = zipfile.ZipFile(io.BytesIO(resp.read()))
    with archive.open("SouthGermanCredit.asc") as fh:
        df = convert(pd.read_csv(fh, sep=" "))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"wrote {out} ({len(df)} rows, {df['bad_credit'].mean():.0%} bad credits)")


if __name__ == "__main__":
    main()
