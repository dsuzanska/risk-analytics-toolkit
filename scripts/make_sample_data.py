"""Generate a synthetic credit dataset with a few planted data-quality problems.

The data is fake: it only exists so the toolkit runs out of the box.
Usage:
  python scripts/make_sample_data.py                      # development sample
  python scripts/make_sample_data.py --recent             # later sample with drift, for PSI
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def make(rows: int = 2000, seed: int = 7, recent: bool = False) -> pd.DataFrame:
    """recent=True simulates a later quarter: lower incomes, larger loans, more unemployment."""
    rng = np.random.default_rng(seed)
    age = rng.integers(19, 75, rows)
    income = np.round(rng.lognormal(7.9 - 0.12 * recent, 0.45, rows), -1)  # monthly net, EUR
    amount = np.round(rng.lognormal(9.3 + 0.25 * recent, 0.7, rows), -2)
    duration = rng.choice([12, 24, 36, 48, 60, 72], rows)
    employment = rng.choice(["employed", "self_employed", "unemployed", "retired"], rows,
                            p=[0.62, 0.15, 0.13, 0.10] if recent else [0.68, 0.15, 0.07, 0.10])
    housing = rng.choice(["own", "rent", "with_family"], rows, p=[0.4, 0.45, 0.15])
    purpose = rng.choice(["car", "home", "consumer", "education", "business"], rows)
    region = rng.choice(["Wien", "Niederoesterreich", "Steiermark", "Tirol", "Kaernten"], rows)
    prior_defaults = rng.poisson(0.25, rows)
    dti = amount / duration / income  # monthly instalment / income

    logit = (-2.4 + 3.2 * dti + 0.7 * prior_defaults + 0.9 * (employment == "unemployed")
             + 0.3 * (housing == "rent") - 0.012 * (age - 40))
    default = rng.random(rows) < 1 / (1 + np.exp(-logit))

    df = pd.DataFrame({
        "loan_id": [f"L{i:05d}" for i in range(rows)],
        "age": age, "monthly_income": income, "loan_amount": amount,
        "duration_months": duration, "prior_defaults": prior_defaults,
        "employment": employment, "housing": housing, "purpose": purpose,
        "region": region, "default": default.astype(int),
    })
    if recent:
        return df
    # Planted problems for the quality checks
    df.loc[rng.choice(rows, 60, replace=False), "monthly_income"] = np.nan
    df.loc[rng.choice(rows, 5, replace=False), "age"] = 150
    df.loc[rng.choice(rows, 3, replace=False), "loan_amount"] = -500
    df = pd.concat([df, df.sample(8, random_state=seed)], ignore_index=True)  # duplicates
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=2000)
    p.add_argument("--recent", action="store_true", help="later sample with drift")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    a.out = a.out or ("data/sample/credit_sample_recent.csv" if a.recent
                      else "data/sample/credit_sample.csv")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    make(a.rows if not a.recent else min(a.rows, 1000), seed=11 if a.recent else 7,
         recent=a.recent).to_csv(a.out, index=False)
    print(f"wrote {a.out}")
