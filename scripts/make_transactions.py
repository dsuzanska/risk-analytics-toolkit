"""Generate synthetic card transactions with rare, labelled fraud and a few data problems.

Fake data, for the demo only. Fraud is more likely for large amounts relative to the
customer's usual spend, at night, abroad, online and in bursts of many transactions.
Usage: python scripts/make_transactions.py [--rows 6000] [--out data/sample/transactions_sample.csv]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def make(rows: int = 6000, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    customers = rng.integers(1, 900, rows)
    usual = np.round(rng.lognormal(3.6, 0.5, 900), 2)[customers - 1]  # typical spend per customer
    amount = np.round(usual * rng.lognormal(0, 0.6, rows), 2)
    hour = rng.choice(24, rows, p=np.r_[np.full(6, 0.01), np.full(18, 0.94 / 18)])
    channel = rng.choice(["pos", "online", "atm"], rows, p=[0.6, 0.32, 0.08])
    country = rng.choice(["AT", "DE", "IT", "other"], rows, p=[0.8, 0.1, 0.05, 0.05])
    merchant = rng.choice(["grocery", "fuel", "restaurant", "electronics", "travel",
                           "gambling", "fashion"], rows,
                          p=[0.3, 0.12, 0.18, 0.1, 0.1, 0.03, 0.17])
    tx_24h = rng.poisson(2, rows)

    fraud = np.zeros(rows, dtype=bool)
    n_fraud = int(rows * 0.015)
    idx = rng.choice(rows, n_fraud, replace=False)
    fraud[idx] = True
    # Fraud cases tend to look different, but not always: each trait applies only to some cases
    def some(share):
        return idx[rng.random(n_fraud) < share]

    big = some(0.65)
    amount[big] = np.round(usual[big] * rng.uniform(2, 10, len(big)), 2)
    night = some(0.5)
    hour[night] = rng.choice([0, 1, 2, 3, 4, 23], len(night))
    online = some(0.6)
    channel[online] = "online"
    abroad = some(0.45)
    country[abroad] = rng.choice(["other", "IT"], len(abroad))
    risky = some(0.5)
    merchant[risky] = rng.choice(["electronics", "travel", "gambling"], len(risky))
    burst = some(0.4)
    tx_24h[burst] = rng.poisson(6, len(burst))
    # Some legitimate transactions are unusual too (holidays, one-off purchases)
    odd = rng.choice(np.setdiff1d(np.arange(rows), idx), int(rows * 0.03), replace=False)
    amount[odd] = np.round(usual[odd] * rng.uniform(2, 8, len(odd)), 2)
    country[odd] = rng.choice(["other", "IT", "AT"], len(odd))
    hour[odd[: len(odd) // 3]] = 23

    df = pd.DataFrame({
        "transaction_id": [f"T{i:06d}" for i in range(rows)],
        "customer_id": [f"C{c:04d}" for c in customers],
        "amount": amount, "amount_to_usual": np.round(amount / usual, 2),
        "hour": hour, "transactions_last_24h": tx_24h,
        "channel": channel, "country": country, "merchant_category": merchant,
        "is_fraud": fraud.astype(int),
    })
    # Planted data problems
    df.loc[rng.choice(rows, 4, replace=False), "amount"] = -1
    df.loc[rng.choice(rows, 90, replace=False), "merchant_category"] = np.nan
    df.loc[rng.choice(rows, 6, replace=False), "hour"] = 25
    df = pd.concat([df, df.sample(5, random_state=seed)], ignore_index=True)
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=6000)
    p.add_argument("--out", default="data/sample/transactions_sample.csv")
    a = p.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    make(a.rows).to_csv(a.out, index=False)
    print(f"wrote {a.out}")
