"""Repeat the rule comparison on ten new synthetic samples, to see if the result was luck.

Usage: python scripts/rules_on_new_samples.py      (takes one to two minutes)
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from make_transactions import make  # noqa: E402

from analytics_toolkit import load_config  # noqa: E402
from analytics_toolkit.cleaning import clean  # noqa: E402
from analytics_toolkit.rules import evaluate  # noqa: E402

if __name__ == "__main__":
    cfg = load_config(ROOT / "configs" / "transactions.yaml")
    for seed in range(100, 110):
        df, _ = clean(make(seed=seed), cfg)
        table = evaluate(df, cfg, ("logistic_regression", "gradient_boosting")).comparison
        found = ", ".join(f"{m} {n}" for m, n in zip(table["method"], table["cases_found"]))
        print(f"sample {seed}, {table['alerts'].iloc[0]} alerts each: {found}")
