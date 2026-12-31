"""From score to decision: which cut-off is cheapest?

If missing a bad case costs ``cost_ratio`` times as much as rejecting a good one,
the cost-optimal cut-off for calibrated probabilities is 1 / (1 + cost_ratio).
The cut-off follows from the costs and is not tuned on the test set.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def cutoff(cost_ratio: float) -> float:
    if cost_ratio <= 0:
        raise ValueError("cost_ratio must be greater than 0")
    return 1 / (1 + cost_ratio)


def compare_policies(y_true, scores, cost_ratio: float) -> pd.DataFrame:
    """Cost per 100 cases, in units of one wrongly rejected good case."""
    y, p = np.asarray(y_true).astype(bool), np.asarray(scores)
    policies = {
        "Approve everyone": np.zeros(len(p), dtype=bool),
        "Cut-off 0.50": p >= 0.5,
        f"Cost-based cut-off {cutoff(cost_ratio):.2f}": p >= cutoff(cost_ratio),
    }
    rows = []
    for name, reject in policies.items():
        missed, false_alarm = int((y & ~reject).sum()), int((~y & reject).sum())
        rows.append({"policy": name, "rejected": float(reject.mean()), "missed_bad": missed,
                     "rejected_good": false_alarm,
                     "cost_per_100": round((cost_ratio * missed + false_alarm) / len(y) * 100, 1)})
    return pd.DataFrame(rows)
