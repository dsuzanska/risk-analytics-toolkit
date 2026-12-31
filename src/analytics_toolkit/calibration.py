"""Calibration and rating grades: do the predicted probabilities mean what they say?

Discrimination (Gini) says whether the model ranks well. Calibration says whether
a predicted 10% really defaults about 10% of the time; banks need both, because
PDs feed pricing, provisions and capital.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

GRADES = "ABCDEFGHIJ"


def calibration_table(y_true, scores, bins: int = 10) -> pd.DataFrame:
    """Predicted vs observed rate per score decile."""
    frame = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(scores)})
    frame["bin"] = pd.qcut(frame["p"].rank(method="first"), bins, labels=False)
    out = frame.groupby("bin").agg(n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean"))
    out["gap"] = out["observed"] - out["predicted"]
    return out.reset_index()


def expected_calibration_error(y_true, scores, bins: int = 10) -> float:
    """Weighted mean |observed - predicted| over deciles (0 = perfectly calibrated)."""
    t = calibration_table(y_true, scores, bins)
    return float((t["gap"].abs() * t["n"]).sum() / t["n"].sum())


def hosmer_lemeshow(y_true, scores, bins: int = 10) -> float:
    """p-value of the Hosmer-Lemeshow test. Small (< 0.05) = miscalibration beyond noise.

    The scores come from data the model has not seen, so the test has one degree of
    freedom per bin (two fewer applies only to the data the model was fitted on).
    """
    from scipy.stats import chi2

    t = calibration_table(y_true, scores, bins)
    p = t["predicted"].clip(1e-6, 1 - 1e-6)
    stat = float((t["n"] * (t["observed"] - p) ** 2 / (p * (1 - p))).sum())
    return float(chi2.sf(stat, len(t)))


def score_bands(y_true, scores, n_bands: int = 7) -> pd.DataFrame:
    """Rating grades by score quantile: A = lowest risk. Default rate should rise A -> last grade."""
    if not 2 <= n_bands <= len(GRADES):
        raise ValueError(f"n_bands must be between 2 and {len(GRADES)}")
    frame = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(scores)})
    frame["grade"] = pd.qcut(frame["p"].rank(method="first"), n_bands,
                             labels=list(GRADES[:n_bands]))
    out = frame.groupby("grade", observed=True).agg(
        n=("y", "size"), pd_min=("p", "min"), pd_max=("p", "max"),
        predicted=("p", "mean"), observed=("y", "mean"))
    out["share"] = out["n"] / out["n"].sum()
    return out.reset_index()


def is_monotonic(bands: pd.DataFrame) -> bool:
    """True if the observed rate never falls from one grade to the next."""
    return bool(bands["observed"].is_monotonic_increasing)
