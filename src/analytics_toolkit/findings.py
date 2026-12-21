"""Turn analysis results into plain-language findings for a management report.

Each finding is one sentence a reader can act on. Thresholds are explicit
parameters so a reviewer can see (and challenge) why something was flagged.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import monitoring
from .pipeline import AnalysisResult


@dataclass
class Finding:
    section: str  # data, risk, model, monitoring, fairness
    text: str
    priority: int = 2  # 1 = act now, 2 = review, 3 = for information


def _pct(x: float) -> str:
    return f"{x:.1%}"


def data_findings(res: AnalysisResult) -> list[Finding]:
    out = []
    if res.issues.empty:
        return [Finding("data", "No data quality findings under the configured rules.", 3)]
    for _, row in res.issues[res.issues["severity"] == "high"].iterrows():
        col = f"'{row['column']}'" if row["column"] else "the data set"
        out.append(Finding("data", f"{col}: {row['message']}. Fix or exclude before relying "
                                   "on model results.", 1))
    others = (res.issues["severity"] != "high").sum()
    if others:
        out.append(Finding("data", f"{others} further finding(s) of medium or low severity; "
                                   "see the data quality table.", 3))
    return out


def risk_findings(res: AnalysisResult, min_n: int = 30, min_lift: float = 1.3,
                  top: int = 4) -> list[Finding]:
    if res.target_rate is None:
        return []
    base = res.target_rate
    out = [Finding("risk", f"Overall default rate is {_pct(base)} across {res.n_rows:,} records.", 3)]
    hot = []
    for col, table in res.target_by_category.items():
        for _, row in table[table["n"] >= min_n].iterrows():
            lift = row["target_rate"] / base if base else 0
            if lift >= min_lift:
                hot.append((lift, col, row[col], row["target_rate"], int(row["n"])))
    for lift, col, value, rate, n in sorted(hot, reverse=True)[:top]:
        out.append(Finding("risk", f"{col} = {value}: default rate {_pct(rate)}, "
                                   f"{lift:.1f}x the average (n = {n}).", 2))
    if res.segments is not None and "target_rate" in res.segments:
        seg = res.segments.sort_values("target_rate", ascending=False).iloc[0]
        out.append(Finding("risk", f"Riskiest cluster is segment {int(seg['segment'])} "
                                   f"({int(seg['n'])} records) with a default rate of "
                                   f"{_pct(seg['target_rate'])}.", 2))
    return out


def model_findings(res: AnalysisResult, material_gini_gain: float = 0.03) -> list[Finding]:
    if not res.models:
        return []
    out = []
    base = res.models.get("logistic_regression")
    challenger = res.models.get("gradient_boosting")
    if base and challenger:
        gain = challenger.gini - base.gini
        if gain >= material_gini_gain:
            text = (f"Gradient boosting improves Gini by {gain:+.3f} ({challenger.gini:.3f} vs "
                    f"{base.gini:.3f}). Worth the extra complexity only with SHAP-based "
                    "explanations and validation.")
        else:
            text = (f"Gradient boosting does not beat the baseline materially (Gini "
                    f"{challenger.gini:.3f} vs {base.gini:.3f}, difference {gain:+.3f}). "
                    "Keep the interpretable logistic regression.")
        out.append(Finding("model", text, 2))
    best = res.best_model
    drivers = ", ".join(best.importance["feature"].head(3))
    method = "SHAP" if best.importance_method == "shap" else "permutation importance"
    out.append(Finding("model", f"Main risk drivers ({best.label}, {method}): {drivers}.", 3))
    return out


def monitoring_findings(res: AnalysisResult) -> list[Finding]:
    if res.psi is None:
        return []
    out = []
    if res.score_psi is not None:
        prio = 1 if res.score_psi >= monitoring.MONITOR else 2 if res.score_psi >= monitoring.STABLE else 3
        out.append(Finding("monitoring", f"Score PSI between the development sample and the recent "
                                         f"sample is {res.score_psi:.3f} "
                                         f"({monitoring.status(res.score_psi)}).", prio))
    moved = res.psi[res.psi["psi"] >= monitoring.STABLE]
    for _, row in moved.iterrows():
        prio = 1 if row["psi"] >= monitoring.MONITOR else 2
        out.append(Finding("monitoring", f"'{row['feature']}' has shifted: PSI {row['psi']:.3f} "
                                         f"({row['status']}).", prio))
    if moved.empty:
        out.append(Finding("monitoring", "All input features are stable (PSI < 0.10).", 3))
    return out


def fairness_findings(res: AnalysisResult, gap_pp: float = 5.0) -> list[Finding]:
    if res.fairness is None or res.fairness.empty:
        return []
    out = []
    for attr, grp in res.fairness.groupby("attribute"):
        worst = grp["gap_to_max_pp"].max()
        if worst >= gap_pp:
            out.append(Finding("fairness", f"Flag rates for '{attr}' differ by up to {worst:.1f} "
                                           "percentage points between groups. Check whether a "
                                           "legitimate risk factor explains the gap.", 2))
        else:
            out.append(Finding("fairness", f"Flag rates for '{attr}' are within {gap_pp:.0f} "
                                           "percentage points across groups.", 3))
    return out


def all_findings(res: AnalysisResult) -> list[Finding]:
    return [*data_findings(res), *risk_findings(res), *model_findings(res),
            *monitoring_findings(res), *fairness_findings(res)]


def key_findings(res: AnalysisResult, n: int = 5) -> list[Finding]:
    """The top findings for the summary page: most urgent first, one per section first."""
    ranked = sorted(all_findings(res), key=lambda f: f.priority)
    picked, seen = [], set()
    for f in ranked:
        if f.section not in seen and f.priority < 3:
            picked.append(f)
            seen.add(f.section)
    for f in ranked:
        if len(picked) >= n:
            break
        if f not in picked:
            picked.append(f)
    return sorted(picked[:n], key=lambda f: f.priority)
