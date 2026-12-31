"""Turn analysis results into plain-language findings for a management report.

Each finding is one sentence a reader can act on. Thresholds are explicit
parameters so a reviewer can see (and challenge) why something was flagged.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import calibration, decisions, fairness, modeling, monitoring
from .pipeline import AnalysisResult


@dataclass
class Finding:
    section: str  # data, risk, model, calibration, anomaly, rules, monitoring, fairness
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
        out.append(Finding("data", f"{col}: {row['message']}. Correct "
                                   "this at the source.", 1))
    if res.cleaning_log:
        out.append(Finding("data", "Before modelling: " + "; ".join(res.cleaning_log) + ".", 3))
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
    name = res.config.target_name
    out = [Finding("risk", f"Overall {name} rate is {_pct(base)} across {res.n_clean:,} records.", 3)]
    hot = []
    for col, table in res.target_by_category.items():
        for _, row in table[table["n"] >= min_n].iterrows():
            lift = row["target_rate"] / base if base else 0
            if lift >= min_lift:
                hot.append((lift, col, row[col], row["target_rate"], int(row["n"])))
    for lift, col, value, rate, n in sorted(hot, reverse=True)[:top]:
        out.append(Finding("risk", f"{col} = {value}: {name} rate {_pct(rate)}, "
                                   f"{lift:.1f}x the average (n = {n}).", 2))
    if res.segments is not None and "target_rate" in res.segments:
        seg = res.segments.sort_values("target_rate", ascending=False).iloc[0]
        out.append(Finding("risk", f"Riskiest cluster is segment {int(seg['segment'])} "
                                   f"({int(seg['n'])} records) with a {name} rate of "
                                   f"{_pct(seg['target_rate'])}.", 2))
    return out


def model_findings(res: AnalysisResult) -> list[Finding]:
    if not res.models:
        return []
    out = []
    base = res.models.get("logistic_regression")
    challenger = res.models.get("gradient_boosting")
    if base and challenger and None not in (base.cv_gini, challenger.cv_gini):
        gain = modeling.cv_gain(base, challenger)
        numbers = (f"cross-validated Gini {challenger.cv_gini:.3f} vs {base.cv_gini:.3f}, "
                   f"difference {gain:+.3f}")
        if gain >= modeling.MATERIAL_GAIN:
            text = (f"Gradient boosting beats the baseline ({numbers}). Worth the extra complexity "
                    "only with SHAP explanations and independent validation.")
        else:
            text = (f"Gradient boosting does not beat the baseline materially ({numbers}). "
                    "Keep the interpretable logistic regression.")
        out.append(Finding("model", text, 2))
    best = res.best_model
    drivers = ", ".join(best.importance["feature"].head(3))
    method = "SHAP" if best.importance_method == "shap" else "permutation importance"
    out.append(Finding("model", f"Main risk drivers ({best.label}, {method}): {drivers}.", 3))
    if res.decisions is not None:
        d, ratio = res.decisions, res.config.cost_ratio
        everyone, half, chosen = d["cost_per_100"]
        out.append(Finding("model", f"If a missed {res.config.target_name} case costs {ratio:g}x a "
                                    f"wrongly rejected one, a cut-off of {decisions.cutoff(ratio):.2f} "
                                    f"costs {chosen:.0f} units per 100 applications, against "
                                    f"{half:.0f} at 0.50 and {everyone:.0f} if everyone is "
                                    "approved. The price: it rejects "
                                    f"{d['rejected'].iloc[-1]:.0%} of applications (test set).", 2))
    return out


def calibration_findings(res: AnalysisResult, alpha: float = 0.05) -> list[Finding]:
    if res.bands is None:
        return []
    out = []
    bands, first, last = res.bands, res.bands.iloc[0], res.bands.iloc[-1]
    spread = (f"from {_pct(first['observed'])} in grade {first['grade']} to "
              f"{_pct(last['observed'])} in grade {last['grade']}")
    if calibration.is_monotonic(bands):
        out.append(Finding("calibration", f"Rating grades rank risk cleanly: the observed "
                                          f"{res.config.target_name} rate rises {spread}.", 3))
    else:
        out.append(Finding("calibration", f"Rating grades are not monotonic ({spread}, with at "
                                          "least one reversal). Merge or re-cut the grades.", 2))
    ok = res.hl_pvalue >= alpha
    verdict = ("consistent with good calibration" if ok else
               "miscalibrated beyond sampling noise; recalibrate before using the PDs")
    out.append(Finding("calibration", f"Predicted and observed rates differ by {res.ece:.1%} on "
                                      f"average across deciles; Hosmer-Lemeshow p = "
                                      f"{res.hl_pvalue:.2f}: {verdict}.", 3 if ok else 2))
    return out


def anomaly_findings(res: AnalysisResult) -> list[Finding]:
    a = res.anomalies
    if a is None:
        return []
    n = int(a.flagged.sum())
    out = [Finding("anomaly", f"Isolation Forest flags the {n} most unusual records "
                              f"({res.config.anomaly_share:.0%}) for manual review.", 2)]
    if a.precision is not None:
        out.append(Finding("anomaly", f"{_pct(a.precision)} of the flagged records are confirmed "
                                      f"{res.config.target_name} cases versus {_pct(a.base_rate)} "
                                      f"overall ({a.lift:.0f}x lift); they cover {_pct(a.recall)} "
                                      f"of all known cases, without using the labels.", 2))
    return out


def rule_findings(res: AnalysisResult, alpha: float = 0.05) -> list[Finding]:
    r = res.rules
    if r is None:
        return []
    n, name = int(r.alerts.sum()), res.config.target_name
    if r.comparison is None:
        return [Finding("rules", f"{len(res.config.rules)} alert rules flag {n} records.", 2)]
    by_method = r.comparison.set_index("method")
    own = by_method.iloc[0]
    text = (f"{len(res.config.rules)} alert rules flag {n} records and find "
            f"{own['cases_found']:.0f} {name} cases ({_pct(own['recall'])} of all known cases).")
    if not r.model:
        out = [Finding("rules", text, 2)]
    else:
        found = int(by_method.loc[r.model, "cases_found"])
        verdict = ("The difference is larger than chance would explain" if r.p_value < alpha
                   else "The difference could be chance")
        out = [Finding("rules", f"{text} With the same number of alerts, {r.model.lower()} finds "
                                f"{found}. {verdict} (p = {r.p_value:.2f}).", 2),
               Finding("rules", f"{r.only_model} cases were found only by the model and "
                                f"{r.only_rules} only by the rules. The advantage of a rule is "
                                "that every alert comes with its reason.", 3)]
    if res.config.rules_note:
        out.append(Finding("rules", res.config.rules_note, 3))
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
    if moved.empty and res.psi["psi"].notna().all():
        out.append(Finding("monitoring", "All input features are stable (PSI < 0.10).", 3))
    return out


def fairness_findings(res: AnalysisResult, gap_pp: float = 5.0, alpha: float = 0.05) -> list[Finding]:
    if res.fairness is None or res.fairness.empty:
        return []
    out = []
    for attr, grp in res.fairness.groupby("attribute", sort=False):
        test = fairness.gap_test(grp)
        if test is None:
            out.append(Finding("fairness", f"'{attr}': too few test cases in at least one group "
                                           f"(minimum {fairness.MIN_GROUP}) for a fair comparison.", 3))
            continue
        gap, p = test
        big = grp[grp["n"] >= fairness.MIN_GROUP]
        low, high = big["observed_rate"].min(), big["observed_rate"].max()
        text = f"'{attr}' is not a model input. Flag rates differ by {gap:.1f} percentage points"
        if gap >= gap_pp and p < alpha:
            out.append(Finding("fairness", f"{text}, unlikely to be chance alone (p = {p:.3f}). Observed "
                                           f"{res.config.target_name} rates range from {_pct(low)} to "
                                           f"{_pct(high)}. Check which features act as a proxy.", 2))
        else:
            out.append(Finding("fairness", f"{text}; no clear difference (p = {p:.2f}).", 3))
    return out


def all_findings(res: AnalysisResult) -> list[Finding]:
    return [*data_findings(res), *risk_findings(res), *model_findings(res),
            *calibration_findings(res), *anomaly_findings(res), *rule_findings(res),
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
