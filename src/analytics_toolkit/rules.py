"""Simple alert rules for transactions, and a fair comparison with the models.

A rule is a list of conditions in the config that must all be true. A payment is an
alert if at least one rule applies, so every alert comes with its reason.

The rules decide how many payments get flagged. Each model may then flag exactly the
same number, because an analyst can only check so many. The question is who finds more
fraud with the same amount of work.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from scipy.stats import binomtest
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from . import modeling
from .config import Condition, DatasetConfig, Rule

RULES = "Rules"
ANOMALY = "Isolation Forest"


@dataclass
class RuleResult:
    hits: pd.DataFrame  # one bool column per rule
    alerts: pd.Series  # at least one rule applies
    per_rule: pd.DataFrame
    examples: pd.DataFrame  # alerts with the reason, most rules first
    comparison: pd.DataFrame | None = None  # needs labels
    model: str | None = None  # the recommended model
    only_rules: int | None = None  # cases the rules caught and this model missed
    only_model: int | None = None
    p_value: float | None = None


def _met(df: pd.DataFrame, c: Condition) -> pd.Series:
    """True where the condition holds. A missing value never meets a condition."""
    if c.column not in df:
        raise ValueError(f"A rule uses the column '{c.column}', which is not in the data")
    values = df[c.column]
    ok = values.notna()
    if c.min is not None:
        ok &= values >= c.min
    if c.max is not None:
        ok &= values <= c.max
    if c.any_of is not None:
        ok &= values.isin(c.any_of)
    if c.none_of is not None:
        ok &= ~values.isin(c.none_of)
    return ok


def apply_rules(df: pd.DataFrame, rules: list[Rule]) -> pd.DataFrame:
    hits = {}
    for rule in rules:
        hit = pd.Series(True, index=df.index)
        for condition in rule.when:
            hit &= _met(df, condition)
        hits[rule.name] = hit
    return pd.DataFrame(hits, index=df.index)


def _per_rule(hits: pd.DataFrame, y: pd.Series | None) -> pd.DataFrame:
    rows = []
    for name in hits:
        hit = hits[name]
        row = {"rule": name, "alerts": int(hit.sum())}
        if y is not None:
            row["cases_found"] = int(y[hit].sum())
            row["precision"] = float(y[hit].mean()) if hit.any() else None
        rows.append(row)
    return pd.DataFrame(rows)


def _examples(df: pd.DataFrame, hits: pd.DataFrame, cfg: DatasetConfig, n: int) -> pd.DataFrame:
    count = hits.sum(axis=1)
    order = count[count > 0].sort_values(ascending=False, kind="stable").index[:n]
    used = dict.fromkeys(c.column for rule in cfg.rules for c in rule.when)
    show = [*cfg.id_columns, *used, *([cfg.target] if cfg.target in df else [])]
    out = df.loc[order, [c for c in show if c in df]].copy()
    for col in out.select_dtypes("float"):  # 23.0 becomes 23 where every value is whole
        if (out[col].dropna() % 1 == 0).all():
            out[col] = out[col].astype("Int64")
    out["reason"] = ["; ".join(hits.columns[hits.loc[i]]) for i in order]
    return out.reset_index(drop=True)


def _scores_on_unseen_rows(df: pd.DataFrame, cfg: DatasetConfig, y: pd.Series, kind: str,
                           random_state: int) -> pd.Series:
    """Score every row with a model that was trained without it (5 folds)."""
    folds = StratifiedKFold(5, shuffle=True, random_state=random_state)
    features = [c for c in cfg.feature_columns() if c in df]
    scores = cross_val_predict(modeling.build_pipeline(cfg, df, kind, random_state),
                               df[features], y, cv=folds, method="predict_proba")[:, 1]
    return pd.Series(scores, index=df.index)


def evaluate(df: pd.DataFrame, cfg: DatasetConfig, model_kinds=(), recommended: str | None = None,
             anomaly_scores: pd.Series | None = None, random_state: int = 42,
             n_examples: int = 15) -> RuleResult:
    hits = apply_rules(df, cfg.rules)
    alerts = hits.any(axis=1)
    y = (df[cfg.target] == cfg.positive_label).astype(int) if cfg.target in df else None
    result = RuleResult(hits, alerts, _per_rule(hits, y), _examples(df, hits, cfg, n_examples))
    n = int(alerts.sum())
    if y is None or n == 0:
        return result

    flagged = {RULES: alerts}
    if anomaly_scores is not None:
        flagged[ANOMALY] = _top(anomaly_scores, n)
    for kind in model_kinds:
        flagged[modeling.MODEL_NAMES[kind]] = _top(_scores_on_unseen_rows(df, cfg, y, kind, random_state), n)
    result.comparison = pd.DataFrame([
        {"method": name, "alerts": int(f.sum()), "cases_found": int(y[f].sum()),
         "precision": float(y[f].mean()), "recall": float(y[f].sum() / y.sum())}
        for name, f in flagged.items()])
    if recommended in model_kinds:
        result.model = modeling.MODEL_NAMES[recommended]
        model, fraud = flagged[result.model], y == 1
        result.only_rules = int((fraud & alerts & ~model).sum())
        result.only_model = int((fraud & model & ~alerts).sum())
        # Exact McNemar test: is the difference larger than chance would explain?
        differ = result.only_rules + result.only_model
        result.p_value = float(binomtest(result.only_model, differ).pvalue) if differ else 1.0
    return result


def _top(scores: pd.Series, n: int) -> pd.Series:
    return scores.rank(method="first", ascending=False) <= n
