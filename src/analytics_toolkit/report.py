"""Render an AnalysisResult as a Markdown report for management."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .pipeline import AnalysisResult


def _table(df: pd.DataFrame, n: int = 10) -> str:
    if df is None or df.empty:
        return "_none_"
    return df.head(n).to_markdown(index=False) if _has_tabulate() else f"```\n{df.head(n).to_string(index=False)}\n```"


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def render_markdown(res: AnalysisResult) -> str:
    cfg = res.config
    high = int((res.issues["severity"] == "high").sum()) if not res.issues.empty else 0
    lines = [f"# Data & risk report: {cfg.name}", "",
             "## Summary", "",
             f"- Rows analysed: {res.n_rows:,}",
             f"- Data quality findings: {len(res.issues)} ({high} high severity)"]
    if res.model:
        lines.append(f"- Baseline model: AUC {res.model.auc:.3f}, Gini {res.model.gini:.3f}, "
                     f"Brier {res.model.brier:.3f}")
        top = ", ".join(res.model.importance["feature"].head(3))
        lines.append(f"- Strongest drivers: {top}")
    lines += ["", "## Data quality", "", _table(res.issues, 20), "",
              "## Column profile", "", _table(res.profile, 30)]
    if res.segments is not None:
        lines += ["", "## Segments", "", _table(res.segments)]
    if res.model:
        lines += ["", "## Model drivers (permutation importance on test set)", "",
                  _table(res.model.importance)]
    if res.fairness is not None and not res.fairness.empty:
        lines += ["", "## Group comparison", "",
                  "Share flagged as risky per group, threshold 0.5. A gap is a signal to "
                  "investigate, not proof of discrimination.", "", _table(res.fairness)]
    lines += ["", "---", "_Generated with analytics-toolkit. Baseline analysis; "
              "review before using for decisions._", ""]
    return "\n".join(lines)


def write_report(res: AnalysisResult, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"report_{res.config.name}.md"
    path.write_text(render_markdown(res), encoding="utf-8")
    res.issues.to_csv(out / f"issues_{res.config.name}.csv", index=False)
    return path
