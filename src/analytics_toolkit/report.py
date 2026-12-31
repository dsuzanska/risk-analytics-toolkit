"""Render an AnalysisResult as a Markdown report (the PDF lives in pdf_report.py)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .findings import all_findings, key_findings
from .pipeline import AnalysisResult

SECTION_TITLES = {"data": "Data quality", "risk": "Where the risk sits", "model": "Models",
                  "calibration": "Calibration and rating grades",
                  "anomaly": "Unusual records (anomaly detection)",
                  "rules": "Alert rules compared with the models",
                  "monitoring": "Stability (PSI)", "fairness": "Group comparison"}
REPORT_TITLES = {"credit_risk": "Credit risk data & model review",
                 "transactions": "Transaction screening review",
                 "generic": "Data & risk report"}


def report_title(res: AnalysisResult) -> str:
    return f"{REPORT_TITLES.get(res.config.report_template, REPORT_TITLES['generic'])}: {res.config.label}"


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:,.0f}" if v.is_integer() and abs(v) >= 10 else f"{v:.3f}"
    return str(v)


def _table(df: pd.DataFrame | None, n: int = 10) -> str:
    if df is None or df.empty:
        return "_none_"
    df = df.head(n)
    header = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join("" if pd.isna(v) else _fmt(v)
                              for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([header, sep, *rows])


def render_markdown(res: AnalysisResult) -> str:
    lines = [f"# {report_title(res)}", "", "## Key findings", ""]
    lines += [f"{i}. {f.text}" for i, f in enumerate(key_findings(res), 1)]
    findings = all_findings(res)
    for section, title in SECTION_TITLES.items():
        items = [f for f in findings if f.section == section]
        if not items:
            continue
        lines += ["", f"## {title}", ""] + [f"- {f.text}" for f in items]
        if section == "data":
            lines += ["", _table(res.issues, 20)]
        elif section == "risk" and res.segments is not None:
            lines += ["", "Segments (k-means, medians per segment):", "", _table(res.segments)]
        elif section == "model":
            lines += ["", _table(res.comparison), "",
                      "cv_* = 5-fold cross-validation on the training data; other columns = test set."]
            if res.decisions is not None:
                lines += ["", _table(res.decisions)]
            lines += ["", "Drivers of the best model:", "",
                      _table(res.best_model.importance)]
        elif section == "calibration":
            lines += ["", _table(res.bands)]
        elif section == "anomaly":
            lines += ["", "Most unusual records:", "", _table(res.anomalies.top)]
        elif section == "rules":
            lines += ["", _table(res.rules.per_rule)]
            if res.rules.comparison is not None:
                lines += ["", "Same number of alerts for every method:", "",
                          _table(res.rules.comparison)]
            lines += ["", "Examples with the reason for the alert:", "",
                      _table(res.rules.examples)]
        elif section == "monitoring":
            lines += ["", _table(res.psi, 20)]
        elif section == "fairness":
            lines += ["", "Share flagged as risky per group "
                          f"(score >= {res.threshold:.2f}, test set). A gap is a "
                          "signal to investigate, not proof of discrimination.", "",
                      _table(res.fairness, 20)]
    lines += ["", "## Appendix: column profile", "", _table(res.profile, 40),
              "", "---", "_Generated with analytics-toolkit. Baseline analysis; "
              "review before using for decisions._", ""]
    return "\n".join(lines)


def write_report(res: AnalysisResult, out_dir: str | Path, pdf: bool = False) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"report_{res.config.name}.md"
    path.write_text(render_markdown(res), encoding="utf-8")
    res.issues.to_csv(out / f"issues_{res.config.name}.csv", index=False)
    if pdf:
        from .pdf_report import write_pdf
        write_pdf(res, out / f"report_{res.config.name}.pdf")
    return path
