"""Management report as PDF (fpdf2): key findings first, evidence after."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
from fpdf import FPDF

from . import charts
from .findings import all_findings, key_findings
from .pipeline import AnalysisResult
from .report import SECTION_TITLES, _fmt, report_title

INK, MUTED, ACCENT, RULE = (25, 25, 25), (102, 102, 102), (31, 78, 121), (220, 220, 220)
PRIORITY = {1: "Act now", 2: "Review", 3: "Info"}


def _latin1(text: str) -> str:
    """Core PDF fonts are Latin-1 only; replace the few typographic characters we use."""
    for a, b in {"\u2013": "-", "\u2014": "-", "\u2019": "'", "\u2264": "<=", "\u2265": ">="}.items():
        text = text.replace(a, b)
    return text.encode("latin-1", "replace").decode("latin-1")


class Report(FPDF):
    def __init__(self, title: str):
        super().__init__(format="A4")
        self.title_text = title
        self.set_margins(18, 18, 18)
        self.set_auto_page_break(True, 18)

    def header(self):
        if self.page_no() > 1:
            self.set_font("Helvetica", "", 8)
            self.set_text_color(*MUTED)
            self.cell(0, 6, _latin1(self.title_text), align="L")
            self.ln(10)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(*MUTED)
        self.cell(0, 6, f"Page {self.page_no()}", align="R")

    def h1(self, text):
        self.set_font("Helvetica", "B", 18)
        self.set_text_color(*INK)
        self.multi_cell(0, 9, _latin1(text), align="L", new_x="LMARGIN", new_y="NEXT")

    def h2(self, text):
        if self.get_y() > 240:
            self.add_page()
        self.ln(4)
        self.set_font("Helvetica", "B", 12)
        self.set_text_color(*ACCENT)
        self.cell(0, 8, _latin1(text), new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(*RULE)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(2)

    def para(self, text, size=9.5, color=INK, style=""):
        self.set_font("Helvetica", style, size)
        self.set_text_color(*color)
        self.multi_cell(0, 5, _latin1(text), align="L", new_x="LMARGIN", new_y="NEXT")

    def bullet(self, text, tag: str | None = None):
        self.set_font("Helvetica", "B" if tag else "", 8 if tag else 9.5)
        self.set_text_color(*(ACCENT if tag else INK))
        self.cell(18 if tag else 5, 5, _latin1(tag or "-"))
        self.set_font("Helvetica", "", 9.5)
        self.set_text_color(*INK)
        self.multi_cell(0, 5, _latin1(text), align="L", new_x="LMARGIN", new_y="NEXT")
        self.ln(0.8)

    def keep_together(self, height: float):
        """Start a new page if a block of this height would be split."""
        if self.will_page_break(height):
            self.add_page()

    def data_table(self, df: pd.DataFrame, max_rows: int = 15):
        if df is None or df.empty:
            return
        df = df.head(max_rows)
        self.keep_together(5.6 * (len(df) + 2))
        self.set_font("Helvetica", "", 8)
        self.set_text_color(*INK)
        with self.table(borders_layout="HORIZONTAL_LINES", line_height=5.2,
                        text_align="LEFT", first_row_as_headings=True) as t:
            t.row([_latin1(str(c)) for c in df.columns])
            for r in df.itertuples(index=False):
                t.row([_latin1("" if pd.isna(v) else _fmt(v))
                       for v in r])
        self.ln(2)

    def image_buf(self, buf, w=None):
        if self.get_y() > 200:
            self.add_page()
        self.image(buf, w=w or (self.w - self.l_margin - self.r_margin))
        self.ln(2)


def build_pdf(res: AnalysisResult) -> Report:
    cfg = res.config
    title = report_title(res)
    pdf = Report(title)
    pdf.add_page()
    pdf.h1(title)
    pdf.para(f"{date.today():%d %B %Y}  |  {res.n_rows:,} records  |  generated with "
             "analytics-toolkit", size=8.5, color=MUTED)
    pdf.ln(3)

    # Headline numbers
    best = res.best_model
    tiles = [("Records checked", f"{res.n_rows:,}"),
             (f"{cfg.target_name.capitalize()} rate", f"{res.target_rate:.1%}" if res.target_rate is not None else "-"),
             ("High-severity data issues", str(int((res.issues["severity"] == "high").sum()))),
             ("Gini (test set)", f"{best.gini:.3f}" if best else "-")]
    w = (pdf.w - pdf.l_margin - pdf.r_margin) / len(tiles)
    y = pdf.get_y()
    for i, (label, value) in enumerate(tiles):
        pdf.set_xy(pdf.l_margin + i * w, y)
        pdf.set_font("Helvetica", "B", 16)
        pdf.set_text_color(*INK)
        pdf.cell(w, 8, value)
        pdf.set_xy(pdf.l_margin + i * w, y + 8)
        pdf.set_font("Helvetica", "", 8)
        pdf.set_text_color(*MUTED)
        pdf.cell(w, 5, _latin1(label))
    pdf.set_xy(pdf.l_margin, y + 17)

    pdf.h2("Key findings")
    for f in key_findings(res):
        pdf.bullet(f.text, PRIORITY[f.priority])

    findings = all_findings(res)
    for section, heading in SECTION_TITLES.items():
        items = [f for f in findings if f.section == section]
        if not items:
            continue
        pdf.h2(heading)
        for f in items:
            pdf.bullet(f.text)
        if section == "data":
            pdf.data_table(res.issues[["check", "column", "severity", "message"]], 12)
        elif section == "risk":
            hot = _riskiest_categories(res)
            if not hot.empty:
                pdf.image_buf(charts.hbar(hot["label"], hot["target_rate"],
                                          f"{cfg.target_name.capitalize()} rate of the riskiest groups",
                                          ref=res.target_rate))
            if res.segments is not None:
                pdf.keep_together(5.6 * (len(res.segments) + 3))
                pdf.para("Segments (k-means on numeric features; medians):", size=8.5, color=MUTED)
                pdf.data_table(res.segments.round(3))
        elif section == "model":
            pdf.data_table(res.comparison)
            pdf.data_table(res.decisions)
            pdf.image_buf(charts.roc_chart(res.models), w=95)
            imp = best.importance.head(8)
            method = "mean |SHAP|" if best.importance_method == "shap" else "permutation importance"
            pdf.image_buf(charts.hbar(imp["feature"], imp["importance"],
                                      f"Risk drivers, {best.label} ({method})", fmt="{:.3f}"))
        elif section == "calibration":
            pdf.image_buf(charts.grade_chart(res.bands, cfg.target_name))
            pdf.data_table(res.bands.round(3))
        elif section == "anomaly":
            pdf.keep_together(5.6 * 13)
            pdf.para("Most unusual records (highest anomaly score first):", size=8.5, color=MUTED)
            top = res.anomalies.top
            keep = list(top.columns[:6]) + ([cfg.target] if cfg.target in top else [])
            pdf.data_table(top[list(dict.fromkeys(keep))], 10)
        elif section == "rules":
            pdf.data_table(res.rules.per_rule)
            table = res.rules.comparison
            if table is not None:
                pdf.image_buf(charts.hbar(table["method"], table["cases_found"],
                                          f"{cfg.target_name.capitalize()} cases found with "
                                          f"{table['alerts'].iloc[0]} alerts each", fmt="{:.0f}"))
                pdf.data_table(table)
            pdf.keep_together(5.6 * 9)
            pdf.para("Alerts and their reasons (most rules first):", size=8.5, color=MUTED)
            examples = res.rules.examples
            pdf.data_table(examples[[*[c for c in cfg.id_columns if c in examples], "reason"]], 6)
        elif section == "monitoring":
            pdf.image_buf(charts.psi_chart(res.psi))
        elif section == "fairness":
            pdf.para(f"Share flagged as risky (score >= {res.threshold:.2f}) per group. A gap is "
                     "a signal to investigate, not proof of discrimination.", size=8.5, color=MUTED)
            pdf.data_table(res.fairness.round(3), 20)

    pdf.h2("Method and limits")
    method = "Checks describe the raw data; everything after them uses the cleaned data."
    if res.models:
        method += (" Models share one stratified 70/30 split. The model is chosen by 5-fold "
                   "cross-validation on the training part (cv_gini); the test part only reports "
                   "the result. Protected attributes are not model inputs.")
    if res.bands is not None:
        method += (" Rating grades cut the test-set scores into equal-sized groups "
                   "(A = lowest risk); calibration compares the mean predicted probability with "
                   "the observed rate per decile (Hosmer-Lemeshow test).")
    if res.anomalies is not None:
        method += (" The anomaly score comes from an Isolation Forest trained without labels; "
                   "labels are used only to measure how many flagged records were real cases.")
    if res.rules is not None and res.rules.comparison is not None:
        method += (" For the rule comparison every method flags the same number of records. "
                   "The two models score only records they were not trained on (5 folds).")
    pdf.para(method, size=8.5)
    pdf.para("Gini = 2 x AUC - 1; KS is the "
             "maximum distance between the score distributions of positive and negative cases. "
             "PSI compares the development sample with a more recent sample; thresholds 0.10 and "
             "0.25 are industry rules of thumb, not regulatory limits. Results are a first "
             "screening and do not replace independent model validation.", size=8.5)
    return pdf


def _riskiest_categories(res: AnalysisResult, min_n: int = 30, top: int = 8) -> pd.DataFrame:
    rows = []
    for col, table in res.target_by_category.items():
        for _, r in table[table["n"] >= min_n].iterrows():
            rows.append({"label": f"{col} = {r[col]}", "target_rate": r["target_rate"]})
    return (pd.DataFrame(rows, columns=["label", "target_rate"])
            .sort_values("target_rate", ascending=False).head(top))


def write_pdf(res: AnalysisResult, path: str | Path) -> Path:
    path = Path(path)
    build_pdf(res).output(str(path))
    return path
