"""Streamlit front end: pick a demo config or upload any CSV/Excel file."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from analytics_toolkit import eda, load_config, run_analysis  # noqa: E402
from analytics_toolkit.config import infer_config  # noqa: E402
from analytics_toolkit.data_io import load_table  # noqa: E402
from analytics_toolkit.findings import key_findings  # noqa: E402
from analytics_toolkit.pdf_report import build_pdf  # noqa: E402
from analytics_toolkit.report import render_markdown  # noqa: E402

CONFIGS = Path(__file__).parent / "configs"

st.set_page_config(page_title="Data Quality & Risk Analytics", layout="wide")
st.title("Data Quality & Risk Analytics Toolkit")
st.caption("Profile, check, explore, segment and model any tabular dataset.")

with st.sidebar:
    mode = st.radio("Data source", ["Demo config", "Upload file"])
    if mode == "Demo config":
        cfg_file = st.selectbox("Config", sorted(p.name for p in CONFIGS.glob("*.yaml")))
        cfg = load_config(CONFIGS / cfg_file)
        if not cfg.path or not Path(cfg.path).exists():
            st.error(f"Data file not found: {cfg.path}. See data/README.md.")
            st.stop()
        df = load_table(cfg.path)
    else:
        up = st.file_uploader("CSV, Excel or Parquet", type=["csv", "xlsx", "xls", "parquet"])
        if up is None:
            st.info("Upload a file to start.")
            st.stop()
        df = load_table(up, filename=up.name)
        target = st.selectbox("Target column (optional)", ["(none)", *df.columns])
        target = None if target == "(none)" else target
        cfg = infer_config(df, name=Path(up.name).stem, target=target)
        if target:
            cfg.positive_label = st.selectbox("Positive (risk) label", sorted(df[target].dropna().unique()))


@st.cache_data(show_spinner="Running analysis…")
def analyse(_cfg, df, key):
    return run_analysis(_cfg, df)


res = analyse(cfg, df, (cfg.name, cfg.target, str(cfg.positive_label), len(df)))

c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", f"{res.n_rows:,}")
c2.metric("Quality findings", len(res.issues))
c3.metric("High severity", int((res.issues["severity"] == "high").sum()))
c4.metric("Best Gini", f"{res.best_model.gini:.3f}" if res.best_model else "–")

if res.models:
    st.subheader("Key findings")
    for f in key_findings(res):
        st.markdown(f"- {f.text}")

tabs = st.tabs(["Profile", "Quality", "EDA", "Segments", "Models", "Stability (PSI)", "Report"])
with tabs[0]:
    st.dataframe(res.profile, width="stretch")
with tabs[1]:
    st.dataframe(res.issues, width="stretch")
with tabs[2]:
    if cfg.target:
        col = st.selectbox("Risk rate by", [c for c in cfg.categorical if c in df] or ["–"])
        if col in df:
            st.bar_chart(eda.target_rate_by_category(df, cfg, col), x=col, y="target_rate")
        st.dataframe(eda.numeric_by_target(df, cfg), width="stretch")
    else:
        st.info("Choose a target column to see risk rates.")
with tabs[3]:
    st.dataframe(res.segments, width="stretch")
with tabs[4]:
    if res.models:
        st.dataframe(res.comparison, width="stretch", hide_index=True)
        pick = st.radio("Explain model", [m.label for m in res.models.values()], horizontal=True)
        m = next(m for m in res.models.values() if m.label == pick)
        method = "mean |SHAP|" if m.importance_method == "shap" else "permutation importance"
        st.caption(f"Drivers by {method} on the test set")
        st.bar_chart(m.importance, x="feature", y="importance", horizontal=True)
        if res.fairness is not None and not res.fairness.empty:
            st.subheader("Group comparison")
            st.dataframe(res.fairness, width="stretch", hide_index=True)
    else:
        st.info("No target, no model.")
with tabs[5]:
    if res.psi is not None:
        st.metric("Score PSI", f"{res.score_psi:.3f}" if res.score_psi is not None else "–")
        st.caption("< 0.10 stable, 0.10–0.25 monitor, > 0.25 significant shift")
        st.dataframe(res.psi, width="stretch", hide_index=True)
    else:
        st.info("Set monitoring_path in the config to compare with a more recent sample.")
with tabs[6]:
    md = render_markdown(res)
    col_a, col_b = st.columns(2)
    col_a.download_button("Download report (Markdown)", md, file_name=f"report_{cfg.name}.md")
    if res.models:
        col_b.download_button("Download report (PDF)", bytes(build_pdf(res).output()),
                              file_name=f"report_{cfg.name}.pdf", mime="application/pdf")
    st.markdown(md)
