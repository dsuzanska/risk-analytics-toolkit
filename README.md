# Data Quality & Risk Analytics Toolkit

One pipeline for any tabular dataset: load a CSV or Excel file, and the toolkit
profiles the columns, runs data quality checks, explores where the risk sits,
segments the records, fits an explainable baseline model and writes a report
for management.

The dataset is swappable. Everything specific to a dataset (file, target, column
types, plausibility rules, protected attributes) lives in a YAML file in
[`configs/`](configs/). The code does not change between a credit portfolio,
card transactions, HR data or sales data.

> Status: v0.2. Works end to end on a synthetic credit dataset.
> **Sample output:** [credit risk report (PDF)](docs/credit_risk_report.pdf)

## What it does

| Step | Module | Output |
|---|---|---|
| Load | `data_io.py` | CSV (`,` or `;`), Excel, Parquet |
| Profile | `profiling.py` | type, missing share, unique values, range per column |
| Data quality | `quality.py` | findings with severity: missing values, duplicates, repeated IDs, out-of-range values, constant columns, class imbalance |
| EDA | `eda.py` | risk rate by category, medians by outcome, correlations |
| Segmentation | `segmentation.py` | k-means segments with size and risk rate |
| Models | `modeling.py` | logistic regression baseline vs. gradient boosting challenger on the same split: AUC, Gini, KS, Brier; drivers via SHAP (permutation importance if SHAP is missing) |
| Stability | `monitoring.py` | Population Stability Index (PSI) per feature and for the model score, against a more recent sample |
| Group comparison | `fairness.py` | flag rate per group of a protected attribute |
| Findings | `findings.py` | plain-language findings with priority (act now / review / info), thresholds as parameters |
| Report | `report.py`, `pdf_report.py` | Markdown report, CSV of findings, PDF management report with charts |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

pytest                                   # tests
streamlit run app.py                     # web app
PYTHONPATH=src python -m analytics_toolkit --config configs/credit_risk.yaml --pdf   # reports/ (Markdown + PDF)
```

## Datasets

- `configs/credit_risk.yaml`: synthetic credit portfolio in `data/sample/`, made by
  `scripts/make_sample_data.py`, with planted quality problems, plus a later
  quarter (`--recent`: lower incomes, larger loans) for the PSI check.
- `configs/german_credit.yaml`: the open Statlog German Credit dataset
  (UCI, CC BY 4.0). Run `python scripts/download_german_credit.py` first.

Add your own: copy a config, set `path`, `target` and the column lists. In the
web app you can also upload a file directly; column types are then inferred.

## Project layout

```
app.py                     Streamlit front end
configs/                   one YAML per dataset
data/sample/               synthetic demo data
scripts/                   data generation and download
src/analytics_toolkit/     the package (no Streamlit inside)
tests/                     pytest
```

## Reading the model comparison

A challenger only replaces the baseline if it gains materially (default: +0.03 Gini)
*and* can be explained. On the synthetic data, gradient boosting does not beat the
logistic regression, so the report recommends keeping the simpler model. PSI uses the
common credit-risk rule of thumb: < 0.10 stable, 0.10-0.25 monitor, > 0.25 significant
shift. These are conventions, not regulatory limits.

## Roadmap

- [x] PDF management report with findings
- [x] Gradient boosting challenger with SHAP explanations
- [x] Population stability index (PSI) for features and scores
- [ ] Report templates per use case (credit risk, transaction anomalies, churn)
- [ ] Anomaly detection for transactions (Isolation Forest)
- [ ] Cohort and churn analysis for product data
- [ ] Calibration check and score bands (rating grades)

## Kurzfassung (Deutsch)

Ein Werkzeug für beliebige Tabellendaten: Datenprofil, Datenqualitätsprüfung,
explorative Analyse, Segmentierung, logistische Regression als Basismodell gegen
Gradient Boosting (mit SHAP-Erklärungen), Stabilitätsmonitoring per PSI und ein
PDF-Bericht mit Kernaussagen fürs Management. Der Datensatz wird über eine YAML-Konfiguration ausgetauscht,
der Code bleibt gleich. Demo mit synthetischen Kreditdaten; Anbindung an den
offenen German-Credit-Datensatz (UCI) ist vorbereitet.

## License

MIT, see [LICENSE](LICENSE).
