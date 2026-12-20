# Data Quality & Risk Analytics Toolkit

One pipeline for any tabular dataset: load a CSV or Excel file, and the toolkit
profiles the columns, runs data quality checks, explores where the risk sits,
segments the records, fits an explainable baseline model and writes a report
for management.

The dataset is swappable. Everything specific to a dataset (file, target, column
types, plausibility rules, protected attributes) lives in a YAML file in
[`configs/`](configs/). The code does not change between a credit portfolio,
card transactions, HR data or sales data.

> Status: skeleton (v0.1). Works end to end on a synthetic credit dataset.

## What it does

| Step | Module | Output |
|---|---|---|
| Load | `data_io.py` | CSV (`,` or `;`), Excel, Parquet |
| Profile | `profiling.py` | type, missing share, unique values, range per column |
| Data quality | `quality.py` | findings with severity: missing values, duplicates, repeated IDs, out-of-range values, constant columns, class imbalance |
| EDA | `eda.py` | risk rate by category, medians by outcome, correlations |
| Segmentation | `segmentation.py` | k-means segments with size and risk rate |
| Model | `modeling.py` | logistic regression baseline, AUC / Gini / Brier, permutation importance; optional SHAP |
| Group comparison | `fairness.py` | flag rate per group of a protected attribute |
| Report | `report.py` | Markdown report + CSV of findings |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

pytest                                   # tests
streamlit run app.py                     # web app
PYTHONPATH=src python -m analytics_toolkit --config configs/credit_risk.yaml   # report into reports/
```

## Datasets

- `configs/credit_risk.yaml`: synthetic credit portfolio in `data/sample/`, made by
  `scripts/make_sample_data.py`, with planted quality problems.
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

## Roadmap

- [ ] Report templates per use case (credit risk, transaction anomalies, churn)
- [ ] Anomaly detection for transactions (Isolation Forest)
- [ ] Cohort and churn analysis for product data
- [ ] PDF export of the management report
- [ ] Gradient boosting model next to the baseline, with SHAP plots
- [ ] Model monitoring: population stability index (PSI) between two periods

## Kurzfassung (Deutsch)

Ein Werkzeug für beliebige Tabellendaten: Datenprofil, Datenqualitätsprüfung,
explorative Analyse, Segmentierung, ein erklärbares Basismodell und ein Bericht
fürs Management. Der Datensatz wird über eine YAML-Konfiguration ausgetauscht,
der Code bleibt gleich. Demo mit synthetischen Kreditdaten; Anbindung an den
offenen German-Credit-Datensatz (UCI) ist vorbereitet.

## License

MIT, see [LICENSE](LICENSE).
