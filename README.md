# Data Quality & Risk Analytics Toolkit

[![tests](https://github.com/dsuzanska/risk-analytics-toolkit/actions/workflows/tests.yml/badge.svg)](https://github.com/dsuzanska/risk-analytics-toolkit/actions/workflows/tests.yml)

A Python toolkit that takes a table of loans or transactions, checks the data,
finds where the risk sits, compares an interpretable model with a stronger
challenger, and writes a management report as a PDF.

**Read a result first:** [report on 1,000 real loans (PDF)](docs/german_credit_report.pdf)

![Web app with the South German Credit data](docs/screenshot.png)

## Results on real data

South German Credit: 1,000 loans from 1973-1975, 30% of them bad.

| Question | Result |
|---|---|
| Does gradient boosting beat logistic regression? | No. Cross-validated Gini is 0.58 against 0.58, so the report recommends the simpler model. |
| How good is that model on unseen loans? | Gini 0.55 (AUC 0.78) on 300 test loans. |
| Are the probabilities usable? | Broadly: Hosmer-Lemeshow p = 0.09. The five rating grades are not strictly monotonic, so they would need re-cutting. |
| What does the cut-off cost? | If a missed bad loan costs 5x a rejected good one, a cut-off of 0.17 costs 53 units per 100 applications instead of 89 at 0.50. The price is a 71% rejection rate. |
| Do groups get different outcomes? | Age is not a model input, yet applicants aged 25 or younger are flagged 16 percentage points more often. Their observed bad rate is also higher (42% against 26%). |

## Fraud rules against models

On 6,000 synthetic card payments, four simple rules such as "at night, abroad, at least
3 times the usual amount" flag 123 payments and find 44 of 90 fraud cases. With the same
number of alerts, logistic regression finds 55. The rules still have a point: they need no
known fraud cases, and every alert comes with its reason.

The fraud was generated with the same traits that the rules look for, so this shows how to
compare, not how well it would work in a bank. Details: [Fraud rules](docs/fraud_rules.md),
[report (PDF)](docs/transactions_report.pdf).

## What it does

| Step | Module | Output |
|---|---|---|
| Data quality | `quality.py`, `profiling.py` | missing values, duplicates, repeated IDs, impossible values, each with a severity |
| Cleaning | `cleaning.py` | duplicates removed, impossible values set to missing, every change logged |
| Segmentation | `segmentation.py`, `eda.py` | k-means segments and risk rate per group |
| Models | `modeling.py` | logistic regression against gradient boosting: Gini, AUC, KS, Brier, drivers by SHAP |
| Decision | `decisions.py` | cost of different cut-offs |
| Calibration | `calibration.py` | rating grades, observed against predicted rate, Hosmer-Lemeshow test |
| Fairness | `fairness.py` | outcomes per group of a protected attribute, with a significance test |
| Stability | `monitoring.py` | Population Stability Index (PSI) against a later sample |
| Anomalies | `anomaly.py` | Isolation Forest for transactions, no labels needed |
| Alert rules | `rules.py` | rules from the config, compared with the models at the same number of alerts |
| Report | `findings.py`, `report.py`, `pdf_report.py` | findings in plain language with a priority, as PDF and Markdown |

## How it works and why

| Read this | To find out |
|---|---|
| [Architecture](docs/architecture.md) | the order of the steps and why it matters |
| [Models](docs/models.md) | why logistic regression and gradient boosting, and how one is chosen |
| [Metrics](docs/metrics.md) | AUC, Gini, calibration and PSI, each with an example |
| [Fraud rules](docs/fraud_rules.md) | how simple rules do against the models |
| [Reproducibility](docs/reproducibility.md) | how to get the same numbers |
| [Assumptions and limits](docs/limitations.md) | what is taken for granted and what the results do not show |

The three most important points:

- The loans are 50 years old and bad ones were heavily oversampled. The project shows a
  method. It says nothing about today's credit market.
- The model is chosen by cross-validation on the training data. The test set only reports the result.
- Age and other protected attributes are never model inputs. They are used only to
  compare outcomes between groups.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

streamlit run app.py        # web app
pytest                      # tests
PYTHONPATH=src python -m analytics_toolkit --config configs/german_credit.yaml --pdf   # writes to reports/
```

## Datasets

| Config | Data | Report |
|---|---|---|
| `german_credit.yaml` | real, open: 1,000 loans | [PDF](docs/german_credit_report.pdf) |
| `credit_risk.yaml` | synthetic loans with planted errors and a later sample with drift | [PDF](docs/credit_risk_report.pdf) |
| `transactions.yaml` | synthetic card payments with 1.5% fraud | [PDF](docs/transactions_report.pdf) |

To use your own data, copy a config and change the file path and column names. The
code stays the same. The web app also accepts a CSV or Excel upload.

Data source: South German Credit (2020). UCI Machine Learning Repository,
[doi.org/10.24432/C5QG88](https://doi.org/10.24432/C5QG88), CC BY 4.0. Column names and
labels were translated; see `scripts/download_german_credit.py`.

## Kurzfassung (Deutsch)

Python-Toolkit für Kredit- und Transaktionsdaten: prüft die Datenqualität, zeigt
Risikosegmente, vergleicht logistische Regression mit Gradient Boosting (Gini, KS,
SHAP), prüft Kalibrierung, Fairness und Stabilität (PSI) und erstellt einen
PDF-Bericht fürs Management. Bei Kartenzahlungen vergleicht es einfache Betrugsregeln mit
den Modellen. Auf 1.000 echten Krediten bringt Gradient Boosting
keinen Mehrwert, deshalb empfiehlt der Bericht das einfachere, erklärbare Modell.

## AI-Assisted Development

AI tools (ChatGPT) were used to support the development of selected analytical components, explore implementation alternatives, assist with debugging and improve documentation.

The project author was responsible for defining the analytical workflow, selecting and evaluating relevant methodologies, integrating the components and validating their outputs.

AI-generated code suggestions were reviewed and tested to ensure consistency with the intended analytical logic and expected results.

## License

Code: MIT, see [LICENSE](LICENSE). German Credit data: CC BY 4.0.
