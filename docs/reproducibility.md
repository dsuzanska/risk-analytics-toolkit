# How to get the same numbers

You need Python 3.12 or newer. GitHub Actions runs the tests on 3.12 and 3.13.

```bash
git clone https://github.com/dsuzanska/risk-analytics-toolkit.git
cd risk-analytics-toolkit
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest
```

`tests/test_reproducibility.py` compares a fresh run with the numbers in the README. If a
result changes, this test fails.

## Create the reports again

```bash
export PYTHONPATH=src
python -m analytics_toolkit --config configs/german_credit.yaml --pdf
python -m analytics_toolkit --config configs/credit_risk.yaml --pdf
python -m analytics_toolkit --config configs/transactions.yaml --pdf
```

The files appear in `reports/`. The PDF shows the date of the run, so the file is never
identical byte for byte. The numbers in it should be.

## Create the data again

The data is already in the repository. These scripts show where it comes from:

```bash
python scripts/download_german_credit.py       # needs internet, downloads from UCI
python scripts/make_sample_data.py             # synthetic loans
python scripts/make_sample_data.py --recent    # the later sample for PSI
python scripts/make_transactions.py            # synthetic card payments
```

Afterwards `git status` should show no changes in `data/`.

## What is fixed

| Source of variation | How it is fixed |
|---|---|
| Library versions | the libraries used directly are pinned in `requirements.txt` |
| Train/test split, cross-validation, gradient boosting, k-means, Isolation Forest | random seed 42 |
| Synthetic data | one fixed seed per file, set in the scripts |
| Settings | in `configs/`, not typed in by hand |

Libraries that these libraries install themselves are not pinned. Different processors can
also change the last decimals. The test therefore allows a difference of 0.01.
