# Data

- `open/german_credit.csv`: **real data.** South German Credit (UPDATE), 1,000 loans from
  1973-1975, UCI Machine Learning Repository, <https://doi.org/10.24432/C5QG88>, licence
  CC BY 4.0. Made by `scripts/download_german_credit.py`, which translates column names,
  replaces codes with labels, and adds an ID, an age group and the flag `bad_credit`.
- `sample/credit_sample.csv`: synthetic loans from `scripts/make_sample_data.py`, with planted
  problems (missing income, age 150, negative amounts, duplicates).
- `sample/credit_sample_recent.csv`: a later synthetic quarter (`--recent`) with lower incomes,
  larger loans and more unemployment, used for the PSI check.
- `sample/transactions_sample.csv`: synthetic card transactions from
  `scripts/make_transactions.py`, with 1.5% fraud and planted problems (negative amounts,
  hour 25, missing categories, duplicates).
