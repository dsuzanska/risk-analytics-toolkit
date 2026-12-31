# Architecture

One function, `run_analysis` in `pipeline.py`, runs all steps in a fixed order. The
command line and the web app both call it, so they always give the same numbers.

```mermaid
flowchart TD
    CFG["configs/*.yaml"] --> P["pipeline.py"]
    DATA["CSV, Excel or Parquet"] --> P
    P --> Q["1. Check the raw data<br/>profiling.py, quality.py"]
    Q --> C["2. Clean a copy<br/>cleaning.py"]
    C --> S["3. Segments and risk per group<br/>segmentation.py, eda.py"]
    S --> M["4. Train and compare two models<br/>modeling.py"]
    M --> V["5. Check the chosen model<br/>calibration.py, decisions.py, fairness.py"]
    V --> X["6. Optional steps<br/>anomaly.py, rules.py, monitoring.py"]
    X --> R["AnalysisResult"]
    R --> F["findings.py"]
    F --> OUT["PDF, Markdown, web app"]
```

## Why the order matters

1. The quality checks see the raw file. If the data were cleaned first, the report
   would hide the errors.
2. Cleaning comes before the train/test split. A duplicate loan could otherwise
   land in both parts and make the model look better than it is.
3. The model is chosen in step 4 with training data only. Step 5 uses the test data,
   which had no say in that choice.

## Who does what

| Part | Responsibility | What it does not do |
|---|---|---|
| `configs/` | everything specific to one dataset: columns, target, valid ranges, costs | no logic |
| `config.py`, `data_io.py` | read the config and the file | no analysis |
| `pipeline.py` | calls the steps in order and collects the results in `AnalysisResult` | no calculations of its own |
| `findings.py` | turns numbers into sentences with a priority | no new numbers |
| `report.py`, `pdf_report.py`, `app.py` | show the result | no decisions about the result |

## Adding things

- **A new dataset:** copy a file in `configs/` and change the path and column names.
- **A new alert rule:** add it under `rules` in the config, as in
  `configs/transactions.yaml`. No code needed.
- **A new check on the data:** add it to `check_quality` in `quality.py`. It then
  appears in every report.
- **A new model:** add it to `MODEL_NAMES` and `_estimator` in `modeling.py`. The rule
  in `choose_model` compares exactly two models, so it has to change too.
