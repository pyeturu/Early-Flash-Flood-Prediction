# Notebooks and baseline models

This folder contains next-day discharge regression and an experimental classifier of NOAA reported event starts for 17 basins over 2015–2024.

## Start here

| Notebook | Purpose |
| --- | --- |
| [Discharge training](discharge_regression/train_discharge.ipynb) | Compare Ridge regression with persistence and choose regularization using validation MAE. |
| [Discharge validation diagnostics](discharge_regression/validation_diagnostics.ipynb) | Investigate errors by basin and flow conditions using the existing model. |
| [Reported-event classification](reported_flood_classification/logistic_baseline_walkthrough.ipynb) | Fit logistic regression, choose its threshold on validation, and evaluate the frozen model on test. |

The recent study is documented in [07_recent_daily_study.ipynb](../caravan_dataset_analysis/07_recent_daily_study.ipynb), with input preparation in [08_baseline_readiness.ipynb](../caravan_dataset_analysis/08_baseline_readiness.ipynb). Notebook 06 contains the earlier data-preparation stage. The legacy basin-expansion notebook and an empty training template remain local.

## Local data and environment

The GitHub repository contains notebooks, code, fitted pipelines, and small configuration files. Generated datasets, prediction tables, plots, downloads, and temporary files stay local. The notebooks therefore require your prepared local inputs to rerun:

- `data/processed/baselines/discharge_regression_2015_2024.csv`
- `data/processed/baselines/reported_flash_flood_classification_2015_2024.csv`

The complete data-preparation workflow additionally requires the saved raw inputs, basin metadata, and earlier analysis outputs. These are not bundled in this code/model publication.

Use Python 3.12 and install the baseline dependencies from the repository root:

```bash
python -m pip install -r model/requirements.txt
```

The pinned versions match the environment used for the fitted pipelines. Model notebooks locate the repository from their working directory. The historical Caravan training notebook remains a separate earlier experiment.

## Fitted artifacts

| Model | Pipeline | Configuration |
| --- | --- | --- |
| Discharge regression | [ridge_pipeline.joblib](../results/baseline_models/discharge_regression/ridge_pipeline.joblib) | [settings.json](../results/baseline_models/discharge_regression/settings.json) |
| Reported-event classification | [logistic_regression_pipeline.joblib](../results/baseline_models/reported_flood_classification/logistic_regression_pipeline.joblib) | [selection_before_test.json](../results/baseline_models/reported_flood_classification/selection_before_test.json) |

Both serialized pipelines include fitted preprocessing. Use the predictor order from [feature_and_label_policy.json](../results/baseline_readiness/feature_and_label_policy.json). The classifier's score threshold is recorded in its configuration; scores are not calibrated physical flood probabilities. Background labels are unreported days, not verified non-floods.

Training uses 2015–2020, validation 2021–2022, and test 2023–2024. Measured predictors end on the day before the target day. No prediction-day observations or NOAA report fields are allowed as predictors.

Run preparation safeguards from the repository root:

```bash
python -m unittest discover -s tests -v
```
