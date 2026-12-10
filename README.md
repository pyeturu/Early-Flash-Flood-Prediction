# Early Flash Flood Prediction: River Discharge and Reported Flood Conditions

This project began with three river basins and developed into a 17-basin study of daily discharge and conditions around reported flash floods. We used historical weather, previous river flow and catchment attributes to predict the next day's mean discharge. NOAA Storm Events reports provided a separate source of evidence for investigating flood dates and preceding conditions.

**Main result:** a small transformer with a learned correction to persistence reduced test MAE by **25.1%** and RMSE by **15.5%** compared with persistence on the same 12,051 test basin-days. These are daily discharge forecasting results; they do not establish an operational flash-flood warning system.

**Team:** Pranav Yeturu and Sai Kiran Paruchuri.

## Project progress by week

Notebook prefixes identify project weeks: `01` means Week 1, `02` means Week 2, and so on through `10`. The model folders use `09_train.ipynb` for training and validation work and `10_test.ipynb` for final evaluation.

### Week 1 — Load the initial data

Loaded the selected Caravan files for three basins:

| Basin | Location |
| --- | --- |
| Tuckahoe River | New Jersey |
| Bear Creek | Illinois |
| Little North Santiam River | Oregon |

We combined basin ID, date, discharge, rainfall and temperature into a daily table for the initial 1990–2014 study.

Notebook: [01_load_caravan_data.ipynb](caravan_dataset_analysis/01_load_caravan_data.ipynb).

### Week 2 — Explore data quality and distributions

Checked dimensions, descriptive statistics, missing observations, relationships between variables and monthly flow patterns. We distinguished unavailable measurements from genuine zero flow and identified differences in discharge ranges between basins.

Notebook: [02_explore_dataset.ipynb](caravan_dataset_analysis/02_explore_dataset.ipynb).

### Week 3 — Visualize discharge and high-flow periods

Created discharge time series, distribution plots and a three-basin high-flow timeline. The plots showed rare large peaks and strongly right-skewed flow distributions.

A high-flow percentile helped explore unusual discharge, but it did not identify a confirmed flash flood.

Notebook: [03_visualize_caravan.ipynb](caravan_dataset_analysis/03_visualize_caravan.ipynb).

![Initial high-flow timeline for the three basins](results/final/01_dataset_analysis/01_initial_three_basins/high_flow_events_over_time_1990_2014.png)

### Week 4 — Cross-check dates with NOAA reports

Compared high-flow dates with NOAA Flood and Flash Flood reports for the original gauge counties. We examined same-date and nearby-date overlap and retained report narratives for review.

This showed why a discharge peak alone was insufficient evidence of a flood: county reports could describe another watercourse, and an unmatched date did not prove that no flooding occurred.

Notebook: [04_crosscheck_noaa_floods.ipynb](caravan_dataset_analysis/04_crosscheck_noaa_floods.ipynb).

### Week 5 — Expand the basin cohort

Expanded the study to 17 basins using historical CAMELS-US discharge, Daymet weather and catchment attributes.

Screening used 2006–2009 report/high-flow associations, coverage and basin-size criteria, with lower-association basins retained for comparison. The basin list was fixed before later event periods were examined.

Report endpoints inside catchment boundaries improved spatial matching beyond gauge counties.

Historical notebook: `caravan_dataset_analysis/05_expand_daily_basins.ipynb`, retained locally.

The [basin-association figure](results/final/01_dataset_analysis/03_basin_expansion/training_basin_associations.png) is included in the final results.

### Week 6 — Obtain data for the recent decade

Kept the same 17 basins and moved the study to **2015–2024**.

We obtained USGS daily mean discharge and basin-average CAMELSH ERA5-Land weather, checked watershed-to-gauge mappings, converted units and aligned daily weather with a fixed local standard-time calendar.

Notebook: [06_recent_daily_basins.ipynb](caravan_dataset_analysis/06_recent_daily_basins.ipynb).

### Week 7 — Assemble the recent study and preceding conditions

Joined recent flow, weather and spatially matched NOAA Flash Flood reports.

We built preceding-day and rolling rainfall/flow features, added modeled soil moisture, and compared conditions before reported episode starts with season-matched background days using 2015–2020.

The historical basin list remained fixed; recent correlations did not determine membership.

Notebook: [07_recent_daily_study.ipynb](caravan_dataset_analysis/07_recent_daily_study.ipynb).

![Conditions before reported event starts in the recent study](results/final/01_dataset_analysis/04_recent_2015_2024/recent_pre_event_conditions.png)

### Week 8 — Prepare and audit the modeling datasets

Prepared separate discharge-regression and reported-event-classification tables.

We checked discharge quality flags, excluded incomplete inputs, screened ambiguous report evidence, deduplicated episode starts and defined chronological partitions.

Predictors ended before the target date. Current-day observations and NOAA report fields were excluded from model inputs.

Notebook: [08_baseline_readiness.ipynb](caravan_dataset_analysis/08_baseline_readiness.ipynb).

### Week 9 — Establish baselines and train forecasting models

Established persistence and Ridge regression baselines, then trained SARIMAX and small transformer candidates.

Preprocessing was learned from training data, and model choices used validation MAE.

- **Persistence:** used previous-day discharge without fitting parameters.
- **Ridge:** fitted a regularized linear regression model.
- **SARIMAX:** fitted separate basin models using discharge history and weather/seasonal predictors.
- **Transformer:** learned a correction to previous-day discharge from historical feature windows.

Training notebooks:

- [Persistence](model/persistence/09_train.ipynb)
- [Ridge](model/ridge/09_train.ipynb)
- [SARIMAX](model/sarimax/09_train.ipynb)
- [Transformer](model/transformer/09_train.ipynb)

### Week 10 — Complete evaluation and consolidate the results

Completed the transformer analysis and evaluated the frozen models on common 2023–2024 test dates.

We compared overall, per-basin and high-flow errors, separated training/testing notebooks, and collected **35 figures** into `results/final`.

Calendar, leakage, scaling and artifact checks supported the final comparison. All eight model notebooks were executed with fitting disabled when loading existing models, and the **20-test safeguard suite passed**.

Testing notebooks:

- [Persistence](model/persistence/10_test.ipynb)
- [Ridge](model/ridge/10_test.ipynb)
- [SARIMAX](model/sarimax/10_test.ipynb)
- [Transformer](model/transformer/10_test.ipynb)

## Final datasets and evaluation setup

The recent source cohort contains **62,101 basin-days** across **17 basins** during **2015–2024**.

Two tables were prepared after quality and completeness checks:

| Dataset | Prediction target | Eligible rows |
| --- | --- | ---: |
| Discharge regression | Daily mean discharge in mm/day | 61,241 |
| Reported-event classification | Screened NOAA episode-start day versus unreported background | 60,262 |

The inputs include:

- Preceding rainfall totals over 1, 3, 7 and 30 days.
- Previous discharge and its change.
- Previous temperature, snow and modeled soil moisture.
- Static terrain, soil and forest attributes.
- Seasonal variables and basin identity.

Missing discharge was not filled with zero.

### Chronological partitions

| Partition | Years | Purpose |
| --- | --- | --- |
| Training | 2015–2020 | Fit preprocessing and model parameters |
| Validation | 2021–2022 | Select model settings and checkpoints |
| Test | 2023–2024 | Evaluate frozen choices |

The four-model comparison requires **14 consecutive quality-valid feature days**, giving:

| Partition | Common eligible basin-days/windows |
| --- | ---: |
| Training | 36,715 |
| Validation | 12,071 |
| Test | 12,051 |

Persistence and Ridge were rescored on these same dates. Their original full-coverage scores are separate and should not be mixed with the final comparison.

## Models and final test results

| Model | Approach | MAE ↓ | RMSE ↓ |
| --- | --- | ---: | ---: |
| Persistence | Predict the previous day's discharge | 0.456888 | 2.653818 |
| Ridge regression | Regularized linear regression using the allowed predictors | 0.624518 | 2.331075 |
| SARIMAX | Separate basin models with autoregressive states and weather/seasonal covariates | 0.379883 | 2.660259 |
| Transformer | Historical-window encoder with a persistence correction | **0.342204** | **2.243015** |

Errors are in **mm/day**. Lower values are better.

These are rolling one-day-ahead predictions using preceding observations, rather than a two-year forecast issued at the end of 2022.

The original Ridge selection used alpha 0.1. All 68 SARIMAX candidate fits converged; annual seasonality entered through sine/cosine predictors, with no seasonal AR/MA terms.

The selected transformer used one encoder layer, four attention heads and 14 daily feature vectors. Its checkpoint was selected at epoch 19 using validation MAE.

![Test MAE and RMSE for all four models on identical dates](results/final/02_model_performance/03_four_model_comparison/test_metric_comparison.png)

### What we found

- The transformer reduced MAE by **25.1%** and RMSE by **15.5%** relative to persistence, with lower MAE in **14 of 17 basins**.
- SARIMAX lowered MAE in **11 of 17 basins**, but its overall RMSE was slightly worse than persistence. Better average absolute error did not eliminate large errors.
- Ridge improved RMSE relative to persistence but had higher MAE, showing that the preferred model depends partly on the error measure.
- High flows remained difficult. Across 405 test basin-days above basin-specific training 95th-percentile flow, transformer MAE fell from **7.328 to 5.730 mm/day** relative to persistence. Its mean bias was **−4.468 mm/day**, indicating underprediction.
- Ridge retained the lowest high-flow RMSE: **11.757**, compared with **11.907** for the transformer.

Metrics: [model_metrics_common_dates.csv](results/final/model_metrics_common_dates.csv).

Figures: [final figure catalog](results/final/README.md).

## Separate reported-event classification experiment

An experimental logistic regression baseline attempted to predict screened NOAA reported-event starts.

It detected **5 of 12** positive test basin-days and produced **691 alerts on background-labeled days**, giving:

| Metric | Result |
| --- | ---: |
| Precision | 0.72% |
| Recall | 41.67% |

These results do not support a practical flood-warning claim. Unreported background days are not verified non-flood days, and this task differs from discharge regression.

The [classification confusion matrix](results/final/03_reported_event_classification/test_confusion_matrix.png) is retained with the final figures. Historical classification notebooks are archived locally.

## Repository structure

```text
caravan_dataset_analysis/   Weekly data loading, exploration and preparation
data/raw/                  Source-data documentation and local downloads
data/processed/            Processed-data documentation and local modeling tables
model/
  persistence/             09_train.ipynb and 10_test.ipynb
  ridge/                   09_train.ipynb and 10_test.ipynb
  sarimax/                 09_train.ipynb and 10_test.ipynb
  transformer/             09_train.ipynb and 10_test.ipynb
  shared/                  Required Python implementations and safeguards
results/final/             35 figures, figure index, metric table and README
tests/                     Preparation, calendar and leakage safeguards
```

The additional `09_sarimax.ipynb` and `10_transformer.ipynb` copies in `caravan_dataset_analysis` document those numbered experiments. The four model folders are the primary training/testing workflow.

## Running the project

Use Python 3.12 and install the model environment from the repository root:

```bash
python -m pip install -r model/requirements.txt
python -W error -m unittest discover -s tests -v
```

Follow the numbered analysis notebooks, then open each model's `09_train.ipynb` before `10_test.ipynb`.

Existing frozen artifacts are loaded when available. The [model guide](model/README.md) explains the required inputs and saved results. Earlier data-preparation notebooks describe their additional readers and source inputs.

The repository contains code, documentation, notebook outputs and final figures. Complete execution also requires local prepared datasets and fitted artifacts that are not all distributed through GitHub.

## Limitations and next steps

The 2023–2024 period had already been inspected during earlier baseline work, so the added model comparison is an **exploratory extension**, not a newly untouched holdout.

The historically selected cohort and shared storm episodes limit generalization claims. Weather and soil moisture are retrospective reanalysis products, and real-time publication availability was not established. Daily averaging cannot resolve rapid flash-flood onset.

Next steps are to:

- Evaluate genuinely future periods and new basins.
- Test multiple transformer seeds.
- Improve high-flow magnitude predictions.
- Review event labels more closely.
- Use subdaily observations to investigate onset and warning lead time.

## Data sources

- [Caravan](https://github.com/kratzert/Caravan): the initial hydrological dataset and documentation.
- [USGS Water Data](https://api.waterdata.usgs.gov/docs/ogcapi/): observed discharge and monitoring-location metadata.
- [CAMELSH ERA5-Land](https://zenodo.org/records/15738931): the recent study's basin-average weather source.
- [NOAA Storm Events Database](https://www.ncei.noaa.gov/access/storm-events-database/): reported Flood and Flash Flood evidence.

The initial Caravan, historical CAMELS/Daymet and recent ERA5-Land studies use different weather inputs. Differences between stages should not be attributed to changes over time alone.