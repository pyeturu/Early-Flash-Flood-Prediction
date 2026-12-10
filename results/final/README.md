# Final figures

This folder brings together **35 unique figures** from the saved dataset analysis and model results. It includes plots saved only inside notebooks. No data were reprocessed and no models were retrained. Original figures and notebooks remain in their existing folders.

Start with [the four-model test comparison](02_model_performance/03_four_model_comparison/test_metric_comparison.png). It compares persistence, Ridge (shown as Regression), SARIMAX and the transformer on the same 12,051 test basin-days across 17 basins. Training covers 2015–2020, validation 2021–2022 and testing 2023–2024.

| Model | Test MAE (mm/day) | Test RMSE (mm/day) |
| --- | ---: | ---: |
| Persistence | 0.456888 | 2.653818 |
| Ridge regression | 0.624518 | 2.331075 |
| SARIMAX | 0.379883 | 2.660259 |
| Transformer | 0.342204 | 2.243015 |

The values come from [model_metrics_common_dates.csv](model_metrics_common_dates.csv). Older baseline figures in `01_original_baseline_scores` use the original baseline coverage; their scores should not be mixed with the common-date comparison. The Ridge validation plots concern 2021–2022, not the test years.

The dataset figures cover successive stages: the original three basins in 1990–2014, NOAA date cross-checking, basin expansion and the recent 2015–2024 study. The initial 95th-percentile high-flow plot is exploratory: its threshold was computed across the displayed historical period and is not a predictive or physical flood threshold. NOAA county/date matches and high-flow days do not verify flash floods in a basin.

Reported-event classification figures are kept in their own folder because their target and metrics differ from discharge regression. The four-model results remain an exploratory extension because the test years had already been inspected in the earlier baseline study. Improved discharge metrics do not establish flood-warning skill.

[figure_index.csv](figure_index.csv) records every source file or notebook output and a SHA-256 hash. Byte-identical plots are stored once; multiple source rows can point to the same figure. Files with different rendering bytes are retained separately.

The new model notebooks are [SARIMAX training](../../model/sarimax/09_train.ipynb) and [transformer training](../../model/transformer/09_train.ipynb). Their saved outputs can be viewed without retraining; rerunning requires the existing project code, local inputs and fitted artifacts.

## Figure catalog

### 01_dataset_analysis/01_initial_three_basins

- [03 visualize caravan cell 06 plot 02](01_dataset_analysis/01_initial_three_basins/03_visualize_caravan_cell_06_plot_02.png)
- [03 visualize caravan cell 06 plot 03](01_dataset_analysis/01_initial_three_basins/03_visualize_caravan_cell_06_plot_03.png)
- [03 visualize caravan cell 06 plot 04](01_dataset_analysis/01_initial_three_basins/03_visualize_caravan_cell_06_plot_04.png)
- [03 visualize caravan cell 06 plot 05](01_dataset_analysis/01_initial_three_basins/03_visualize_caravan_cell_06_plot_05.png)
- [03 visualize caravan cell 06 plot 06](01_dataset_analysis/01_initial_three_basins/03_visualize_caravan_cell_06_plot_06.png)
- [03 visualize caravan cell 06 plot 07](01_dataset_analysis/01_initial_three_basins/03_visualize_caravan_cell_06_plot_07.png)
- [average monthly discharge 1990 2014](01_dataset_analysis/01_initial_three_basins/average_monthly_discharge_1990_2014.png)
- [camels 01411300 discharge](01_dataset_analysis/01_initial_three_basins/camels_01411300_discharge.png)
- [camels 01411300 distribution](01_dataset_analysis/01_initial_three_basins/camels_01411300_distribution.png)
- [camels 05495500 discharge](01_dataset_analysis/01_initial_three_basins/camels_05495500_discharge.png)
- [camels 05495500 distribution](01_dataset_analysis/01_initial_three_basins/camels_05495500_distribution.png)
- [camels 14182500 discharge](01_dataset_analysis/01_initial_three_basins/camels_14182500_discharge.png)
- [camels 14182500 distribution](01_dataset_analysis/01_initial_three_basins/camels_14182500_distribution.png)
- [high flow events over time 1990 2014](01_dataset_analysis/01_initial_three_basins/high_flow_events_over_time_1990_2014.png)

### 01_dataset_analysis/02_noaa_crosscheck

- [noaa flood high flow comparison](01_dataset_analysis/02_noaa_crosscheck/noaa_flood_high_flow_comparison.png)

### 01_dataset_analysis/03_basin_expansion

- [training basin associations](01_dataset_analysis/03_basin_expansion/training_basin_associations.png)
- [training pre event rainfall](01_dataset_analysis/03_basin_expansion/training_pre_event_rainfall.png)

### 01_dataset_analysis/04_recent_2015_2024

- [recent initial associations](01_dataset_analysis/04_recent_2015_2024/recent_initial_associations.png)
- [recent pre event conditions](01_dataset_analysis/04_recent_2015_2024/recent_pre_event_conditions.png)
- [reported event starts](01_dataset_analysis/04_recent_2015_2024/reported_event_starts.png)

### 02_model_performance/01_original_baseline_scores

- [discharge baseline metrics](02_model_performance/01_original_baseline_scores/discharge_baseline_metrics.png)
- [regression test metrics](02_model_performance/01_original_baseline_scores/regression_test_metrics.png)

### 02_model_performance/02_ridge_validation

- [validation diagnostics cell 06 plot 02](02_model_performance/02_ridge_validation/validation_diagnostics_cell_06_plot_02.png)
- [validation diagnostics cell 08 plot 01](02_model_performance/02_ridge_validation/validation_diagnostics_cell_08_plot_01.png)
- [validation diagnostics cell 08 plot 02](02_model_performance/02_ridge_validation/validation_diagnostics_cell_08_plot_02.png)
- [validation example basin](02_model_performance/02_ridge_validation/validation_example_basin.png)
- [validation mae difference by basin](02_model_performance/02_ridge_validation/validation_mae_difference_by_basin.png)
- [validation predictions and residuals](02_model_performance/02_ridge_validation/validation_predictions_and_residuals.png)

### 02_model_performance/03_four_model_comparison

- [test metric comparison](02_model_performance/03_four_model_comparison/test_metric_comparison.png)

### 02_model_performance/04_transformer_training

- [transformer validation history](02_model_performance/04_transformer_training/transformer_validation_history.png)

### 03_reported_event_classification

- [logistic baseline walkthrough cell 06 plot 02](03_reported_event_classification/logistic_baseline_walkthrough_cell_06_plot_02.png)
- [logistic baseline walkthrough cell 10 plot 03](03_reported_event_classification/logistic_baseline_walkthrough_cell_10_plot_03.png)
- [test confusion matrix](03_reported_event_classification/test_confusion_matrix.png)
- [validation precision recall](03_reported_event_classification/validation_precision_recall.png)
- [validation precision recall zoom](03_reported_event_classification/validation_precision_recall_zoom.png)


The model folders were reorganized after collection. Notebook paths in `figure_index.csv` record locations at collection time; originals are preserved in `archive/model_cleanup_2026-12-09.zip`. Current train/test pairs are listed in [model/README.md](../../model/README.md).
