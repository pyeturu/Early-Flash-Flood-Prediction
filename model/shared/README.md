# Shared model code

The eight model notebooks depend on these modules. They are supporting code, rather than extra experiments.

- `forecast_data.py`: calendar, quality-valid windows, common evaluation dates, train-only scaling and scoring.
- `prepare_baseline_data.py`: the byte-preserved original feature/label readiness workflow and preprocessing factories; its historical command comment refers to the previous layout.
- `prepare_baselines.py`: the entry point for rerunning preparation from this layout: `python model/shared/prepare_baselines.py`. It explicitly supplies the project root to the preserved implementation.
- `run_sarimax.py`: per-basin training, validation selection and forward prediction.
- `run_transformer.py`: encoder, training/checkpoint selection and frozen prediction.
- `notebook_workflow.py`: frozen-model evaluation used by the new test notebooks; never fits a model.
- `compare_forecasts.py`: original aligned four-model comparison after both selections exist.
- `verify_forecasts.py`: independent checks of dates, scaling, artifact/source hashes, selection and metrics.

The signed SARIMAX/transformer source bytes were preserved during relocation. Their repository-root depth and adjacent-module imports are unchanged. Direct script commands now use `model/shared/`, for example `python model/shared/verify_forecasts.py`.
