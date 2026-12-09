"""Recompute comparison metrics and audit the saved selection artifacts."""
from pathlib import Path
import sys, json, platform
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".analysis_dependencies"))
import numpy as np
import pandas as pd
import joblib
import torch
import statsmodels
import sklearn
from forecast_data import OUT, EXOG, load_bundle, fingerprint, dump_json, now


def run():
    bundle = load_bundle()
    frame, windows = bundle["daily"], bundle["windows"]
    expected = {"train": 36715, "validation": 12071, "test": 12051}
    assert bundle["common"].groupby("split").size().to_dict() == expected
    # Check every window directly rather than trusting its construction helper.
    dates = frame.date.to_numpy(dtype="datetime64[D]")[windows]
    basins = frame.basin.to_numpy()[windows]
    assert (np.diff(dates, axis=1) == np.timedelta64(1, "D")).all()
    assert (basins == basins[:, -1:]).all()
    assert frame.predictor_ok.to_numpy()[windows].all()
    # Feature rows are already lagged: target row D ends measurements on D-1.
    assert (windows[:, -1] == bundle["ends"]).all()
    manifest = json.loads((OUT / "comparison_manifest.json").read_text())
    assert bundle["provenance"] == manifest["input_sha256"]
    ridge_path = ROOT / "results/baseline_models/discharge_regression/ridge_pipeline.joblib"
    assert fingerprint(ridge_path) == manifest["ridge_model_sha256"]
    for path, digest in manifest["frozen_selection_sha256"].items():
        assert fingerprint(ROOT / path) == digest
    for family in ["sarimax", "transformer"]:
        selected = json.loads((OUT / family / "selection_before_test.json").read_text())
        assert selected["input_sha256"] == bundle["provenance"]
        assert fingerprint(ROOT / f"model/shared/run_{family}.py") == selected["source_sha256"]
        filename = "selected_models.joblib" if family == "sarimax" else "selected_model.pt"
        assert fingerprint(OUT / family / filename) == selected["model_sha256"]
    # Train-only transformer scaling, imputation and basin correction scales.
    pre = joblib.load(OUT / "transformer/preprocessing.joblib")
    selection = json.loads((OUT / "transformer/selection_before_test.json").read_text())
    assert fingerprint(OUT / "transformer/preprocessing.joblib") == selection["preprocessing_sha256"]
    train = frame.loc[frame.date.le("2020-12-31") & frame.predictor_ok, bundle["numeric"]]
    np.testing.assert_allclose(pre["medians"], train.median().to_numpy())
    np.testing.assert_allclose(pre["scaler"].mean_, train.mean().to_numpy(), atol=1e-12)
    np.testing.assert_allclose(pre["scaler"].var_, train.var(ddof=0).to_numpy(), atol=1e-9)
    target_train = bundle["prepared"].loc[bundle["prepared"].split.eq("train")]
    scales = target_train.groupby("basin").target_streamflow_mm_day.std().clip(lower=.1)
    np.testing.assert_allclose([pre["flow_scales"][b] for b in scales.index], scales)
    assert pre["vocabulary"] == sorted(target_train.basin.unique())
    history = pd.read_csv(OUT / "transformer/training_history.csv")
    candidate = pd.read_csv(OUT / "transformer/candidate_validation.csv")
    winner = selection["selected"]
    assert winner["layers"] == candidate.sort_values("validation_MAE").iloc[0].layers
    chosen = history.loc[(history.layers == winner["layers"]) & (history.epoch == winner["selected_epoch"])].iloc[0]
    assert abs(chosen.validation_MAE - winner["validation_MAE"]) < 1e-12
    assert abs(chosen.validation_MAE - history.loc[history.layers.eq(winner["layers"]), "validation_MAE"].min()) <= 1e-6
    # Each basin's SARIMAX choice is the best converged validation candidate.
    trials = pd.read_csv(OUT / "sarimax/candidate_validation.csv")
    assert len(trials) == 68 and trials.converged.all()
    models = joblib.load(OUT / "sarimax/selected_models.joblib")
    for basin, model in models.items():
        trial = trials.loc[trials.basin.eq(basin)].sort_values("validation_MAE").iloc[0]
        assert abs(model["validation_MAE"] - trial.validation_MAE) < 1e-12
        assert model["config"]["transform"] == trial["transform"]
        assert str(model["config"]["order"]) == trial.order
        training = frame.loc[frame.basin.eq(basin) & frame.date.le("2020-12-31"), EXOG]
        medians = training.median().to_numpy()
        raw = training.to_numpy(); raw = np.where(np.isfinite(raw), raw, medians)
        np.testing.assert_allclose(model["medians"], medians)
        np.testing.assert_allclose(model["scaler"].mean_, raw.mean(axis=0))
        np.testing.assert_allclose(model["scaler"].var_, raw.var(axis=0))
    # Independently compute scores, shared keys, actuals, baseline parity and tail groups.
    metrics = pd.read_csv(OUT / "comparison_metrics.csv")
    flow_metrics = pd.read_csv(OUT / "comparison_by_flow_group.csv")
    basin_metrics = pd.read_csv(OUT / "comparison_by_basin.csv")
    names = ["Persistence", "Regression", "SARIMAX", "Transformer"]
    thresholds = target_train.groupby("basin").target_streamflow_mm_day.quantile(.95)
    for split in ["validation", "test"]:
        predictions = pd.read_csv(OUT / f"{split}_common_predictions.csv", parse_dates=["date"])
        reference = bundle["common"].loc[bundle["common"].split.eq(split)]
        merged = predictions.merge(reference[["basin", "date", "target", "streamflow_previous_day"]],
                                   on=["basin", "date"], validate="one_to_one")
        assert len(merged) == len(reference) == expected[split]
        assert predictions.basin.nunique() == 17 and not predictions.duplicated(["basin", "date"]).any()
        assert np.isfinite(predictions[["actual"] + names]).all().all()
        np.testing.assert_allclose(merged.actual, merged.target)
        np.testing.assert_allclose(merged.Persistence, merged.streamflow_previous_day)
        np.testing.assert_allclose(predictions.training_95th_percentile, predictions.basin.map(thresholds))
        for name in names:
            error = predictions[name].to_numpy() - predictions.actual.to_numpy()
            row = metrics.loc[metrics.split.eq(split) & metrics.model.eq(name)].iloc[0]
            np.testing.assert_allclose([row.MAE, row.RMSE, row.mean_bias],
                [np.mean(np.abs(error)), np.sqrt(np.mean(error**2)), np.mean(error)], atol=1e-12)
            for column, table in [("basin", basin_metrics), ("flow_group", flow_metrics)]:
                for key, group in predictions.groupby(column):
                    e = group[name].to_numpy() - group.actual.to_numpy()
                    r = table.loc[table.split.eq(split) & table.model.eq(name) & table[column].eq(key)].iloc[0]
                    assert r.rows == len(group)
                    np.testing.assert_allclose([r.MAE, r.RMSE], [np.abs(e).mean(), np.sqrt((e**2).mean())], atol=1e-12)
        if split == "test":
            original = pd.read_csv(ROOT / "results/baseline_models/discharge_regression/test_predictions.csv", parse_dates=["date"])
            parity = predictions.merge(original, on=["basin", "date"], validate="one_to_one", suffixes=("", "_old"))
            assert len(parity) == expected[split]
            np.testing.assert_allclose(parity.Regression, parity.ridge_prediction, atol=1e-10)
            np.testing.assert_allclose(parity.Persistence, parity.persistence_prediction, atol=1e-10)
            np.testing.assert_allclose(parity.actual, parity.actual_old, atol=1e-10)
        else:
            ordered = predictions[["basin", "date"]].merge(reference, on=["basin", "date"], validate="one_to_one")
            original = np.maximum(joblib.load(ridge_path).predict(ordered[bundle["features"]]), 0)
            np.testing.assert_allclose(predictions.Regression, original, atol=1e-10)
    report = {"verified_utc": now(), "checks": "calendar, chronology, training-only scaling, frozen selection/model/input/source hashes, candidate selection, independent overall/basin/tail metrics, original baseline prediction parity",
        "common_rows": expected, "basins": 17, "all_sarimax_fits_converged": 68,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "scikit_learn": sklearn.__version__, "statsmodels": statsmodels.__version__, "torch": torch.__version__},
        "output_sha256": {str(p.relative_to(OUT)): fingerprint(p) for p in sorted(OUT.rglob("*.csv"))}}
    dump_json(OUT / "verification.json", report)
    print("Verified all saved metrics, 17 basins, validation=12,071 and test=12,051 common rows; frozen artifacts and train-only scaling match.")
    return report


if __name__ == "__main__": run()
