"""Frozen-model evaluation used by the four train/test notebook pairs."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from forecast_data import ROOT, OUT, load_bundle, score, fingerprint, dump_json

RUNS = ROOT / "results/model_notebooks"
RIDGE_FOLDER = ROOT / "results/baseline_models/discharge_regression"
LABELS = {"persistence": "Persistence", "ridge": "Ridge", "sarimax": "SARIMAX", "transformer": "Transformer"}


def validation_report(bundle, prediction, model_name):
    """Score validation only; caller supplies its frozen-model predictions."""
    val = bundle["common"].loc[bundle["common"].split.eq("validation")]
    prediction = np.asarray(prediction)
    if len(prediction) != len(val): raise ValueError("Validation prediction length does not match")
    return pd.DataFrame([
        {"model": model_name, **score(val.target, prediction)},
        {"model": "Persistence", **score(val.target, val.streamflow_previous_day)},
    ]).drop_duplicates("model")


def ridge_reference():
    """Find a trained pipeline; this function never fits a model."""
    path = RUNS / "ridge/model_reference.json"
    if path.exists():
        reference = json.loads(path.read_text())
        model_path = ROOT / reference["model_path"]
        if fingerprint(model_path) != reference["model_sha256"]: raise ValueError("Ridge model hash changed")
        return model_path, reference["settings"]
    model_path = RIDGE_FOLDER / "ridge_pipeline.joblib"
    if not model_path.exists(): raise FileNotFoundError("Run ridge/09_train.ipynb first")
    return model_path, json.loads((RIDGE_FOLDER / "settings.json").read_text())


def evaluate_model(name):
    """Evaluate a frozen model on the common test dates, without training/selection."""
    if name not in LABELS: raise ValueError(name)
    bundle = load_bundle()
    test = bundle["common"].loc[bundle["common"].split.eq("test")].copy()
    keys = ["basin", "date"]
    result = test[keys + ["target", "streamflow_previous_day"]].rename(
        columns={"target": "actual", "streamflow_previous_day": "persistence_prediction"})
    if name == "persistence":
        result["prediction"] = result.persistence_prediction
    elif name == "ridge":
        path, settings = ridge_reference()
        model = joblib.load(path)
        result["prediction"] = np.maximum(model.predict(test[settings["features"]]), 0)
    else:
        folder = OUT / name
        selection = json.loads((folder / "selection_before_test.json").read_text())
        artifact = folder / ("selected_models.joblib" if name == "sarimax" else "selected_model.pt")
        if fingerprint(artifact) != selection["model_sha256"]: raise ValueError("Frozen model hash changed")
        if bundle["provenance"] != selection["input_sha256"]: raise ValueError("Model inputs changed")
        if name == "transformer" and fingerprint(folder / "preprocessing.joblib") != selection["preprocessing_sha256"]:
            raise ValueError("Transformer preprocessing changed")
        path = folder / "test_predictions.csv"
        if not path.exists():
            if name == "sarimax":
                from run_sarimax import predict_test
            else:
                from run_transformer import predict_test
            predict_test()  # Forward prediction only; never calls fit().
        saved = pd.read_csv(path, parse_dates=["date"])
        result = result.merge(saved, on=keys, validate="one_to_one")
    result = result.sort_values(["date", "basin"]).reset_index(drop=True)
    if len(result) != len(test) or not np.isfinite(result.prediction).all():
        raise ValueError("Incomplete or invalid test predictions")
    label = LABELS[name]
    metrics = pd.DataFrame([
        {"model": label, **score(result.actual, result.prediction)},
        {"model": "Persistence", **score(result.actual, result.persistence_prediction)},
    ]).drop_duplicates("model")
    basin_rows = []
    for basin, group in result.groupby("basin"):
        basin_rows.append({"basin": basin, "model": label, **score(group.actual, group.prediction)})
    by_basin = pd.DataFrame(basin_rows)
    train = bundle["prepared"].loc[bundle["prepared"].split.eq("train")]
    thresholds = train.groupby("basin").target_streamflow_mm_day.quantile(.95)
    result["flow_group"] = np.where(result.actual > result.basin.map(thresholds),
                                    "above training 95th percentile", "at or below training 95th percentile")
    flow = pd.DataFrame([{"flow_group": group_name, "model": label, **score(g.actual, g.prediction)}
                         for group_name, g in result.groupby("flow_group")])
    folder = RUNS / name
    folder.mkdir(parents=True, exist_ok=True)
    for filename, data in [("test_predictions.csv", result), ("test_metrics.csv", metrics),
                           ("test_metrics_by_basin.csv", by_basin), ("test_metrics_by_flow.csv", flow)]:
        data.to_csv(folder / filename, index=False)
    return metrics, result, by_basin, flow
