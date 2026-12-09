"""Shared calendar, chronology and comparison rules for discharge forecasting."""
from pathlib import Path
from hashlib import sha256
from datetime import datetime, timezone
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/discharge_sequence_comparison"
CONTEXT = 14
EXOG = ["rainfall_previous_day", "rainfall_prior_3days", "rainfall_prior_7days",
        "temperature_previous_day", "soil_moisture_layer1_previous_day", "season_sin", "season_cos"]


def now():
    return datetime.now(timezone.utc).isoformat()


def fingerprint(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def dump_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def window_indices(frame, length=CONTEXT):
    """Return row positions; never compress missing days or mix basin histories."""
    if length < 1: raise ValueError("Context length must be positive")
    ends, windows = [], []
    for _, group in frame.groupby("basin", sort=True):
        positions = group.sort_values("date").index.to_numpy()
        dates = frame.loc[positions, "date"].to_numpy(dtype="datetime64[D]")
        valid = frame.loc[positions, "predictor_ok"].to_numpy(dtype=bool)
        targets = frame.loc[positions, "target"].to_numpy(dtype=float)
        for last in range(length-1, len(positions)):
            first = last-length+1
            if not np.isfinite(targets[last]) or not valid[first:last+1].all(): continue
            if not (np.diff(dates[first:last+1]) == np.timedelta64(1, "D")).all(): continue
            ends.append(positions[last]); windows.append(positions[first:last+1])
    return np.asarray(ends, dtype=int), (np.asarray(windows, dtype=int) if windows else np.empty((0, length), dtype=int))


def fit_feature_scaler(frame, columns):
    train = frame.loc[frame.date.le("2020-12-31") & frame.predictor_ok, columns]
    medians = train.median().to_numpy(dtype=float)
    if not np.isfinite(medians).all(): raise ValueError("A training feature is entirely missing")
    values = train.to_numpy(dtype=float)
    values = np.where(np.isfinite(values), values, medians)
    return StandardScaler().fit(values), medians


def align_predictions(reference, tables):
    keys = ["basin", "date"]
    if reference.duplicated(keys).any(): raise ValueError("Duplicate reference keys")
    result = reference.copy()
    for name, table in tables.items():
        if table.duplicated(keys).any(): raise ValueError("Duplicate forecast keys")
        if not np.isfinite(table.prediction).all(): raise ValueError("Nonfinite predictions")
        result = result.merge(table[keys + ["prediction"]].rename(columns={"prediction": name}),
                              on=keys, how="inner", validate="one_to_one")
    return result.sort_values(["date", "basin"]).reset_index(drop=True)


def score(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    error = predicted-actual
    return {"rows": len(actual), "MAE": float(np.abs(error).mean()),
            "RMSE": float(np.sqrt(np.square(error).mean())), "mean_bias": float(error.mean())}


def load_bundle():
    OUT.mkdir(parents=True, exist_ok=True)
    paths = {
        "calendar": ROOT / "data/processed/recent_daily_flash_flood_cohort_2015_2024.csv",
        "prepared": ROOT / "data/processed/baselines/discharge_regression_2015_2024.csv",
        "quality": ROOT / "results/baseline_readiness/regression_row_audit.csv",
        "feature_policy": ROOT / "results/baseline_readiness/feature_and_label_policy.json",
    }
    policy = json.loads(paths["feature_policy"].read_text())
    numeric = policy["numeric_features"]
    daily = pd.read_csv(paths["calendar"], parse_dates=["date"], low_memory=False)
    prepared = pd.read_csv(paths["prepared"], parse_dates=["date"], low_memory=False)
    audit = pd.read_csv(paths["quality"], parse_dates=["date"], low_memory=False)
    daily = daily.merge(audit[["basin", "date", "missing_predictors", "predictor_quality_excluded"]],
                        on=["basin", "date"], validate="one_to_one")
    daily = daily.merge(prepared[["basin", "date", "target_streamflow_mm_day"]],
                        on=["basin", "date"], how="left", validate="one_to_one")
    daily = daily.rename(columns={"target_streamflow_mm_day": "target"})
    angle = 2*np.pi*(daily.date.dt.dayofyear-1)/365.25
    daily["season_sin"], daily["season_cos"] = np.sin(angle), np.cos(angle)
    daily["predictor_ok"] = (~daily.missing_predictors & ~daily.predictor_quality_excluded &
                              np.isfinite(daily[numeric]).all(axis=1))
    daily["split"] = np.where(daily.date.le("2020-12-31"), "train",
                               np.where(daily.date.le("2022-12-31"), "validation", "test"))
    daily = daily.sort_values(["basin", "date"]).reset_index(drop=True)
    assert len(daily) == 62101 and daily.basin.nunique() == 17
    assert int(daily.target.notna().sum()) == len(prepared) == 61241
    assert not daily.duplicated(["basin", "date"]).any()
    # Verify source lagged/static values match the frozen prepared baseline table.
    aligned = prepared.merge(daily[["basin", "date"] + numeric], on=["basin", "date"], suffixes=("_old", "_new"), validate="one_to_one")
    for feature in numeric:
        np.testing.assert_allclose(aligned[feature+"_old"], aligned[feature+"_new"], rtol=1e-9, atol=1e-9)
    ends, windows = window_indices(daily)
    common = daily.loc[ends].copy()
    coverage = []
    for split in ["train", "validation", "test"]:
        for basin, group in daily.loc[daily.split.eq(split)].groupby("basin"):
            count = int((common.split.eq(split) & common.basin.eq(basin)).sum())
            coverage.append({"split": split, "basin": basin, "calendar_rows": len(group),
                             "baseline_eligible_rows": int(group.target.notna().sum()),
                             "common_sequence_rows": count})
    coverage = pd.DataFrame(coverage)
    coverage.to_csv(OUT / "coverage.csv", index=False)
    common[["basin", "date", "split"]].to_csv(OUT / "common_evaluation_keys.csv", index=False)
    provenance = {name: fingerprint(path) for name, path in paths.items()}
    return {"daily": daily, "prepared": prepared, "common": common, "ends": ends, "windows": windows,
            "numeric": numeric, "features": numeric + ["basin"], "coverage": coverage, "provenance": provenance}


def numeric_inputs(bundle):
    frame, columns = bundle["daily"], bundle["numeric"]
    scaler, medians = fit_feature_scaler(frame, columns)
    values = frame[columns].to_numpy(dtype=float)
    values = np.where(np.isfinite(values), values, medians)
    return scaler.transform(values).astype("float32"), scaler, medians
