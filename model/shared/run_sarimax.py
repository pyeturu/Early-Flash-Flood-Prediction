"""Per-basin SARIMAX candidates, selected only on validation MAE."""
from pathlib import Path
import os, sys, json, warnings, argparse
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".analysis_dependencies"))
import numpy as np
import pandas as pd
import joblib
from concurrent.futures import ProcessPoolExecutor, as_completed
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX
from threadpoolctl import threadpool_limits
from forecast_data import load_bundle, OUT, EXOG, score, dump_json, fingerprint, now

CANDIDATES = [{"order": list(order), "transform": transform}
              for order in [(1, 0, 0), (1, 0, 1)] for transform in ["identity", "log1p"]]
FOLDER = OUT / "sarimax"


def make_model(y, exog, config):
    target = np.log1p(y) if config["transform"] == "log1p" else y
    return SARIMAX(target, exog=exog, order=tuple(config["order"]), seasonal_order=(0, 0, 0, 0),
                   trend="c", enforce_stationarity=True, enforce_invertibility=True)


def one_step_predictions(y, exog, params, config):
    # The predicted (not smoothed) state uses measurements only through t-1.
    filtered = make_model(y, exog, config).filter(np.asarray(params))
    predicted = np.asarray(filtered.get_prediction(information_set="predicted").predicted_mean)
    if config["transform"] == "log1p": predicted = np.expm1(np.minimum(predicted, 20))
    return np.maximum(predicted, 0)


def fit_basin(payload):
    basin, frame, common_dates = payload
    frame = frame.sort_values("date").reset_index(drop=True)
    train_mask = frame.date.le("2020-12-31").to_numpy()
    val_mask = frame.date.between("2021-01-01", "2022-12-31").to_numpy()
    known = frame.date.le("2022-12-31").to_numpy()
    medians = frame.loc[train_mask, EXOG].median().to_numpy(dtype=float)
    x = frame[EXOG].to_numpy(dtype=float)
    x = np.where(np.isfinite(x), x, medians)
    scaler = StandardScaler().fit(x[train_mask])
    x = scaler.transform(x)
    y = frame.target.to_numpy(dtype=float)
    valid = val_mask & frame.date.isin(common_dates).to_numpy()
    assert valid.sum() > 0
    trial_rows, best = [], None
    with threadpool_limits(limits=1):
        for config in CANDIDATES:
            record = {"basin": basin, "order": str(config["order"]), "transform": config["transform"],
                      "converged": False, "validation_MAE": None, "validation_RMSE": None}
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    fitted = make_model(y[train_mask], x[train_mask], config).fit(disp=False, maxiter=200)
                record["converged"] = bool(fitted.mle_retvals.get("converged", False))
                record["warnings"] = "; ".join(sorted(set(str(w.message) for w in caught)))
                if not record["converged"] or not np.isfinite(fitted.params).all():
                    trial_rows.append(record); continue
                predicted = one_step_predictions(y[known], x[known], fitted.params, config)
                mask = valid[known]
                metrics = score(y[known][mask], predicted[mask])
                record.update(validation_MAE=metrics["MAE"], validation_RMSE=metrics["RMSE"], validation_rows=metrics["rows"])
                if best is None or metrics["MAE"] < best["validation_MAE"]:
                    best = {"basin": basin, "config": config, "params": np.asarray(fitted.params), "scaler": scaler,
                            "medians": medians, "validation_MAE": metrics["MAE"], "validation_RMSE": metrics["RMSE"],
                            "validation_prediction": predicted[mask], "dates": frame.loc[valid, "date"].to_numpy()}
            except Exception as error:
                record["error"] = f"{type(error).__name__}: {error}"
            trial_rows.append(record)
    if best is None: raise RuntimeError(f"No converged SARIMAX candidate for {basin}: {trial_rows}")
    return best, trial_rows


def fit():
    FOLDER.mkdir(parents=True, exist_ok=True)
    if (FOLDER / "selection_before_test.json").exists():
        raise FileExistsError("SARIMAX selection already exists; preserve this preregistered run")
    bundle = load_bundle(); frame = bundle["daily"]; common = bundle["common"]
    payloads = [(basin, group.copy(), common.loc[common.basin.eq(basin) & common.split.eq("validation"), "date"].tolist())
                for basin, group in frame.groupby("basin")]
    best_models, records, predictions = {}, [], []
    with ProcessPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(fit_basin, item) for item in payloads]
        for future in as_completed(futures):
            best, trials = future.result(); basin = best["basin"]
            predictions.append(pd.DataFrame({"basin": basin, "date": best.pop("dates"), "prediction": best.pop("validation_prediction")}))
            best_models[basin] = best; records.extend(trials)
            print("SARIMAX selected", basin, best["config"], "validation MAE", round(best["validation_MAE"], 5), flush=True)
    pd.DataFrame(records).to_csv(FOLDER / "candidate_validation.csv", index=False)
    pd.concat(predictions).sort_values(["date", "basin"]).to_csv(FOLDER / "validation_predictions.csv", index=False)
    path = FOLDER / "selected_models.joblib"; joblib.dump(best_models, path)
    dump_json(FOLDER / "selection_before_test.json", {
        "created_utc": now(), "family": "SARIMAX with annual sine/cosine exogenous covariates", "seasonal_order": [0, 0, 0, 0],
        "exogenous_features": EXOG, "selection_metric": "validation MAE on fixed common rows per basin",
        "candidate_configs": CANDIDATES, "input_sha256": bundle["provenance"], "model_sha256": fingerprint(path),
        "source_sha256": fingerprint(__file__), "selected": {b: {"config": v["config"], "validation_MAE": v["validation_MAE"]}
                                                                for b, v in sorted(best_models.items())}})
    print("SARIMAX selection frozen. No test predictions computed.", flush=True)


def predict_test():
    selection = json.loads((FOLDER / "selection_before_test.json").read_text())
    path = FOLDER / "selected_models.joblib"
    assert fingerprint(path) == selection["model_sha256"]
    models = joblib.load(path); bundle = load_bundle()
    assert bundle["provenance"] == selection["input_sha256"]
    rows = []
    for basin, frame in bundle["daily"].groupby("basin"):
        frame = frame.sort_values("date").reset_index(drop=True); model = models[basin]
        x = frame[EXOG].to_numpy(dtype=float); x = np.where(np.isfinite(x), x, model["medians"])
        x = model["scaler"].transform(x)
        predicted = one_step_predictions(frame.target.to_numpy(), x, model["params"], model["config"])
        mask = frame.date.ge("2023-01-01") & frame.date.isin(bundle["common"].loc[bundle["common"].basin.eq(basin), "date"])
        rows.append(pd.DataFrame({"basin": basin, "date": frame.loc[mask, "date"], "prediction": predicted[mask]}))
    result = pd.concat(rows).sort_values(["date", "basin"])
    result.to_csv(FOLDER / "test_predictions.csv", index=False)
    print("Saved frozen SARIMAX test predictions:", len(result), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("stage", choices=["fit", "test"])
    args = parser.parse_args()
    fit() if args.stage == "fit" else predict_test()
