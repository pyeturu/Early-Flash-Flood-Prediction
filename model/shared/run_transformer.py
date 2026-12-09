"""Small CPU encoder transformer, trained on fixed historical windows."""
from pathlib import Path
import os, sys, json, argparse, random, time
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".analysis_dependencies"))
os.environ.setdefault("OMP_NUM_THREADS", "3")
import numpy as np
import pandas as pd
import joblib
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from forecast_data import OUT, CONTEXT, load_bundle, numeric_inputs, dump_json, fingerprint, now, score

FOLDER = OUT / "transformer"
CONFIGS = [{"layers": n, "d_model": 32, "heads": 4, "feedforward": 96,
            "dropout": .1, "learning_rate": .001, "weight_decay": .0001,
            "batch_size": 256, "max_epochs": 30, "patience": 6, "seed": 42}
           for n in [1, 2]]


class DischargeTransformer(nn.Module):
    def __init__(self, features, basins, layers=1, d_model=32, heads=4, feedforward=96, dropout=.1):
        super().__init__()
        self.project = nn.Linear(features, d_model)
        self.position = nn.Parameter(torch.zeros(1, CONTEXT, d_model))
        self.basin = nn.Embedding(basins, d_model)
        encoder = nn.TransformerEncoderLayer(d_model=d_model, nhead=heads, dim_feedforward=feedforward,
                    dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(encoder, num_layers=layers, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, 1)
        nn.init.normal_(self.position, std=.02)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)

    def forward(self, x, basin, baseline, scale):
        hidden = self.project(x) + self.position[:, :x.shape[1]] + self.basin(basin).unsqueeze(1)
        hidden = self.encoder(hidden)
        correction = self.head(hidden[:, -1]).squeeze(-1)
        return baseline + scale * correction


def build_arrays(bundle, preprocessing=None):
    if preprocessing is None:
        values, scaler, medians = numeric_inputs(bundle)
        vocabulary = sorted(bundle["daily"].basin.unique())
        train = bundle["prepared"].loc[bundle["prepared"].split.eq("train")]
        scales = train.groupby("basin").target_streamflow_mm_day.std().clip(lower=.1).to_dict()
        preprocessing = {"scaler": scaler, "medians": medians, "vocabulary": vocabulary, "flow_scales": scales}
    else:
        raw = bundle["daily"][bundle["numeric"]].to_numpy(dtype=float)
        raw = np.where(np.isfinite(raw), raw, preprocessing["medians"])
        values = preprocessing["scaler"].transform(raw).astype("float32")
    frame = bundle["daily"].loc[bundle["ends"]].reset_index(drop=True)
    mapping = {name: i for i, name in enumerate(preprocessing["vocabulary"])}
    tensors = (torch.from_numpy(values[bundle["windows"]]),
               torch.tensor(frame.basin.map(mapping).to_numpy(), dtype=torch.long),
               torch.tensor(frame.streamflow_previous_day.to_numpy(), dtype=torch.float32),
               torch.tensor(frame.basin.map(preprocessing["flow_scales"]).to_numpy(), dtype=torch.float32),
               torch.tensor(frame.target.to_numpy(), dtype=torch.float32))
    return frame, tensors, preprocessing


def dataset(tensors, mask):
    mask = torch.from_numpy(np.asarray(mask, dtype=bool))
    return TensorDataset(*(t[mask] for t in tensors))


def predict(model, data):
    model.eval(); values = []
    with torch.no_grad():
        for x, basin, baseline, scale, target in DataLoader(data, batch_size=1024, shuffle=False):
            values.append(torch.clamp(model(x, basin, baseline, scale), min=0).numpy())
    return np.concatenate(values)


def construct(config, features, basins):
    return DischargeTransformer(features, basins, **{k: config[k] for k in ["layers", "d_model", "heads", "feedforward", "dropout"]})


def fit():
    FOLDER.mkdir(parents=True, exist_ok=True)
    if (FOLDER / "selection_before_test.json").exists():
        raise FileExistsError("Transformer selection exists; preserve this preregistered run")
    torch.set_num_threads(3); torch.use_deterministic_algorithms(True)
    bundle = load_bundle(); frame, tensors, preprocessing = build_arrays(bundle)
    train = dataset(tensors, frame.split.eq("train")); val = dataset(tensors, frame.split.eq("validation"))
    val_frame = frame.loc[frame.split.eq("validation")]
    histories, trials, winner = [], [], None
    for config in CONFIGS:
        seed = config["seed"]; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        model = construct(config, len(bundle["numeric"]), len(preprocessing["vocabulary"]))
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
        generator = torch.Generator().manual_seed(seed)
        loader = DataLoader(train, batch_size=config["batch_size"], shuffle=True, generator=generator, num_workers=0)
        loss_fn = nn.SmoothL1Loss(beta=.5)
        initial = predict(model, val); best_metrics = score(val_frame.target, initial)
        best_epoch, stale = 0, 0
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        histories.append({"layers": config["layers"], "epoch": 0, "training_loss": None,
                          "validation_MAE": best_metrics["MAE"], "validation_RMSE": best_metrics["RMSE"]})
        for epoch in range(1, config["max_epochs"]+1):
            started = time.monotonic(); model.train(); loss_total, seen = 0., 0
            for x, basin, baseline, scale, target in loader:
                optimizer.zero_grad(set_to_none=True)
                predicted = model(x, basin, baseline, scale)
                loss = loss_fn(predicted, target)
                if not torch.isfinite(loss): raise FloatingPointError("Nonfinite transformer training loss")
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
                loss_total += float(loss.detach())*len(target); seen += len(target)
            metrics = score(val_frame.target, predict(model, val))
            histories.append({"layers": config["layers"], "epoch": epoch, "training_loss": loss_total/seen,
                              "validation_MAE": metrics["MAE"], "validation_RMSE": metrics["RMSE"],
                              "seconds": time.monotonic()-started})
            if metrics["MAE"] < best_metrics["MAE"]-1e-6:
                best_metrics, best_epoch, stale = metrics, epoch, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else: stale += 1
            print(f"Transformer layers={config['layers']} epoch={epoch} loss={loss_total/seen:.5f} val_MAE={metrics['MAE']:.5f} best_epoch={best_epoch}", flush=True)
            if stale >= config["patience"]: break
        trial = {"layers": config["layers"], "trained_epochs": epoch, "selected_epoch": best_epoch,
                 "validation_MAE": best_metrics["MAE"], "validation_RMSE": best_metrics["RMSE"],
                 "parameters": sum(p.numel() for p in model.parameters())}
        trials.append(trial)
        if winner is None or best_metrics["MAE"] < winner["validation_MAE"]:
            winner = {**trial, "config": config, "state_dict": best_state}
    pd.DataFrame(histories).to_csv(FOLDER / "training_history.csv", index=False)
    pd.DataFrame(trials).to_csv(FOLDER / "candidate_validation.csv", index=False)
    path = FOLDER / "selected_model.pt"; torch.save(winner.pop("state_dict"), path)
    pre_path = FOLDER / "preprocessing.joblib"; joblib.dump(preprocessing, pre_path)
    selected = construct(winner["config"], len(bundle["numeric"]), len(preprocessing["vocabulary"]))
    selected.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    val_predictions = predict(selected, val)
    prediction_frame = val_frame[["basin", "date"]].copy(); prediction_frame["prediction"] = val_predictions
    prediction_frame.to_csv(FOLDER / "validation_predictions.csv", index=False)
    dump_json(FOLDER / "selection_before_test.json", {"created_utc": now(), "model_family": "encoder transformer with persistence residual correction",
        "selected": winner, "candidates": CONFIGS, "context_days": CONTEXT, "input_sha256": bundle["provenance"],
        "source_sha256": fingerprint(__file__), "model_sha256": fingerprint(path), "preprocessing_sha256": fingerprint(pre_path),
        "selection_metric": "validation MAE on fixed common rows", "train_rows": len(train), "validation_rows": len(val),
        "untrained_persistence_checkpoint_selected": winner["selected_epoch"] == 0})
    print("Transformer selection frozen. No test predictions computed.", flush=True)


def predict_test():
    torch.set_num_threads(3); torch.use_deterministic_algorithms(True)
    selection = json.loads((FOLDER / "selection_before_test.json").read_text())
    path, pre_path = FOLDER / "selected_model.pt", FOLDER / "preprocessing.joblib"
    assert fingerprint(path) == selection["model_sha256"] and fingerprint(pre_path) == selection["preprocessing_sha256"]
    bundle = load_bundle(); assert bundle["provenance"] == selection["input_sha256"]
    preprocessing = joblib.load(pre_path); frame, tensors, _ = build_arrays(bundle, preprocessing)
    model = construct(selection["selected"]["config"], len(bundle["numeric"]), len(preprocessing["vocabulary"]))
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    mask = frame.split.eq("test"); result = frame.loc[mask, ["basin", "date"]].copy()
    result["prediction"] = predict(model, dataset(tensors, mask))
    result.to_csv(FOLDER / "test_predictions.csv", index=False)
    print("Saved frozen transformer test predictions:", len(result), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("stage", choices=["fit", "test"])
    args = parser.parse_args(); fit() if args.stage == "fit" else predict_test()
