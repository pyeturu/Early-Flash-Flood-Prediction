"""Evaluate the frozen sequence models against identical-row baselines."""
from pathlib import Path
import json, sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".analysis_dependencies"))
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from forecast_data import OUT, load_bundle, align_predictions, score, dump_json, fingerprint, now

MODELS = ["Persistence", "Regression", "SARIMAX", "Transformer"]
COLORS = ["#64748B", "#A78BFA", "#168A82", "#7143D3"]


def run():
    # Both choices must exist before either test result is generated or read.
    paths = [OUT / name / "selection_before_test.json" for name in ["sarimax", "transformer"]]
    if not all(p.exists() for p in paths): raise FileNotFoundError("Freeze both model families before test evaluation")
    frozen = {str(p.relative_to(ROOT)): fingerprint(p) for p in paths}
    if not (OUT / "sarimax/test_predictions.csv").exists():
        from run_sarimax import predict_test
        predict_test()
    if not (OUT / "transformer/test_predictions.csv").exists():
        from run_transformer import predict_test
        predict_test()
    bundle = load_bundle()
    ridge_path = ROOT / "results/baseline_models/discharge_regression/ridge_pipeline.joblib"
    ridge = joblib.load(ridge_path)
    rows, basin_rows, flow_rows = [], [], []
    thresholds = bundle["prepared"].loc[bundle["prepared"].split.eq("train")].groupby("basin").target_streamflow_mm_day.quantile(.95)
    all_predictions = []
    for split in ["validation", "test"]:
        common = bundle["common"].loc[bundle["common"].split.eq(split)].copy()
        reference = common[["basin", "date", "target", "streamflow_previous_day"]].rename(
            columns={"target": "actual", "streamflow_previous_day": "Persistence"})
        reference["Regression"] = np.maximum(ridge.predict(common[bundle["features"]]), 0)
        tables = {name: pd.read_csv(OUT / folder / f"{split}_predictions.csv", parse_dates=["date"])
                  for name, folder in [("SARIMAX", "sarimax"), ("Transformer", "transformer")]}
        aligned = align_predictions(reference, tables)
        assert len(aligned) == len(reference) and aligned.basin.nunique() == 17
        aligned["split"] = split
        aligned["training_95th_percentile"] = aligned.basin.map(thresholds)
        aligned["flow_group"] = np.where(aligned.actual > aligned.training_95th_percentile, "above training 95th percentile", "at or below training 95th percentile")
        for name in MODELS:
            rows.append({"split": split, "model": name, **score(aligned.actual, aligned[name])})
            for basin, group in aligned.groupby("basin"):
                basin_rows.append({"split": split, "basin": basin, "model": name, **score(group.actual, group[name])})
            for condition, group in aligned.groupby("flow_group"):
                flow_rows.append({"split": split, "flow_group": condition, "model": name, **score(group.actual, group[name])})
        aligned.to_csv(OUT / f"{split}_common_predictions.csv", index=False)
        all_predictions.append(aligned)
    metrics = pd.DataFrame(rows); by_basin = pd.DataFrame(basin_rows); flow = pd.DataFrame(flow_rows)
    metrics.to_csv(OUT / "comparison_metrics.csv", index=False)
    by_basin.to_csv(OUT / "comparison_by_basin.csv", index=False)
    flow.to_csv(OUT / "comparison_by_flow_group.csv", index=False)
    # Keep the old full-coverage scores distinct from the shared-row comparison.
    context = []
    for split in ["validation", "test"]:
        old = pd.read_csv(ROOT / f"results/baseline_models/discharge_regression/{split}_metrics.csv")
        if split == "validation": old = old.loc[old.model.eq("Persistence") | (old.model.eq("Ridge") & old.alpha.eq(.1))]
        old["split"] = split; context.append(old)
    pd.concat(context).to_csv(OUT / "existing_full_coverage_baseline_metrics.csv", index=False)
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    test = metrics.loc[metrics.split.eq("test")].set_index("model").loc[MODELS]
    for ax, metric in zip(axes, ["MAE", "RMSE"]):
        bars = ax.bar(MODELS, test[metric], color=COLORS)
        ax.bar_label(bars, fmt="%.3f", padding=5)
        ax.set(title=f"Test {metric} (mm/day)", ylim=(0, float(test[metric].max())*1.25))
        ax.tick_params(axis="x", rotation=15); ax.grid(axis="y", alpha=.15); ax.set_axisbelow(True)
    fig.suptitle(f"Next-day discharge: identical {int(test.rows.iloc[0]):,} test basin-days; lower is better")
    fig.savefig(OUT / "test_metric_comparison.png", dpi=190); plt.close(fig)
    history = pd.read_csv(OUT / "transformer/training_history.csv")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for layers, group in history.groupby("layers"):
        ax.plot(group.epoch, group.validation_MAE, marker=".", label=f"{layers} encoder layer(s)")
    baseline = metrics.loc[metrics.split.eq("validation") & metrics.model.eq("Persistence"), "MAE"].iloc[0]
    ax.axhline(baseline, linestyle="--", color="#64748B", label="Persistence, same validation rows")
    ax.set(xlabel="Training epoch", ylabel="Validation MAE (mm/day)", title="Transformer checkpoint selection uses validation only")
    ax.legend(); fig.tight_layout(); fig.savefig(OUT / "transformer_validation_history.png", dpi=180); plt.close(fig)
    assert all(fingerprint(ROOT / p) == h for p, h in frozen.items())
    dump_json(OUT / "comparison_manifest.json", {"created_utc": now(), "input_sha256": bundle["provenance"],
        "frozen_selection_sha256": frozen, "ridge_model_sha256": fingerprint(ridge_path),
        "common_test_rows": int(test.rows.iloc[0]), "models": MODELS, "context_feature_days": 14,
        "test_status": "exploratory extension: this 2023–2024 period was already inspected for earlier baselines",
        "claim_scope": "next-day daily discharge in the same 17 basins; not verified flash-flood warning or unseen-basin generalization"})
    print(metrics.to_string(index=False), flush=True)
    print("Saved common-row forecasts, coverage, metrics, figures and frozen-selection manifest.", flush=True)
    return metrics


if __name__ == "__main__": run()
