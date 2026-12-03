"""Prepare retrospective daily baselines; never fit a prediction model here.

Run from the repository root: python model/prepare_baseline_data.py
Only explicit feature allowlists may be passed to estimators.
"""
from pathlib import Path
from hashlib import sha256
from datetime import datetime, timezone
import importlib.metadata
import json
import re

import numpy as np
import pandas as pd

LAG_FEATURES = [
    "rainfall_previous_day", "rainfall_prior_3days", "rainfall_prior_7days", "rainfall_prior_30days",
    "streamflow_previous_day", "streamflow_change_previous_day", "temperature_previous_day",
    "snow_water_equivalent_previous_day", "soil_moisture_layer1_previous_day",
    "soil_moisture_layer2_previous_day",
]
STATIC_FEATURES = ["area_gages2", "slope_mean", "elev_mean", "soil_porosity",
                   "soil_conductivity", "clay_frac", "sand_frac", "frac_forest"]
NUMERIC_FEATURES = LAG_FEATURES + STATIC_FEATURES + ["season_sin", "season_cos"]
CATEGORICAL_FEATURES = ["basin"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
KEYS = ["basin", "date", "feature_end_date", "issue_time_utc", "split"]
LAG_QUALITY_FIELDS = ["previous_day_approval_status", "previous_day_qualifiers",
                      "two_days_before_approval_status", "two_days_before_qualifiers",
                      "predictor_quality_excluded", "strict_predictor_quality_eligible"]
EXCLUDED_DISCHARGE_CODES = {"UNAVAIL", "LESSTHAN", "GREATERTHAN", "BLWMIN", "EQUIP",
                            "MAINT", "TEST", "DISCONTINUED"}
SPLITS = {"train": ("2015-01-01", "2020-12-31"),
          "validation": ("2021-01-01", "2022-12-31"),
          "test": ("2023-01-01", "2024-12-31")}

# Text-based conservative quarantines, without looking at discharge or model scores.
# Raw records are preserved. These decisions do not declare that flooding did not occur.
REVIEW_HOLDS = {
    "608467": "Narrative centers on Watauga River and also mentions Boone; location-specific evidence for South Fork New basin needs map review.",
    "691384": "County-wide damage-total narrative without a specific flooded watercourse or site; needs location review.",
    "721080": "Narrative combines Trinity River, Bedias Creek, and several roads; East Fork San Jacinto attribution needs map review.",
}


def date_split(date):
    date = pd.Timestamp(date)
    for name, (start, end) in SPLITS.items():
        if pd.Timestamp(start) <= date <= pd.Timestamp(end):
            return name
    return "outside_study"


def add_prediction_calendar(frame):
    """Each target date D is predicted at nominal local-standard midnight D."""
    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame.date)
    frame["feature_end_date"] = frame.date - pd.Timedelta(days=1)
    frame["issue_time_utc"] = pd.to_datetime(
        frame.date - pd.to_timedelta(frame.weather_utc_offset_hours, unit="h"), utc=True)
    frame["split"] = frame.date.map(date_split)
    angle = 2 * np.pi * (frame.date.dt.dayofyear - 1) / 365.25
    frame["season_sin"], frame["season_cos"] = np.sin(angle), np.cos(angle)
    return frame


def complete_predictors(frame):
    values = frame[NUMERIC_FEATURES].apply(pd.to_numeric, errors="coerce")
    return np.isfinite(values).all(axis=1) & frame.basin.notna()


def add_discharge_quality(frame, contexts=None):
    """Exclude unavailable/censored Q; retain flags and strict sensitivity masks.

    Source contexts include Dec 2014 for quality flags on the first study lags.
    Estimated/ice/backwater/provisional values remain flagged for sensitivity work.
    """
    result = frame.copy()
    for basin, group in frame.groupby("basin"):
        context = contexts[basin].copy() if contexts is not None else group.copy()
        context = context.set_index("date").sort_index().asfreq("D")
        codes = context.qualifier.fillna("").astype(str).map(lambda x: set(re.findall(r"[A-Z][A-Z_]+", x)))
        bad = (codes.map(lambda x: bool(x & EXCLUDED_DISCHARGE_CODES)) | context.approval_status.isna()).astype("boolean")
        strict = (context.approval_status.eq("Approved") & codes.map(lambda x: x.issubset({"DRY", "REVISED"}))).astype("boolean")
        idx = pd.DatetimeIndex(group.date)
        result.loc[group.index, "target_quality_excluded"] = bad.reindex(idx).fillna(True).to_numpy()
        result.loc[group.index, "strict_target_quality_eligible"] = strict.reindex(idx).fillna(False).to_numpy()
        result.loc[group.index, "target_approval_status"] = context.approval_status.reindex(idx).fillna("unknown").to_numpy()
        result.loc[group.index, "target_qualifiers"] = context.qualifier.reindex(idx).fillna("").astype(str).to_numpy()
        lag_bad, lag_strict = [], []
        for days, prefix in [(1, "previous_day"), (2, "two_days_before")]:
            lag_bad.append(bad.shift(days).reindex(idx).fillna(True).astype(bool).to_numpy())
            lag_strict.append(strict.shift(days).reindex(idx).fillna(False).astype(bool).to_numpy())
            result.loc[group.index, prefix + "_approval_status"] = context.approval_status.shift(days).reindex(idx).fillna("unknown").to_numpy()
            result.loc[group.index, prefix + "_qualifiers"] = context.qualifier.shift(days).reindex(idx).fillna("").astype(str).to_numpy()
        result.loc[group.index, "predictor_quality_excluded"] = lag_bad[0] | lag_bad[1]
        result.loc[group.index, "strict_predictor_quality_eligible"] = lag_strict[0] & lag_strict[1]
    for column in ["target_quality_excluded", "strict_target_quality_eligible", "predictor_quality_excluded", "strict_predictor_quality_eligible"]:
        result[column] = result[column].astype(bool)
    return result


def prepare_regression(frame):
    complete = complete_predictors(frame)
    observed = np.isfinite(frame.streamflow) & frame.streamflow.ge(0)
    audit = frame[KEYS].copy()
    audit["missing_target"] = ~observed
    audit["missing_predictors"] = ~complete
    audit["target_quality_excluded"] = frame.get("target_quality_excluded", False)
    audit["predictor_quality_excluded"] = frame.get("predictor_quality_excluded", False)
    audit["eligible"] = observed & complete & ~audit.target_quality_excluded & ~audit.predictor_quality_excluded & frame.split.ne("outside_study")
    out = frame.loc[audit.eligible, KEYS + NUMERIC_FEATURES].copy()
    out["target_streamflow_mm_day"] = frame.loc[out.index, "streamflow"]
    out["persistence_prediction_mm_day"] = frame.loc[out.index, "streamflow_previous_day"]
    for column in LAG_QUALITY_FIELDS + ["target_approval_status", "target_qualifiers"]:
        if column in frame: out[column] = frame.loc[out.index, column]
    out["strict_approved_quality_eligible"] = (frame.get("strict_target_quality_eligible", pd.Series(True, index=frame.index)) &
                                               frame.get("strict_predictor_quality_eligible", pd.Series(True, index=frame.index))).loc[out.index]
    return out, audit


def screen_reports(reports):
    """Screen evidence quality, without claiming human or gauge verification."""
    reports = reports.copy().reset_index(drop=True)
    for name in ["EVENT_ID", "EPISODE_ID", "gauge_id"]:
        reports[name] = reports[name].astype(str)
    reports["gauge_id"] = reports.gauge_id.str.zfill(8)
    reports["basin"] = "camels_" + reports.gauge_id
    for name in ["begin_date", "end_date"]:
        reports[name] = pd.to_datetime(reports[name], errors="coerce")
    reports["split"] = reports.begin_date.map(date_split)
    episode_splits = {}
    for episode, group in reports.groupby("EPISODE_ID"):
        touched = set(group.begin_date.map(date_split)) | set(group.end_date.map(date_split))
        episode_splits[episode] = len(touched) > 1
    accepted, flags, reasons = [], [], []
    for row in reports.itertuples():
        text = str(row.EVENT_NARRATIVE or "").strip()
        current, keep = [], True
        reason = "Retained as reported-event proxy: source type and endpoint match; exact basin inundation is unverified."
        if pd.isna(row.begin_date) or pd.isna(row.end_date) or row.end_date < row.begin_date:
            current.append("invalid_dates"); keep = False; reason = "Invalid event date interval."
        if not text or text.lower() == "nan" or re.fullmatch(r"(?:this is a )?test[.! ]*", text, re.I):
            current.append("placeholder_or_missing_event_narrative"); keep = False
            reason = "Event-specific narrative is missing or is a test placeholder; regional episode text cannot repair it."
        if row.EVENT_ID in REVIEW_HOLDS:
            current.append("location_review_required"); keep = False; reason = REVIEW_HOLDS[row.EVENT_ID]
        if episode_splits[row.EPISODE_ID]:
            current.append("episode_crosses_split"); keep = False
            reason = "Episode touches more than one chronological partition; quarantine to avoid shared storm leakage."
        if re.search(r"\bcounty\b|\bseveral roads\b|\bnumerous roads\b", text, re.I):
            current.append("broad_area_narrative")
        if re.search(r"delayed report", text, re.I): current.append("delayed_report")
        if "\ufffd" in text: current.append("source_encoding_replacement")
        accepted.append(keep); flags.append(";".join(current) or "none"); reasons.append(reason)
    reports["accepted_for_report_proxy"] = accepted
    reports["quality_flags"] = flags
    reports["screening_reason"] = reasons
    reports["review_scope"] = "source_text_quality_screen; not independent human/location verification"
    return reports


def prepare_classification(frame, reviewed):
    """Keep one start per basin/episode; zeros denote unlabeled backgrounds only."""
    out = frame[KEYS + NUMERIC_FEATURES].copy()
    out["target_reported_event_start"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    out["label_evidence"] = "near_candidate_or_uncertain_report"
    out["actual_flood_status"] = "unknown"
    out["episode_ids"] = ""
    out["event_ids"] = ""
    out["multiple_episode_start"] = False
    near = {days: pd.Series(False, index=out.index) for days in (3, 7)}
    # All candidate intervals, including quarantines, protect uncertain background labels.
    for row in reviewed.itertuples():
        if pd.isna(row.begin_date) or pd.isna(row.end_date): continue
        touched = [name for name, (start, end) in SPLITS.items()
                   if row.begin_date <= pd.Timestamp(end) and row.end_date >= pd.Timestamp(start)]
        same_basin = out.basin.eq(row.basin) & out.split.isin(touched)
        for days in near:
            near[days] |= same_basin & out.date.between(
                row.begin_date - pd.Timedelta(days=days), row.end_date + pd.Timedelta(days=days))
    retained = reviewed.loc[reviewed.accepted_for_report_proxy].copy()
    if len(retained):
        event_rows = []
        for (basin, episode), group in retained.groupby(["basin", "EPISODE_ID"]):
            event_rows.append({"basin": basin, "episode_id": episode,
                               "date": group.begin_date.min(), "last_report_end": group.end_date.max(),
                               "event_ids": ";".join(sorted(set(group.EVENT_ID))), "report_count": len(group)})
        events = pd.DataFrame(event_rows).sort_values(["date", "basin", "episode_id"])
    else:
        events = pd.DataFrame(columns=["basin", "episode_id", "date", "last_report_end", "event_ids", "report_count"])
    out.loc[~near[7], "target_reported_event_start"] = 0
    out.loc[~near[7], "label_evidence"] = "unreported_background_not_verified_negative"
    for (basin, date), group in events.groupby(["basin", "date"]):
        mask = out.basin.eq(basin) & out.date.eq(date)
        out.loc[mask, "target_reported_event_start"] = 1
        out.loc[mask, "label_evidence"] = "screened_report_episode_start_not_verified_gauge_flood"
        out.loc[mask, "episode_ids"] = ";".join(sorted(set(group.episode_id)))
        out.loc[mask, "event_ids"] = ";".join(sorted(set(";".join(group.event_ids).split(";"))))
        out.loc[mask, "multiple_episode_start"] = len(group) > 1
    complete = complete_predictors(frame)
    positive = out.target_reported_event_start.eq(1).fillna(False)
    quality_ok = ~frame.get("predictor_quality_excluded", pd.Series(False, index=frame.index))
    out["eligible"] = complete & quality_ok & out.target_reported_event_start.notna() & frame.split.ne("outside_study")
    out["eligible_buffer3_sensitivity"] = complete & quality_ok & (~near[3] | positive) & frame.split.ne("outside_study")
    out["target_buffer3_sensitivity"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    out.loc[~near[3], "target_buffer3_sensitivity"] = 0
    out.loc[positive, "target_buffer3_sensitivity"] = 1
    out["missing_predictors"] = ~complete
    for column in LAG_QUALITY_FIELDS:
        if column in frame: out[column] = frame[column]
    out["strict_approved_quality_eligible"] = out.eligible & frame.get("strict_predictor_quality_eligible", pd.Series(True, index=frame.index))
    return out, events


def make_preprocessor():
    """Unfitted transformer: call fit on the training partition only."""
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    return ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ("basin", OneHotEncoder(handle_unknown="error", sparse_output=False), CATEGORICAL_FEATURES),
    ], remainder="drop")


def make_regression_pipeline():
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    return Pipeline([("prepare", make_preprocessor()), ("model", Ridge(alpha=1.0))])


def make_classification_pipeline():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    return Pipeline([("prepare", make_preprocessor()),
                     ("model", LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))])


def validate_source_features(root, daily):
    """Independently check published lags against saved daily weather and observed Q."""
    for basin, group in daily.groupby("basin"):
        group = group.sort_values("date").set_index("date")
        assert not group.index.has_duplicates
        assert len(group) == 3653
        weather_path = root / "data/raw/recent_basins/weather_daily" / f"ERA5_Land_{basin[7:]}_daily_standard_time.csv"
        weather = pd.read_csv(weather_path, parse_dates=["date"]).set_index("date").sort_index()
        for column in ["rainfall", "temperature", "snow_water_equivalent", "soil_moisture_layer1", "soil_moisture_layer2"]:
            expected = weather[column].shift(1).reindex(group.index)
            np.testing.assert_allclose(group[column + "_previous_day"], expected, equal_nan=True, rtol=1e-5, atol=1e-6)
        for days in [3, 7, 30]:
            expected = weather.rainfall.shift(1).rolling(days, min_periods=days).sum().reindex(group.index)
            np.testing.assert_allclose(group[f"rainfall_prior_{days}days"], expected, equal_nan=True, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(group.streamflow_previous_day.iloc[1:], group.streamflow.shift(1).iloc[1:], equal_nan=True)
        change = group.streamflow.shift(1) - group.streamflow.shift(2)
        np.testing.assert_allclose(group.streamflow_change_previous_day.iloc[2:], change.iloc[2:], equal_nan=True)
        converted = group.discharge_cfs * 0.028316846592 * 86400 / (group.area_gages2 * 1000)
        np.testing.assert_allclose(group.streamflow, converted, equal_nan=True)
        assert group.weather_utc_offset_hours.nunique() == 1
    assert len(daily) == 62101 and daily.basin.nunique() == 17


def run(root=None):
    root = Path(root or Path(__file__).resolve().parents[1])
    source = root / "data/processed/recent_daily_flash_flood_cohort_2015_2024.csv"
    report_source = root / "data/raw/recent_basins/selected_catchment_flash_reports_2015_2024.csv"
    frozen = root / "results/recent_basins/recent_study_policy.json"
    source_hashes = {str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest() for p in [source, report_source, frozen]}
    daily = pd.read_csv(source, parse_dates=["date"], low_memory=False)
    daily = add_prediction_calendar(daily).sort_values(["date", "basin"]).reset_index(drop=True)
    validate_source_features(root, daily)
    contexts = {}
    for basin in daily.basin.unique():
        path = root / "data/raw/recent_basins/usgs_daily" / f"USGS_{basin[7:]}_daily_20141201_20241231.json"
        source_hashes[str(path.relative_to(root))] = sha256(path.read_bytes()).hexdigest()
        records = [f["properties"] for f in json.loads(path.read_text())["features"]]
        context = pd.DataFrame(records)
        context["date"] = pd.to_datetime(context.time).dt.normalize()
        context["qualifier"] = context.qualifier.map(lambda x: "" if x is None else str(x))
        context = context[["date", "approval_status", "qualifier"]].drop_duplicates()
        assert not context.date.duplicated().any(), "Conflicting source approval/qualifier metadata"
        contexts[basin] = context
    daily = add_discharge_quality(daily, contexts)
    assert set(daily.basin.str[7:]) == set(json.loads(frozen.read_text())["gauge_ids"])
    reviewed = screen_reports(pd.read_csv(report_source, dtype={"gauge_id": str, "EVENT_ID": str, "EPISODE_ID": str}).fillna(""))
    for r in reviewed.itertuples():
        match = re.fullmatch(r"[A-Z]+([+-]\d+)", r.CZ_TIMEZONE)
        assert match and int(match.group(1)) == int(daily.loc[daily.basin.eq(r.basin), "weather_utc_offset_hours"].iloc[0])
    regression, reg_audit = prepare_regression(daily)
    classified, events = prepare_classification(daily, reviewed)
    classification = classified.loc[classified.eligible].copy()
    tables = {"regression": regression, "classification": classification}
    for name, table in tables.items():
        assert not table.duplicated(["basin", "date"]).any()
        assert complete_predictors(table).all()
        assert (table.feature_end_date < table.date).all()
        assert set(table.basin) == set(daily.basin)
    target_name = {"regression": "target_streamflow_mm_day", "classification": "target_reported_event_start"}
    coverage = []
    for name, table in tables.items():
        for split in SPLITS:
            raw = daily.loc[daily.split.eq(split)]
            for basin, group in raw.groupby("basin"):
                kept = table.loc[table.split.eq(split) & table.basin.eq(basin)]
                coverage.append({"task": name, "split": split, "basin": basin, "calendar_rows": len(group),
                                 "eligible_rows": len(kept), "excluded_rows": len(group)-len(kept),
                                 "positive_rows": int(kept[target_name[name]].sum()) if name == "classification" else None})
    coverage = pd.DataFrame(coverage)
    numeric_missingness = daily.groupby(["split", "basin"])[NUMERIC_FEATURES + ["streamflow"]].agg(lambda x: int((~np.isfinite(x)).sum()))
    smoke = []
    for name, table in tables.items():
        train = table.loc[table.split.eq("train"), FEATURES]
        preprocessor = make_preprocessor().fit(train)
        for split in SPLITS:
            values = preprocessor.transform(table.loc[table.split.eq(split), FEATURES])
            assert np.isfinite(values).all()
            smoke.append({"task": name, "split": split, "rows": len(values), "transformed_columns": values.shape[1],
                          "fit_partition": "train_only", "finite": True})
    out_dir = root / "data/processed/baselines"
    result_dir = root / "results/baseline_readiness"
    out_dir.mkdir(exist_ok=True); result_dir.mkdir(exist_ok=True)
    regression.to_csv(out_dir / "discharge_regression_2015_2024.csv", index=False)
    classification.to_csv(out_dir / "reported_flash_flood_classification_2015_2024.csv", index=False)
    reviewed.to_csv(result_dir / "noaa_report_screening.csv", index=False)
    events.to_csv(result_dir / "collapsed_report_episode_starts.csv", index=False)
    reg_audit.to_csv(result_dir / "regression_row_audit.csv", index=False)
    classified[KEYS + ["target_reported_event_start", "label_evidence", "actual_flood_status", "episode_ids", "event_ids",
                      "multiple_episode_start", "eligible", "eligible_buffer3_sensitivity", "target_buffer3_sensitivity",
                      "missing_predictors", "predictor_quality_excluded", "strict_approved_quality_eligible"]].to_csv(result_dir / "classification_row_audit.csv", index=False)
    coverage.to_csv(result_dir / "split_basin_coverage.csv", index=False)
    numeric_missingness.to_csv(result_dir / "missing_values_by_split_basin.csv")
    daily.groupby(["split", "basin"])[["target_quality_excluded", "predictor_quality_excluded", "strict_target_quality_eligible", "strict_predictor_quality_eligible"]].sum().to_csv(result_dir / "discharge_quality_by_split_basin.csv")
    pd.DataFrame(smoke).to_csv(result_dir / "preprocessing_smoke_check.csv", index=False)
    summary = {}
    for name, table in tables.items():
        summary[name] = {}
        for split in SPLITS:
            g = table.loc[table.split.eq(split)]
            info = {"rows": len(g), "basins": int(g.basin.nunique()), "date_start": str(g.date.min().date()),
                    "date_end": str(g.date.max().date())}
            if name == "classification":
                info.update(positive_start_days=int(g.target_reported_event_start.sum()),
                            weak_background_days=int(g.target_reported_event_start.eq(0).sum()),
                            unique_noaa_episodes=len({e for ids in g.episode_ids for e in ids.split(";") if e}))
            summary[name][split] = info
    manifest = {"numeric_features": NUMERIC_FEATURES, "categorical_features": CATEGORICAL_FEATURES,
                "feature_count_before_one_hot": len(FEATURES), "splits": SPLITS,
                "prediction_timing": "Target on date D; predictors end on D-1; nominal local-standard midnight D.",
                "availability_limit": "Retrospective sources; publication latency and operational availability not validated.",
                "missing_values": "Complete predictor rows; regression also requires observed nonnegative target; never zero-fill.",
                "discharge_quality": {"excluded_codes": sorted(EXCLUDED_DISCHARGE_CODES),
                                      "main_policy": "Exclude unavailable/censored/equipment-flagged Q from target and both lagged Q inputs. Retain other finite qualified/provisional values with metadata flags.",
                                      "strict_sensitivity": "Require Approved and no codes except DRY/REVISED for both lag inputs; regression also requires strict target quality. Use strict_approved_quality_eligible as a metadata filter, never a predictor."},
                "classification_target": "First retained NOAA report start per basin/episode; merge multiple episodes on same basin/date.",
                "background": "All complete days outside +/-7 days of ALL candidate intervals, buffers clipped to partitions overlapped by the original interval. Label 0 is weak, not verified non-flood.",
                "sensitivity": "A separate +/-3-day eligibility and target is saved in the full classification row audit.",
                "class_weight": "balanced is a starting experiment; probabilities are not calibrated flood probabilities.",
                "regression_target": "target_streamflow_mm_day", "classification_target_column": "target_reported_event_start",
                "evaluation": {"regression": ["MAE", "RMSE", "per-basin errors", "comparison to identical-row persistence"],
                               "classification": ["precision", "recall", "average precision", "false alarms per evaluated basin-year", "episode-level detection"]},
                "threshold_policy": "Choose decision threshold using validation only and a stated false-alarm/miss tradeoff. Never assume 0.5 or the discharge 95th percentile is a flood threshold.",
                "do_not_use_as_predictors": [c for c in daily if c not in FEATURES],
                "review_holds": REVIEW_HOLDS}
    (result_dir / "feature_and_label_policy.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    report = {"regression_status": "ready_for_retrospective_baseline_training",
              "classification_status": "ready_for_experimental_report_proxy_baseline_only",
              "verified_flash_flood_classifier_status": "not_ready_labels_are_not_verified_flood_ground_truth",
              "source_calendar_rows": len(daily), "source_report_records": len(reviewed),
              "retained_report_records": int(reviewed.accepted_for_report_proxy.sum()),
              "quarantined_report_records": int((~reviewed.accepted_for_report_proxy).sum()),
              "retained_basin_episode_starts": len(events), "unique_positive_basin_dates_before_feature_exclusion": int(classified.target_reported_event_start.eq(1).sum()),
              "summary": summary, "prediction_models_fitted": False, "holdout_prediction_scores_computed": False,
              "preprocessor_smoke_check": "Passed; fitted on training rows only; transformed all partitions, no model fitting.",
              "checks": ["source weather lags and rolling windows", "observed discharge lags and units", "17 frozen basins",
                         "complete predictor matrices", "date-based shared basin splits", "unique basin-date rows", "timezone agreement",
                         "placeholder quarantine", "uncertain-interval background exclusion", "episode start deduplication"],
              "remaining_limits": ["No confirmed flood-negative labels or independent inundation verification.",
                                   "Small positive counts and dependence between storms/basins; report uncertainty.",
                                   "Complete-case exclusions reduce coverage; inspect per-basin audit, especially Tuckahoe.",
                                   "Daily retrospective inputs do not establish subdaily onset or operational forecast availability.",
                                   "Screening is source-text quality control, not an independent human hydrologic adjudication."]}
    (result_dir / "readiness_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    assert all(sha256((root / p).read_bytes()).hexdigest() == h for p, h in source_hashes.items())
    provenance = {"created_utc": datetime.now(timezone.utc).isoformat(), "input_sha256": source_hashes,
                  "preparation_script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
                  "output_sha256": {str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest()
                                     for p in list(out_dir.glob("*.csv")) + list(result_dir.glob("*.csv"))},
                  "runtime": {p: importlib.metadata.version(p) for p in ["pandas", "numpy", "scikit-learn"]}}
    (result_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
