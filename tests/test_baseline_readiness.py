"""Behavioral safeguards for scientific targets and labels (stdlib unittest)."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

MODULE_PATH = Path(__file__).resolve().parents[1] / "model/prepare_baseline_data.py"


class ReadinessTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(MODULE_PATH.exists(), "The baseline readiness module has not been implemented")
        spec = importlib.util.spec_from_file_location("readiness", MODULE_PATH)
        self.m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.m)

    def frame(self):
        dates = pd.date_range("2020-01-01", periods=32)
        f = pd.DataFrame({"date": dates, "basin": "camels_00000001"})
        for name in self.m.NUMERIC_FEATURES:
            if name not in {"season_sin", "season_cos"}:
                f[name] = 1.0
        f["streamflow"] = np.arange(32, dtype=float)
        f["weather_utc_offset_hours"] = -6
        return self.m.add_prediction_calendar(f)

    def report(self, event, start, end=None, episode=None, text="Road flooded."):
        return {"gauge_id": "00000001", "EVENT_ID": str(event),
                "EPISODE_ID": str(episode or event), "begin_date": start,
                "end_date": end or start, "EVENT_NARRATIVE": text,
                "EPISODE_NARRATIVE": "Heavy rain.", "CZ_TIMEZONE": "CST-6"}

    def test_missing_targets_and_features_are_excluded_without_zero_fill(self):
        f = self.frame()
        f.loc[2, "streamflow"] = np.nan
        f.loc[3, "streamflow_previous_day"] = np.nan
        out, audit = self.m.prepare_regression(f)
        self.assertEqual(len(out), 30)
        self.assertNotIn(f.loc[2, "date"], set(out.date))
        self.assertTrue(audit.loc[2, "missing_target"])
        self.assertTrue(audit.loc[3, "missing_predictors"])
        self.assertEqual(out.iloc[0].target_streamflow_mm_day, 0)

    def test_target_is_date_D_and_predictors_end_on_D_minus_one(self):
        f = self.frame()
        out, _ = self.m.prepare_regression(f)
        self.assertEqual(out.iloc[5].target_streamflow_mm_day, 5)
        self.assertEqual(out.iloc[5].feature_end_date, pd.Timestamp("2020-01-05"))
        self.assertEqual(out.iloc[5].issue_time_utc, pd.Timestamp("2020-01-06T06:00:00Z"))
        self.assertEqual(out.iloc[5].persistence_prediction_mm_day, 1)

    def test_placeholders_are_quarantined_even_with_real_episode_text(self):
        reviewed = self.m.screen_reports(pd.DataFrame([
            self.report(1, "2020-01-10", text="This is a test."),
            self.report(2, "2020-01-20", text="Road closed by floodwater.")]))
        self.assertFalse(reviewed.iloc[0].accepted_for_report_proxy)
        self.assertTrue(reviewed.iloc[1].accepted_for_report_proxy)

    def test_duplicate_reports_and_same_day_episodes_do_not_inflate_cases(self):
        reports = pd.DataFrame([
            self.report(1, "2020-01-10", episode=1),
            self.report(2, "2020-01-11", episode=1),
            self.report(3, "2020-01-10", episode=2)])
        reviewed = self.m.screen_reports(reports)
        out, events = self.m.prepare_classification(self.frame(), reviewed)
        positives = out.loc[out.target_reported_event_start.eq(1)]
        self.assertEqual(len(positives), 1)
        self.assertEqual(len(events), 2)
        self.assertTrue(positives.iloc[0].multiple_episode_start)
        self.assertTrue(out.loc[out.date.eq("2020-01-11"), "target_reported_event_start"].isna().all())

    def test_quarantined_intervals_are_not_turned_into_background(self):
        reviewed = self.m.screen_reports(pd.DataFrame([
            self.report(1, "2020-01-10", "2020-01-11", text="This is a test.")]))
        out, _ = self.m.prepare_classification(self.frame(), reviewed)
        self.assertTrue(out.loc[out.date.between("2020-01-03", "2020-01-18"),
                                "target_reported_event_start"].isna().all())
        self.assertEqual(out.loc[out.date.eq("2020-01-02"), "target_reported_event_start"].iloc[0], 0)

    def test_shared_storm_across_year_split_is_quarantined(self):
        reviewed = self.m.screen_reports(pd.DataFrame([
            self.report(1, "2020-12-31", episode=9),
            self.report(2, "2021-01-01", episode=9)]))
        self.assertFalse(reviewed.accepted_for_report_proxy.any())
        self.assertTrue(reviewed.quality_flags.str.contains("episode_crosses_split").all())

    def test_feature_allowlist_excludes_outcomes_and_current_day_inputs(self):
        forbidden = {"streamflow", "rainfall", "temperature", "high_flow", "high_flow_threshold_mm_day",
                     "matched_flash_report_count", "historical_cohort_group", "report_status"}
        self.assertFalse(forbidden.intersection(self.m.NUMERIC_FEATURES + self.m.CATEGORICAL_FEATURES))
        f = self.frame()
        f.loc[0, "date"] = pd.Timestamp("2021-01-01")
        f = self.m.add_prediction_calendar(f.drop(columns=["split", "feature_end_date", "issue_time_utc",
                                                         "season_sin", "season_cos"]))
        self.assertEqual(f.iloc[0].split, "validation")

    def test_one_report_spanning_split_boundary_is_quarantined(self):
        reviewed = self.m.screen_reports(pd.DataFrame([
            self.report(1, "2020-12-31", "2021-01-01")]))
        self.assertFalse(reviewed.iloc[0].accepted_for_report_proxy)

    def test_future_partition_report_cannot_change_training_background(self):
        frame = self.frame()
        frame["date"] = pd.date_range("2020-12-20", periods=len(frame))
        frame = self.m.add_prediction_calendar(frame)
        reviewed = self.m.screen_reports(pd.DataFrame([self.report(1, "2021-01-03")]))
        out, _ = self.m.prepare_classification(frame, reviewed)
        dec29 = out.loc[out.date.eq("2020-12-29")].iloc[0]
        self.assertFalse(pd.isna(dec29.target_reported_event_start), "Future report leaked into training exclusion mask")
        self.assertEqual(dec29.target_reported_event_start, 0)
        self.assertTrue(dec29.eligible)

    def test_missing_predictors_cannot_enter_classification_matrix(self):
        frame = self.frame()
        frame.loc[9, "streamflow_previous_day"] = np.nan
        reviewed = self.m.screen_reports(pd.DataFrame([self.report(1, "2020-01-10")]))
        out, _ = self.m.prepare_classification(frame, reviewed)
        self.assertEqual(out.loc[9, "target_reported_event_start"], 1)
        self.assertFalse(out.loc[9, "eligible"])
        self.assertTrue(out.loc[9, "missing_predictors"])

    def test_preprocessing_fit_uses_training_values_and_factories_stay_unfitted(self):
        train = self.frame()
        train.loc[0, "rainfall_previous_day"] = 33
        transform = self.m.make_preprocessor().fit(train[self.m.FEATURES])
        before = transform.named_transformers_["numeric"].mean_.copy()
        validation = self.frame()
        validation["rainfall_previous_day"] = 100000
        self.assertTrue(np.isfinite(transform.transform(validation[self.m.FEATURES])).all())
        np.testing.assert_array_equal(transform.named_transformers_["numeric"].mean_, before)
        self.assertEqual(before[0], 2)
        self.assertFalse(hasattr(self.m.make_regression_pipeline().named_steps["model"], "coef_"))
        self.assertFalse(hasattr(self.m.make_classification_pipeline().named_steps["model"], "coef_"))

    def test_censored_or_unavailable_discharge_is_not_an_exact_target_or_lag(self):
        frame = self.frame()
        frame["approval_status"] = "Approved"
        frame["qualifier"] = ""
        frame.loc[5, "qualifier"] = "['LESSTHAN']"
        frame.loc[10, "qualifier"] = "['ESTIMATED']"
        frame.loc[15, "qualifier"] = "['UNAVAIL']"
        self.assertTrue(hasattr(self.m, "add_discharge_quality"), "Discharge quality policy is missing")
        frame = self.m.add_discharge_quality(frame)
        out, audit = self.m.prepare_regression(frame)
        self.assertTrue(audit.loc[5, "target_quality_excluded"])
        self.assertTrue(audit.loc[6, "predictor_quality_excluded"])
        self.assertTrue(audit.loc[7, "predictor_quality_excluded"])
        self.assertFalse(audit.loc[15, "eligible"])
        self.assertTrue(audit.loc[10, "eligible"])
        self.assertFalse(out.loc[out.date.eq(frame.loc[10, "date"]), "strict_approved_quality_eligible"].iloc[0])


if __name__ == "__main__":
    unittest.main()
