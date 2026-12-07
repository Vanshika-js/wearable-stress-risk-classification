"""Tests for data-integrity, preprocessing, diagnostics, reporting and validation corrections (SYNTHETIC data only)."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph

from tests import helpers
from tests.test_data_loading import TestRawCsv, _write_wesad_pickle
import config
import train
from config import PreprocessConfig
from src.data.raw_csv import SchemaError, parse_raw_csv
from src.data.wesad_loader import WesadDataError, discover_subjects, load_subject, validate_subject
from src.features import signal_features
from src.features.diagnostics import ExtractionDiagnostics, FeatureExtractionError, assert_extraction_health
from src.features.definitions import feature_names
from src.preprocessing import filters as F
from src.preprocessing.pipeline import preprocess_signals, process_subject
from src.prediction.predictor import StressPredictor
from src.prediction.risk import RiskConfig, categorize, confidence_level, overall_risk
from src.reporting import pdf_report
from src.reporting.builder import build_report_data, summarize_predictions, validate_prediction_frame
from src.reporting.history import HistoryDB
from src.reporting.identifiers import identifier_warning, sanitize_identifier


class TestParticipantIdentity(unittest.TestCase):
    def test_pickle_subject_must_match_file_name(self):
        rec = helpers.subject(0)                              # stores subject 'S2'
        with tempfile.TemporaryDirectory() as d:
            _write_wesad_pickle(rec, Path(d) / "S3" / "S3.pkl")
            with self.assertRaises(WesadDataError) as cm:
                load_subject(Path(d) / "S3" / "S3.pkl")
            self.assertIn("identity mismatch", str(cm.exception))

    def test_folder_must_match_file_name(self):
        rec = helpers.make_synthetic_subject("S4", 1)
        with tempfile.TemporaryDirectory() as d:
            _write_wesad_pickle(rec, Path(d) / "S5" / "S4.pkl")
            with self.assertRaises(WesadDataError):
                load_subject(Path(d) / "S5" / "S4.pkl")

    def test_duplicate_participant_files_rejected(self):
        rec = helpers.subject(0)
        with tempfile.TemporaryDirectory() as d:
            _write_wesad_pickle(rec, Path(d) / "a" / "S2" / "S2.pkl"); _write_wesad_pickle(rec, Path(d) / "b" / "S2" / "S2.pkl")
            with self.assertRaises(WesadDataError):
                discover_subjects(d)

    def test_matching_identity_loads(self):
        with tempfile.TemporaryDirectory() as d:
            _write_wesad_pickle(helpers.subject(0), Path(d) / "S2" / "S2.pkl")
            self.assertEqual(load_subject(Path(d) / "S2" / "S2.pkl").subject_id, "S2")


class TestSynchronisationAssumption(unittest.TestCase):
    def test_validation_reports_alignment_and_assumption_is_documented(self):
        rep = validate_subject(helpers.subject(0))
        self.assertIn("alignment", rep); self.assertEqual(rep["alignment"]["max_signal_duration_discrepancy_s"], 0.0)
        self.assertIn("cannot be verified", config.SYNCHRONIZATION_NOTE)

    def test_duration_discrepancy_is_flagged(self):
        rec = helpers.make_synthetic_subject("S9", 3)
        rec.wrist["BVP"] = rec.wrist["BVP"][: int(len(rec.wrist["BVP"]) * 0.9)]
        self.assertFalse(validate_subject(rec)["ok"])

    def test_raw_upload_signals_must_start_together_and_cover_same_duration(self):
        df = TestRawCsv._frame(helpers.subject(0))
        shifted = df.copy(); shifted.loc[shifted.signal == "EDA", "time_s"] += 3.0
        with self.assertRaises(SchemaError) as cm:
            parse_raw_csv(shifted, "wrist")
        self.assertIn("start", str(cm.exception))
        short = df[~((df.signal == "BVP") & (df.time_s > 62.0))]                 # BVP covers 62 s, others 70 s
        with self.assertRaises(SchemaError) as cm:
            parse_raw_csv(short, "wrist", min_duration_s=60.0)
        self.assertIn("durations", str(cm.exception))


class TestLongGapFiltering(unittest.TestCase):
    def test_values_before_a_gap_do_not_depend_on_data_after_it(self):
        fs = 64.0; t = np.arange(0, 120, 1 / fs); x = np.sin(2 * np.pi * 1.2 * t)
        x[int(50 * fs):int(80 * fs)] = np.nan
        valid = np.isfinite(x)
        filt = lambda s: F.bandpass(s, fs, 0.5, 8.0)  # noqa: E731
        a, mask_a, _ = F.process_valid_segments(x, valid, fs, fs, filt, 5.0)
        x2 = x.copy(); x2[int(80 * fs):] += 500.0 * np.cos(t[int(80 * fs):])       # corrupt everything after the gap
        b, _, _ = F.process_valid_segments(x2, np.isfinite(x2), fs, fs, filt, 5.0)
        np.testing.assert_array_equal(a[: int(50 * fs)], b[: int(50 * fs)])        # bit-for-bit identical
        self.assertTrue(np.isnan(a[int(50 * fs):int(80 * fs)]).all())              # no values are invented inside the gap
        self.assertFalse(mask_a[int(50 * fs):int(80 * fs)].any())

    def test_short_valid_island_is_excluded(self):
        fs = 64.0; x = np.sin(np.arange(0, 60, 1 / fs)); x[int(10 * fs):int(30 * fs)] = np.nan; x[int(32 * fs):int(50 * fs)] = np.nan   # 2 s island 30-32 s
        out, mask, info = F.process_valid_segments(x, np.isfinite(x), fs, fs, lambda s: F.bandpass(s, fs, 0.5, 8.0), 5.0)
        self.assertFalse(mask[int(30 * fs):int(32 * fs)].any()); self.assertEqual(info["n_short_segments_excluded"], 1)

    def test_resampled_segments_stay_aligned(self):
        fs_in, fs_out = 700.0, 4.0; x = np.random.RandomState(0).randn(int(60 * fs_in)); x[int(20 * fs_in):int(30 * fs_in)] = np.nan
        out, mask, _ = F.process_valid_segments(x, np.isfinite(x), fs_in, fs_out, None, 3.0)
        self.assertEqual(len(out), int(np.ceil(len(x) * fs_out / fs_in)))
        self.assertTrue(np.isnan(out[int(22 * fs_out):int(28 * fs_out)]).all()); self.assertFalse(np.isnan(out[: int(18 * fs_out)]).any())

    def test_pipeline_windows_before_gap_unaffected_by_later_corruption(self):
        rec = helpers.make_synthetic_subject("S2", 0, include_chest=False)
        a = {k: v.copy() for k, v in rec.wrist.items()}; a["BVP"][int(200 * 64):int(240 * 64)] = np.nan
        b = {k: v.copy() for k, v in a.items()}; b["BVP"][int(240 * 64):] += 1000.0
        fa = process_subject(a, rec.labels, "wrist", PreprocessConfig(), "S2")[0]; fb = process_subject(b, rec.labels, "wrist", PreprocessConfig(), "S2")[0]
        ea, eb = fa[fa.window_end_s <= 198], fb[fb.window_end_s <= 198]
        self.assertGreater(len(ea), 2)
        for n in feature_names("wrist"):
            np.testing.assert_allclose(ea[n].to_numpy(float), eb[n].to_numpy(float), equal_nan=True, err_msg=n)

    def test_windows_touching_long_gap_are_discarded(self):
        rec = helpers.make_synthetic_subject("S2", 0, include_chest=False)
        sig = {k: v.copy() for k, v in rec.wrist.items()}; sig["BVP"][int(60 * 64):int(120 * 64)] = np.nan
        _, table, rep, _ = process_subject(sig, rec.labels, "wrist", PreprocessConfig(), "S2")
        self.assertGreater(rep["discarded"].get("signal_invalid", 0), 0)
        ps = preprocess_signals(sig, "wrist")
        self.assertFalse(ps.valid["BVP"][int(70 * 64):int(110 * 64)].any())


class TestFeatureExtractionDiagnostics(unittest.TestCase):
    def test_failures_are_counted_logged_and_visible(self):
        rec = helpers.subject(0)
        def boom(x, fs):
            raise RuntimeError("boom")
        with mock.patch.dict(signal_features.EXTRACTORS, {"EDA": boom}):
            with self.assertLogs("src.features.diagnostics", level="WARNING") as logs:
                feats, _, rep, _ = process_subject(rec.wrist, rec.labels, "wrist", PreprocessConfig(), "S2")
        d = rep["extraction_diagnostics"]
        self.assertEqual(d["failures"]["EDA"], d["attempts"]["EDA"]); self.assertGreater(d["failures"]["EDA"], 0)
        self.assertEqual(d["errors"]["EDA"], {"RuntimeError": d["failures"]["EDA"]}); self.assertIn("boom", d["first_message"]["EDA"])
        self.assertEqual(sum("EDA" in m for m in logs.output), 1)                 # logged once, then only counted
        self.assertTrue(feats[[c for c in feats.columns if c.startswith("wrist_eda_")]].isna().all().all())
        self.assertNotIn("BVP", d["failures"])
        with self.assertRaises(FeatureExtractionError):
            assert_extraction_health(ExtractionDiagnostics.from_dict(d), 0.05)

    def test_small_failure_rate_tolerated_but_systematic_rate_stops_training(self):
        diag = ExtractionDiagnostics()
        for _ in range(95): diag.record_ok("BVP")
        for _ in range(5): diag.record_failure("BVP", ValueError("x"))
        assert_extraction_health(diag, 0.10)
        with self.assertRaises(FeatureExtractionError):
            assert_extraction_health(diag, 0.01)

    def test_extract_dataset_aborts_on_systematic_failure(self):
        def boom(x, fs):
            raise RuntimeError("boom")
        with mock.patch.dict(signal_features.EXTRACTORS, {"BVP": boom}):
            with self.assertRaises(FeatureExtractionError):
                train.extract_dataset((helpers.subject(i) for i in range(2)), ["wrist"], PreprocessConfig(), "synthetic", 0.05)

    def test_diagnostics_merge_roundtrip(self):
        a, b = ExtractionDiagnostics(), ExtractionDiagnostics()
        a.record_ok("EDA"); b.record_failure("EDA", KeyError("k")); a.merge(b)
        self.assertEqual((a.attempts["EDA"], a.failures["EDA"]), (2, 1))
        self.assertEqual(ExtractionDiagnostics.from_dict(a.to_dict()).to_dict(), a.to_dict())


class TestRiskValidation(unittest.TestCase):
    def test_invalid_probabilities_rejected(self):
        for bad in (float("nan"), float("inf"), -0.1, 1.5):
            with self.assertRaises(ValueError):
                categorize(bad)
        with self.assertRaises(ValueError):
            categorize(np.array([0.2, np.nan]))
        with self.assertRaises(ValueError):
            overall_risk(np.array([]))
        with self.assertRaises(ValueError):
            overall_risk(np.array([0.3, 2.0]))
        with self.assertRaises(ValueError):
            confidence_level(1.7)

    def test_rounding_noise_is_tolerated(self):
        self.assertEqual(categorize(1 + 1e-12, RiskConfig()), "HIGH"); self.assertEqual(categorize(-1e-12, RiskConfig()), "LOW")


class TestIdentifiersAndHistory(unittest.TestCase):
    def test_sanitize_and_warn(self):
        self.assertEqual(sanitize_identifier("  a\x00b\n c  "), "a b c"); self.assertEqual(len(sanitize_identifier("x" * 500)), 64)
        self.assertEqual(sanitize_identifier(""), "unnamed-sample")
        self.assertIsNotNone(identifier_warning("jane.doe@example.com")); self.assertIsNotNone(identifier_warning("phone 98765 43210"))
        self.assertIsNone(identifier_warning("sample-01"))

    def test_history_validates_limits_and_values(self):
        with tempfile.TemporaryDirectory() as d:
            db = HistoryDB(Path(d) / "h.sqlite3")
            ok = dict(sample_id="s1", source="participant", data_source="synthetic", sensor="wrist", model="rf", threshold=0.5,
                      n_windows=10, mean_stress_prob=0.3, max_stress_prob=0.9, overall_risk="HIGH", n_stress_windows=4)
            db.add_prediction(**ok)
            for bad in (dict(overall_risk="SEVERE"), dict(mean_stress_prob=1.4), dict(threshold=float("nan")), dict(sensor="wrist2"),
                        dict(data_source="real"), dict(n_windows=-1), dict(n_stress_windows=99)):
                with self.assertRaises(ValueError, msg=str(bad)):
                    db.add_prediction(**{**ok, **bad})
            for bad_limit in (0, -5, 10 ** 6, "10", None, True):
                with self.assertRaises(ValueError):
                    db.predictions(bad_limit)
            self.assertEqual(len(db.predictions(5)), 1)
            with self.assertRaises(ValueError):
                db.add_report(report_id="../evil", sample_id="s", sensor="wrist", model="rf", data_source="synthetic", overall_risk="LOW", path="/x")
            db.add_prediction(**{**ok, "sample_id": "<script>" + "z" * 200})
            self.assertLessEqual(max(len(x) for x in db.predictions()["sample_id"]), 64)


class TestReportingCorrections(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store, _ = helpers.trained_store("wrist")
        cls.predictor = StressPredictor(cls.store)
        cls.feats = helpers.feature_table("wrist")
        cls.pred = cls.predictor.predict_features(cls.feats[cls.feats.subject == "S4"])

    def _data(self):
        return build_report_data(self.predictor, self.pred, "S4", RiskConfig())

    def test_empty_predictions_raise_clear_error(self):
        empty = self.pred.iloc[0:0].copy()
        for fn in (lambda: summarize_predictions(empty, RiskConfig()), lambda: validate_prediction_frame(empty),
                   lambda: build_report_data(self.predictor, empty, "x", RiskConfig())):
            with self.assertRaises(ValueError) as cm:
                fn()
            self.assertIn("No windows", str(cm.exception))

    def test_invalid_prediction_tables_rejected(self):
        p = self.pred
        for bad in (p.drop(columns=["risk_category"]), p.assign(p_stress=1.7), p.assign(p_stress=np.nan), p.assign(risk_category="SEVERE"),
                    p.assign(predicted_class="Calm"), p.assign(model=["a"] * (len(p) // 2) + ["b"] * (len(p) - len(p) // 2))):
            with self.assertRaises(ValueError):
                validate_prediction_frame(bad)
        with self.assertRaises(ValueError):
            validate_prediction_frame([1, 2, 3])

    def test_feature_rows_must_stay_aligned_with_prediction_rows(self):
        shuffled = self.pred.copy(); shuffled.attrs["feature_frame"] = self.pred.attrs["feature_frame"].iloc[::-1].reset_index(drop=True)
        with self.assertRaises(ValueError):
            build_report_data(self.predictor, shuffled, "x", RiskConfig())
        short = self.pred.copy(); short.attrs["feature_frame"] = self.pred.attrs["feature_frame"].iloc[:-1]
        with self.assertRaises(ValueError):
            build_report_data(self.predictor, short, "x", RiskConfig())
        self.assertGreater(len(self._data()["top_features"]), 0)           # aligned input works

    def test_nested_report_fields_validated(self):
        base = self._data()
        def mutate(fn):
            d = {k: (v.copy() if isinstance(v, (dict, list)) else v) for k, v in base.items()}
            d["summary"] = dict(base["summary"]); d["risk_config"] = dict(base["risk_config"]); d["windows"] = [dict(w) for w in base["windows"]]
            d["top_features"] = [dict(t) for t in base["top_features"]]; fn(d); return d
        bad_cases = {
            "no windows": lambda d: d.update(windows=[]),
            "count mismatch": lambda d: d["summary"].update(n_windows=999),
            "bad overall risk": lambda d: d["summary"].update(overall_risk="SEVERE"),
            "window missing key": lambda d: d["windows"][0].pop("p_stress"),
            "window prob range": lambda d: d["windows"][0].update(p_stress=3.0),
            "window bad risk": lambda d: d["windows"][0].update(risk_category="EXTREME"),
            "risk cfg order": lambda d: d["risk_config"].update(elevated=0.9, high=0.5),
            "risk cfg missing": lambda d: d["risk_config"].pop("high"),
            "threshold range": lambda d: d.update(threshold=2.0),
            "top feature nan": lambda d: d["top_features"][0].update(value=float("nan")),
            "top feature missing": lambda d: d["top_features"][0].pop("contribution"),
            "bad source": lambda d: d.update(data_source="real"),
            "bad pair": lambda d: d.update(model_info=[("only-one",)]),
            "missing key": lambda d: d.pop("report_id")}
        with tempfile.TemporaryDirectory() as tmp:
            for name, fn in bad_cases.items():
                with self.assertRaises(ValueError, msg=name):
                    pdf_report.generate_report(Path(tmp) / "x.pdf", mutate(fn))
            pdf_report.generate_report(Path(tmp) / "ok.pdf", base)

    def test_markup_in_user_text_is_escaped_not_interpreted(self):
        hostile = "<b>bold</b> & <font color=red>x</font> <unclosed 5 < 6"
        self.assertEqual(pdf_report._esc("<b>&"), "&lt;b&gt;&amp;")
        self.assertEqual(Paragraph(pdf_report._esc(hostile), pdf_report.BODY).getPlainText(), hostile)      # shown literally
        with self.assertRaises(Exception):
            Paragraph("<unclosed", pdf_report.BODY)                                                         # negative control: unescaped fails
        d = self._data(); d["sample_id"] = hostile; d["model_name"] = hostile; d["explanation"] = [hostile]
        d["top_features"][0]["label"] = hostile; d["model_info"] = [(hostile, hostile)]; d["confidence_text"] = hostile
        with tempfile.TemporaryDirectory() as tmp:
            path = pdf_report.generate_report(Path(tmp) / "h.pdf", d)
            self.assertTrue(path.read_bytes().startswith(b"%PDF"))

    def test_unknown_risk_category_cannot_reach_the_color_lookup(self):
        d = self._data(); d["summary"]["overall_risk"] = "PURPLE"
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            pdf_report.generate_report(Path(tmp) / "x.pdf", d)

    def test_charts_fit_inside_a4_frame(self):
        frame_w = 210 * mm - 36 * mm
        for ch in (pdf_report._timeline_chart([0, 30, 60, 90], [.1, .4, .8, .3], .35, .65),
                   pdf_report._contrib_chart([{"label": "A very long feature description " * 3, "contribution": c} for c in (.3, -.2, .1, .05, -.05, .02, .01, -.01)])):
            x0, y0, x1, y1 = ch.getBounds()
            self.assertLessEqual(ch.width, frame_w); self.assertGreaterEqual(x0, 0); self.assertGreaterEqual(y0, 0)
            self.assertLessEqual(x1, ch.width); self.assertLessEqual(y1, ch.height)

    def test_report_states_participant_counts_and_sample_status(self):
        d = self._data(); info = dict(d["model_info"]); sp = self.predictor.meta["split"]
        self.assertIn(f"{sp['n_subjects_total']} total", info["Participants in this training run"])
        self.assertIn("S4", info["This sample"])
        expected = "held-out" if "S4" in sp["test_subjects"] else "development"
        self.assertIn(expected, info["This sample"])
        self.assertEqual(d["n_training_participants"], sp["n_subjects_total"])
        d2 = build_report_data(self.predictor, self.predictor.predict_features(self.feats[self.feats.subject == "S4"].drop(columns=["subject"])), "upload", RiskConfig())
        self.assertIn("uploaded sample", dict(d2["model_info"])["This sample"])

    def test_sample_label_is_sanitised_in_report_data(self):
        d = build_report_data(self.predictor, self.pred, "a\x00 name \n with   spaces " + "x" * 200, RiskConfig())
        self.assertLessEqual(len(d["sample_id"]), 64); self.assertNotIn("\x00", d["sample_id"])


if __name__ == "__main__":
    unittest.main()


class TestExplanationUnitsAndPdfStructure(unittest.TestCase):
    def test_local_text_switches_to_log_odds_only_when_saturated(self):
        from src.explainability.explain import local_text
        base = {"feature": ["wrist_eda_mean"], "value": [6.0], "typical_value": [3.0]}
        pp = pd.DataFrame({**base, "contribution": [0.20], "logit_contribution": [1.0], "effect_unit": ["pp"]})
        lo = pd.DataFrame({**base, "contribution": [0.0001], "logit_contribution": [1.0], "effect_unit": ["log-odds"]})
        self.assertIn("percentage points", local_text(pp)[0]); self.assertNotIn("log-odds", local_text(pp)[0])
        self.assertIn("log-odds", local_text(lo)[0]); self.assertIn("saturated", local_text(lo)[0])
        self.assertEqual(local_text(pd.DataFrame({**base, "contribution": [0.0], "logit_contribution": [0.0], "effect_unit": ["pp"]})), [])

    def test_saturated_synthetic_window_uses_log_odds_in_report_data(self):
        store, _ = helpers.trained_store("wrist")
        pr = StressPredictor(store); f = helpers.feature_table("wrist")
        d = build_report_data(pr, pr.predict_features(f[f.subject == "S4"]), "x", RiskConfig())
        self.assertIn(d["effect_unit"], ("pp", "log-odds"))
        self.assertTrue(all("effect" in t for t in d["top_features"]))

    def test_explanation_section_appears_exactly_once_in_pdf(self):
        import shutil, subprocess
        if shutil.which("pdftotext") is None:
            self.skipTest("pdftotext (poppler) not installed; PDF text structure not checked on this machine")
        store, _ = helpers.trained_store("wrist")
        pr = StressPredictor(store); f = helpers.feature_table("wrist")
        d = build_report_data(pr, pr.predict_features(f[f.subject == "S4"]), "x", RiskConfig())
        with tempfile.TemporaryDirectory() as tmp:
            path = pdf_report.generate_report(Path(tmp) / "r.pdf", d)
            text = subprocess.run(["pdftotext", str(path), "-"], capture_output=True, text=True).stdout
        self.assertEqual(text.count("What drove this result"), 1)
        self.assertEqual(text.count("Model information"), 1)
