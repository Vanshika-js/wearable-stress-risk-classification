import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from tests import helpers
import config
from src.data.raw_csv import SchemaError
from src.explainability.explain import local_contributions
from src.models.registry import proba_full, to_matrix
from src.prediction.predictor import StressPredictor
from src.prediction.risk import RiskConfig
from src.prediction.schema import validate_feature_frame
from src.reporting.builder import build_report_data
from src.reporting.history import HistoryDB
from src.reporting.pdf_report import generate_report


class TestPredictor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store, cls.out = helpers.trained_store("wrist")
        cls.pred = StressPredictor(cls.store)
        cls.feats = helpers.feature_table("wrist")

    def test_probabilities_and_columns(self):
        sub = self.feats[self.feats.subject == "S2"]
        out = self.pred.predict_features(sub)
        P = out[[f"p_{c.lower()}" for c in config.CLASS_NAMES]].to_numpy()
        self.assertTrue(np.allclose(P.sum(1), 1.0, atol=1e-6))
        self.assertEqual(len(out), len(sub))
        for c in ("predicted_class", "risk_category", "confidence_level", "threshold_override"):
            self.assertIn(c, out.columns)

    def test_predictions_reproduce_training_outputs(self):
        """Reloaded artifacts must give exactly the probabilities the trainer produced."""
        test_df = self.out["test"]; key = self.out["best_model"]
        t = test_df[test_df.model == key].reset_index(drop=True)
        sub = self.feats.merge(t[["subject", "window_start_s"]], on=["subject", "window_start_s"]).sort_values(["subject", "window_start_s"]).reset_index(drop=True)
        got = self.pred.predict_features(sub)["p_stress"].to_numpy()
        want = t.sort_values(["subject", "window_start_s"])["p_stress"].to_numpy()
        np.testing.assert_allclose(got, want, atol=1e-9)

    def test_higher_threshold_never_adds_stress_predictions(self):
        sub = self.feats[self.feats.subject == "S3"]
        lo = (self.pred.predict_features(sub, threshold=0.2)["predicted_class"] == "Stress").sum()
        hi = (self.pred.predict_features(sub, threshold=0.9)["predicted_class"] == "Stress").sum()
        self.assertLessEqual(hi, lo)

    def test_schema_validation(self):
        names = self.pred.feature_names
        with self.assertRaises(SchemaError):
            validate_feature_frame(self.feats[names[:-3]], names)
        with self.assertRaises(SchemaError):
            validate_feature_frame(pd.DataFrame(columns=names), names)
        bad = self.feats[names].copy(); bad[names[0]] = "abc"
        self.assertEqual(len(validate_feature_frame(bad, names)), len(bad))   # non-numeric -> NaN, still imputable
        allnan = self.feats[names].copy(); allnan[names] = "x"
        with self.assertRaises(SchemaError):
            validate_feature_frame(allnan, names)

    def test_raw_signals_use_same_pipeline(self):
        rec = helpers.make_synthetic_subject("S20", 11)
        out, feats, _, _ = self.pred.predict_signals(rec.signals("wrist"), "S20")
        self.assertEqual(len(out), len(feats)); self.assertGreater(len(out), 5)
        with self.assertRaises(ValueError):
            self.pred.predict_signals({k: v[: int(10 * config.RAW_FS["wrist"][k])] for k, v in rec.wrist.items()}, "short")

    def test_local_explanation(self):
        row = self.feats.iloc[10]
        contrib, lines = self.pred.explain_window(row)
        self.assertEqual(len(contrib), len(self.pred.model_features))
        self.assertTrue(np.isfinite(contrib["contribution"]).all())
        pipe = self.pred.pipeline()
        # setting a feature to its training median must not change the explanation's reference probability
        c0 = local_contributions(pipe, np.array(pipe.named_steps["imputer"].statistics_), self.pred.model_features)
        np.testing.assert_allclose(c0["contribution"].to_numpy(), 0.0, atol=1e-9)


class TestReportingAndHistory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store, _ = helpers.trained_store("wrist")
        cls.pred = StressPredictor(cls.store)

    def test_pdf_generated_from_real_prediction(self):
        feats = helpers.feature_table("wrist")
        pred = self.pred.predict_features(feats[feats.subject == "S4"])
        data = build_report_data(self.pred, pred, "S4 (synthetic test)", RiskConfig())
        self.assertEqual(data["summary"]["n_windows"], len(pred))
        self.assertAlmostEqual(data["summary"]["mean_stress_prob"], float(pred["p_stress"].mean()))
        with tempfile.TemporaryDirectory() as d:
            path = generate_report(Path(d) / "r.pdf", data)
            raw = path.read_bytes()
            self.assertTrue(raw.startswith(b"%PDF")); self.assertGreater(len(raw), 5000)

    def test_report_requires_all_fields(self):
        with tempfile.TemporaryDirectory() as d, self.assertRaises(ValueError):
            generate_report(Path(d) / "x.pdf", {"report_id": "X"})

    def test_history_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            db = HistoryDB(Path(d) / "h.sqlite3")
            db.add_prediction(sample_id="S2", source="participant", data_source="synthetic", sensor="wrist", model="rf", threshold=0.5,
                              n_windows=10, mean_stress_prob=0.3, max_stress_prob=0.9, overall_risk="HIGH", n_stress_windows=4)
            db.add_report(report_id="WSR-1", sample_id="S2", sensor="wrist", model="rf", data_source="synthetic", overall_risk="HIGH", path="/x.pdf")
            self.assertEqual(len(db.predictions()), 1); self.assertEqual(db.reports()["report_id"].iloc[0], "WSR-1")
            db2 = HistoryDB(Path(d) / "h.sqlite3")        # persists across "restarts"
            self.assertEqual(len(db2.predictions()), 1)
            db2.clear(); self.assertTrue(db2.predictions().empty)


if __name__ == "__main__":
    unittest.main()
