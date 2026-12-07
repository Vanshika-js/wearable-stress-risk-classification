"""Tests for the scientific/ML corrections: SVM calibration, LOSO isolation, final-test isolation, fold classes,
active features and training/inference consistency. All data is SYNTHETIC; nothing here validates anything on real WESAD."""
import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from tests import helpers
import config
import train
from config import PreprocessConfig, TrainConfig
from src.evaluation.splits import FoldClassError, check_fold_classes, group_folds, select_test_subjects
from src.features.definitions import feature_names
from src.models.registry import SPECS, GroupCalibratedSVC, build_pipeline, fit_pipeline
from src.models.trainer import find_inactive_features, loso_nested, run_training
from src.prediction.predictor import StressPredictor
from src.preprocessing.pipeline import process_subject


def _toy(n_groups=6, per=30, seed=0):
    rng = np.random.RandomState(seed)
    y = np.tile([0, 1, 2], n_groups * per // 3)
    X = rng.randn(len(y), 5); X[:, 0] += y
    return X, y, np.repeat([f"S{i}" for i in range(n_groups)], per)


class TestSvmGroupCalibration(unittest.TestCase):
    def test_calibration_folds_disjoint_by_participant_and_cover_everyone(self):
        X, y, g = _toy()
        m = GroupCalibratedSVC(C=2.0, class_weight="balanced", n_splits=3, random_state=0).fit(X, y, groups=g)
        self.assertEqual(len(m.calibration_splits_), 3)
        for tr, te in m.calibration_splits_:
            self.assertFalse(set(tr) & set(te))
        self.assertEqual(sorted(sum((te for _, te in m.calibration_splits_), [])), sorted(set(g)))
        P = m.predict_proba(X)
        self.assertTrue(np.allclose(P.sum(1), 1.0)); self.assertEqual(P.shape, (len(y), 3))

    def test_groups_are_mandatory_no_silent_fallback(self):
        X, y, _ = _toy()
        with self.assertRaises(ValueError):
            GroupCalibratedSVC().fit(X, y)
        pipe = build_pipeline(SPECS["svm"], {"C": 1.0}, TrainConfig())
        with self.assertRaises(ValueError):
            fit_pipeline(pipe, SPECS["svm"], X, y, TrainConfig(), groups=None)

    def test_trainer_records_disjoint_calibration_and_smote_is_rejected(self):
        out = run_training(helpers.feature_table("wrist", 10), "wrist", helpers.fast_cfg(("svm",)))   # SVM needs >= 2 participants per training part
        cal = out["results"]["svm"]["calibration"]
        self.assertTrue(cal["calibration_folds_disjoint_by_participant"])
        self.assertIn("participant-grouped", cal["method"])
        cfg = helpers.fast_cfg(("svm",)); cfg.use_smote = True
        with self.assertRaises(ValueError):
            run_training(helpers.feature_table("wrist", 10), "wrist", cfg)

    def test_too_few_participants_gives_clear_error(self):
        X, y, g = _toy(n_groups=1)
        with self.assertRaises(ValueError) as cm:
            GroupCalibratedSVC().fit(X, y, groups=g)
        self.assertIn("at least 2 participants", str(cm.exception))

    def test_no_deprecated_probability_svc(self):
        est = SPECS["svm"].build({"C": 1.0}, 0, True, 1, False)
        self.assertIsInstance(est, GroupCalibratedSVC)


class TestLosoIsolation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = helpers.feature_table("wrist")
        cls.cfg = helpers.fast_cfg(("logreg",))
        subs = sorted(set(cls.df.subject), key=lambda s: (len(s), s))
        cls.test_subjects = select_test_subjects(subs, cls.cfg.n_test_subjects, cls.cfg.seed)
        cls.dev = cls.df[~cls.df.subject.isin(cls.test_subjects)].reset_index(drop=True)
        cls.names = [n for n in feature_names("wrist") if cls.dev[n].notna().all() and cls.dev[n].nunique() > 1]

    def _run(self, dev):
        X, y, g = dev[self.names].to_numpy(float), dev["label"].to_numpy(int), dev["subject"].to_numpy(str)
        return loso_nested(SPECS["logreg"], X, y, g, dev, self.cfg, [])

    def test_only_development_participants_and_one_fold_each(self):
        out = run_training(self.df, "wrist", helpers.fast_cfg(("logreg",)))
        self.assertEqual(set(out["loso"]["subject"]), set(out["split"]["development_subjects"]))
        self.assertFalse(set(out["loso"]["subject"]) & set(out["split"]["test_subjects"]))
        self.assertEqual(len(out["results"]["logreg"]["loso_fold_info"]), len(out["split"]["development_subjects"]))
        self.assertIn("threshold", out["loso"].columns)

    def test_heldout_participant_cannot_influence_its_own_fold_choices(self):
        frame, info = self._run(self.dev)
        sid = info[1]["subject"]
        altered = self.dev.copy()
        rng = np.random.RandomState(5)
        m = altered.subject == sid
        altered.loc[m, self.names] = rng.randn(int(m.sum()), len(self.names)) * 50      # wreck this participant's features
        altered.loc[m, "label"] = rng.permutation(altered.loc[m, "label"].to_numpy())  # and scramble labels
        frame2, info2 = self._run(altered)
        a = next(i for i in info if i["subject"] == sid); b = next(i for i in info2 if i["subject"] == sid)
        self.assertEqual(a["params"], b["params"]); self.assertEqual(a["threshold"], b["threshold"])
        # sanity: that participant's predictions DO change (so the perturbation was real) ...
        pa = frame[frame.subject == sid]["p_stress"].to_numpy(); pb = frame2[frame2.subject == sid]["p_stress"].to_numpy()
        self.assertFalse(np.allclose(pa, pb))
        # ... and another participant's fold is allowed to differ because it trains on the altered data
        other = next(i["subject"] for i in info if i["subject"] != sid)
        self.assertFalse(np.allclose(frame[frame.subject == other]["p_stress"], frame2[frame2.subject == other]["p_stress"]))


class TestFinalTestSetIsolation(unittest.TestCase):
    def test_heldout_participants_cannot_change_any_development_decision(self):
        df = helpers.feature_table("wrist")
        cfg = helpers.fast_cfg(("logreg", "rf")); cfg.run_loso = False
        a = run_training(df, "wrist", cfg)
        names = feature_names("wrist")
        df2 = df.copy(); m = df2.subject.isin(a["split"]["test_subjects"])
        rng = np.random.RandomState(9)
        df2.loc[m, names] = rng.randn(int(m.sum()), len(names)) * 100
        df2.loc[m, "label"] = rng.permutation(df2.loc[m, "label"].to_numpy())
        b = run_training(df2, "wrist", cfg)
        self.assertEqual(a["split"]["test_subjects"], b["split"]["test_subjects"])
        self.assertEqual(a["best_model"], b["best_model"])
        self.assertEqual(a["active_features"], b["active_features"])
        for k in a["results"]:
            ra, rb = a["results"][k], b["results"][k]
            self.assertEqual(ra["threshold"], rb["threshold"]); self.assertEqual(ra["params"], rb["params"])
            self.assertEqual(ra["dev_oof_at_threshold"], rb["dev_oof_at_threshold"])
        pd.testing.assert_frame_equal(a["oof"], b["oof"])
        pd.testing.assert_frame_equal(a["importance"]["permutation"], b["importance"]["permutation"])
        pd.testing.assert_frame_equal(a["importance"]["rf"], b["importance"]["rf"])
        self.assertEqual(a["feature_stats"], b["feature_stats"])
        # the wrecked held-out data must have changed ONLY the final held-out evaluation
        self.assertNotEqual(a["results"]["rf"]["test_at_threshold"], b["results"]["rf"]["test_at_threshold"])

    def test_protocol_documents_isolation(self):
        out = run_training(helpers.feature_table("wrist"), "wrist", helpers.fast_cfg(("logreg",)))
        self.assertIn("development", out["protocol"]["explainability"])
        self.assertIn("phase 4", out["protocol"]["held_out_first_accessed"])


class TestFoldClassChecks(unittest.TestCase):
    def test_training_fold_missing_class_raises(self):
        with self.assertRaises(FoldClassError):
            check_fold_classes(np.array([0, 0, 1, 1]), np.array([0, 1, 2]), "demo fold")

    def test_validation_fold_missing_class_warns_and_is_recorded(self):
        rec = []
        with self.assertLogs("src.evaluation.splits", level="WARNING"):
            check_fold_classes(np.array([0, 1, 2, 0]), np.array([0, 0, 1]), "demo fold", warnings_out=rec)
        self.assertEqual(len(rec), 1); self.assertIn("Amusement", rec[0])

    def test_group_folds_unfixable_missing_class_raises(self):
        y = np.array([0, 1] * 30 + [2] * 10); g = np.array(["A"] * 30 + ["B"] * 30 + ["C"] * 10)   # class 2 only in participant C
        with self.assertRaises(FoldClassError):
            group_folds(y, g, 3, 0, "demo")

    def test_group_folds_return_complete_folds_when_possible(self):
        X, y, g = _toy(8, 30)
        for tr, te in group_folds(y, g, 4, 0):
            self.assertEqual(set(y[tr]), {0, 1, 2}); self.assertEqual(set(y[te]), {0, 1, 2})
            self.assertFalse(set(g[tr]) & set(g[te]))

    def test_trainer_rejects_development_without_a_class(self):
        df = helpers.feature_table("wrist").copy()
        subs = sorted(set(df.subject), key=lambda s: (len(s), s))
        test = select_test_subjects(subs, 2, TrainConfig().seed)
        df = df[~((df.label == 2) & ~df.subject.isin(test))]          # amusement survives only in held-out participants
        with self.assertRaises(ValueError) as cm:
            run_training(df, "wrist", helpers.fast_cfg(("logreg",)))
        self.assertIn("Development participants", str(cm.exception))


class TestActiveFeaturesAndConsistency(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        df = helpers.feature_table("wrist").copy()
        df["wrist_acc_x_mean"] = np.nan          # all-NaN in development data
        df["wrist_temp_range"] = 1.0              # constant
        cls.df = df
        cls.out = run_training(df, "wrist", helpers.fast_cfg(("logreg", "rf")))
        root = Path(tempfile.mkdtemp(prefix="wsr_active_"))
        cls.store = train.save_artifacts(cls.out, "synthetic", PreprocessConfig(), helpers.fast_cfg(), 7, root=root)
        cls.pred = StressPredictor(cls.store)

    def test_inactive_features_found_on_development_data_only_and_recorded(self):
        inact = self.out["feature_quality"]["inactive_features"]
        self.assertEqual(inact["wrist_acc_x_mean"], "all_nan"); self.assertEqual(inact["wrist_temp_range"], "constant")
        self.assertNotIn("wrist_acc_x_mean", self.out["active_features"])
        self.assertEqual(len(self.out["feature_names"]), 41)                       # schema metadata unchanged
        self.assertEqual(self.store.metadata()["feature_names"], feature_names("wrist"))
        self.assertEqual(self.store.metadata()["active_features"], self.out["active_features"])

    def test_find_inactive_features_unit(self):
        d = pd.DataFrame({"a": [1.0, 1.0], "b": [np.nan, np.nan], "c": [1.0, 2.0], "d": [np.inf, np.inf]})
        self.assertEqual(find_inactive_features(d, list("abcd")), {"a": "constant", "b": "all_nan", "d": "all_nan"})

    def test_training_and_prediction_use_identical_feature_order(self):
        self.assertEqual(self.pred.model_features, self.out["active_features"])
        self.assertEqual(len(self.pred.pipeline().named_steps["imputer"].statistics_), len(self.out["active_features"]))
        t = self.out["test"]; key = self.out["best_model"]; t = t[t.model == key].sort_values(["subject", "window_start_s"]).reset_index(drop=True)
        sub = self.df.merge(t[["subject", "window_start_s"]], on=["subject", "window_start_s"]).sort_values(["subject", "window_start_s"]).reset_index(drop=True)
        np.testing.assert_allclose(self.pred.predict_features(sub)["p_stress"].to_numpy(), t["p_stress"].to_numpy(), atol=1e-9)

    def test_column_order_and_all_nan_or_inactive_inputs_do_not_matter(self):
        sub = self.df[self.df.subject == "S2"].reset_index(drop=True)
        base = self.pred.predict_features(sub)["p_stress"].to_numpy()
        shuffled = sub[list(reversed(sub.columns))]
        np.testing.assert_allclose(self.pred.predict_features(shuffled)["p_stress"].to_numpy(), base, atol=1e-12)
        changed = sub.copy(); changed["wrist_acc_x_mean"] = 123.0; changed["wrist_temp_range"] = -5.0   # inactive columns are ignored
        np.testing.assert_allclose(self.pred.predict_features(changed)["p_stress"].to_numpy(), base, atol=1e-12)

    def test_nan_input_equals_training_median_imputation(self):
        sub = self.df[self.df.subject == "S2"].head(6).reset_index(drop=True)
        feat = self.pred.model_features[3]
        med = float(self.pred.pipeline().named_steps["imputer"].statistics_[3])
        a = sub.copy(); a[feat] = np.nan
        b = sub.copy(); b[feat] = med
        np.testing.assert_allclose(self.pred.predict_features(a)["p_stress"].to_numpy(), self.pred.predict_features(b)["p_stress"].to_numpy(), atol=1e-12)

    def test_raw_signal_path_matches_training_features(self):
        rec = helpers.subject(0)
        f_labeled, _, _, _ = process_subject(rec.signals("wrist"), rec.labels, "wrist", PreprocessConfig(), "S2")
        f_raw, _, _, _ = process_subject(rec.signals("wrist"), None, "wrist", PreprocessConfig(), "S2")
        m = f_labeled.merge(f_raw, on="window_start_s", suffixes=("_a", "_b"))
        self.assertGreater(len(m), 5)
        for n in feature_names("wrist"):
            np.testing.assert_allclose(m[n + "_a"].to_numpy(float), m[n + "_b"].to_numpy(float), equal_nan=True, err_msg=n)

    def test_schema_hash_and_model_width_mismatch_detected(self):
        import json
        meta_path = self.store.dir / "metadata.json"; original = meta_path.read_text(encoding="utf-8")
        try:
            meta = json.loads(original); meta["feature_schema_hash"] = "deadbeef"; meta_path.write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaises(ValueError):
                StressPredictor(self.store)
            meta = json.loads(original); meta["active_features"] = meta["active_features"][:-1]; meta_path.write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaises(ValueError):
                StressPredictor(self.store).pipeline()
        finally:
            meta_path.write_text(original, encoding="utf-8")

    def test_cache_reuse_refuses_changed_settings(self):
        with tempfile.TemporaryDirectory() as d:
            csv = Path(d) / "features_wrist.csv"; csv.write_text("x\n1\n")
            with self.assertRaises(RuntimeError):
                train._check_cache(csv, "wrist", PreprocessConfig(), "synthetic")      # no settings record
            from src.features.definitions import schema_hash
            from src.utils.io_utils import save_json
            save_json({"preprocess": PreprocessConfig().to_dict(), "schema_hash": schema_hash("wrist"), "data_source": "synthetic"}, Path(d) / "features_wrist.meta.json")
            train._check_cache(csv, "wrist", PreprocessConfig(), "synthetic")          # identical settings: fine
            with self.assertRaises(RuntimeError):
                train._check_cache(csv, "wrist", PreprocessConfig(window_s=30.0), "synthetic")


if __name__ == "__main__":
    unittest.main()
