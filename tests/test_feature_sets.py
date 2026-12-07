"""Feature sets A0 / A0r / A1 / A_time, label independence, fold-local selection and A1 train/predict consistency (SYNTHETIC data)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from tests import helpers
import config
import train
from config import PreprocessConfig, TrainConfig
from src.explainability import explain
from src.features.definitions import feature_names
from src.features import feature_sets as FS
from src.models.artifacts import ArtifactStore, list_variants
from src.models.registry import SPECS, FoldLocalSelector, build_pipeline, fit_pipeline, proba_full
from src.models.trainer import run_training
from src.prediction.predictor import StressPredictor

EXPECTED_A1 = {   # name -> formula, exactly as pre-registered in protocol v2 (NOT to be changed using Stage 1 results)
    "A1_log_eda_mean": "ln(eda_mean + eps)", "A1_eda_cv": "eda_std / (eda_mean + eps)", "A1_eda_slope_rel": "eda_slope / (eda_mean + eps)",
    "A1_eda_diff_rel": "eda_diff_mean_abs / (eda_mean + eps)", "A1_eda_phasic_rel": "eda_phasic_std / (eda_tonic_mean + eps)",
    "A1_eda_range_rel": "eda_range / (eda_mean + eps)", "A1_eda_scr_count": "eda_scr_count", "A1_eda_scr_amp_rel": "eda_scr_amp_mean / (eda_tonic_mean + eps)",
    **{f"A1_temp_{n}": f"temp_{n}" for n in ("std", "range", "slope", "delta")},
    **{f"A1_bvp_{n}": f"bvp_{n}" for n in ("hr_mean", "hr_std", "ibi_mean", "sdnn", "rmssd", "pnn50", "n_peaks", "valid_ibi_ratio")},
    **{f"A1_acc_{n}": f"acc_{n}" for n in ("x_std", "y_std", "z_std", "mag_std", "intensity")}}
REMOVED_A0R = {"wrist_acc_x_mean", "wrist_acc_y_mean", "wrist_acc_z_mean", "wrist_temp_mean", "wrist_temp_min", "wrist_temp_max",
               "wrist_bvp_std", "wrist_bvp_range", "wrist_bvp_amp_mean"}
RAW = feature_names("wrist")


def table():
    return helpers.feature_table("wrist", 8).copy()


class TestDefinitions(unittest.TestCase):
    def test_a1_is_exactly_the_preregistered_25(self):
        self.assertEqual({n: f for n, _s, _k, f, _d in FS.A1_SPEC}, EXPECTED_A1)            # same 25 names AND the same formulas, in the same dict
        self.assertEqual(FS.A1_NAMES, list(EXPECTED_A1))                                      # and in the same (priority) order
        self.assertEqual(len(FS.A1_NAMES), 25)
        self.assertEqual(pd.Series([s for _n, s, _k, _f, _d in FS.A1_SPEC]).value_counts().to_dict(), {"EDA": 8, "BVP": 8, "ACC": 5, "TEMP": 4})
        self.assertEqual(pd.Series([k for _n, _s, k, _f, _d in FS.A1_SPEC]).value_counts().to_dict(), {"unchanged": 18, "derived": 7})
        self.assertEqual(FS.EDA_EPS, 0.05)

    def test_set_sizes_and_removed_proxies(self):
        self.assertEqual(FS.arm_feature_names("A0"), RAW)
        self.assertEqual(set(FS.A0R_REMOVED), REMOVED_A0R)
        self.assertEqual(FS.arm_feature_names("A0r"), [n for n in RAW if n not in REMOVED_A0R]); self.assertEqual(len(FS.arm_feature_names("A0r")), 32)
        self.assertEqual(FS.arm_feature_names("A_time"), ["elapsed_time_s"])
        with self.assertRaises(ValueError):
            FS.arm_feature_names("A4")

    def test_derived_formulas_and_unchanged_copies(self):
        df, eps = table(), 0.05
        a1 = FS.build_feature_set(df, "A1", eps)
        self.assertEqual(list(a1.columns), FS.A1_NAMES); self.assertEqual(len(a1), len(df)); self.assertTrue(a1.index.equals(df.index))
        e, t = df.wrist_eda_mean + eps, df.wrist_eda_tonic_mean + eps
        np.testing.assert_allclose(a1.A1_log_eda_mean, np.log(e)); np.testing.assert_allclose(a1.A1_eda_cv, df.wrist_eda_std / e)
        np.testing.assert_allclose(a1.A1_eda_phasic_rel, df.wrist_eda_phasic_std / t); np.testing.assert_allclose(a1.A1_eda_scr_amp_rel, df.wrist_eda_scr_amp_mean / t)
        for n, _s, kind, formula, _d in FS.A1_SPEC:
            if kind == "unchanged":
                np.testing.assert_array_equal(a1[n].to_numpy(), df["wrist_" + formula].to_numpy())
        np.testing.assert_array_equal(FS.build_feature_set(df, "A_time")["elapsed_time_s"].to_numpy(), df.window_start_s.to_numpy())

    def test_non_finite_and_non_positive_inputs_never_produce_inf(self):
        df = table().head(5)
        df.loc[df.index[0], "wrist_eda_mean"] = -0.05          # mean + eps == 0
        df.loc[df.index[1], "wrist_eda_std"] = np.inf
        a1 = FS.build_feature_set(df, "A1", 0.05)
        self.assertFalse(np.isinf(a1.to_numpy()).any()); self.assertTrue(np.isnan(a1.iloc[0].A1_log_eda_mean)); self.assertTrue(np.isnan(a1.iloc[0].A1_eda_cv))

    def test_wrist_only_and_bad_input_rejected(self):
        with self.assertRaises(ValueError):
            FS.build_feature_set(table().drop(columns=["wrist_eda_mean"]), "A1")
        with self.assertRaises(ValueError):
            FS.build_feature_set(table(), "A9")
        df = helpers.feature_table("chest", 4)
        with self.assertRaises(ValueError):
            run_training(df, "chest", helpers.fast_cfg(("logreg",)), feature_set="A1")
        with self.assertRaises(ValueError):
            run_training(table(), "wrist", helpers.fast_cfg(("logreg",)), feature_set="A_time")          # control only


class TestLabelAndParticipantIndependence(unittest.TestCase):
    def test_features_ignore_labels_purity_and_participant_columns(self):
        df = table()
        meta = ["subject", "label", "label_raw", "purity", "window_end_s"]
        for arm in ("A0", "A0r", "A1", "A_time"):
            full = FS.build_feature_set(df, arm)
            stripped = FS.build_feature_set(df.drop(columns=[c for c in meta if c in df.columns]), arm)
            pd.testing.assert_frame_equal(full, stripped)                                   # labels/purity/participant ids are not needed
            shuffled = df.copy()
            rng = np.random.RandomState(0)
            for c in ("label", "label_raw", "purity"):
                shuffled[c] = rng.permutation(shuffled[c].to_numpy())
            shuffled["subject"] = rng.permutation(shuffled["subject"].to_numpy())
            pd.testing.assert_frame_equal(full, FS.build_feature_set(shuffled, arm))          # changing them changes nothing

    def test_each_row_depends_only_on_itself(self):
        df = table(); full = FS.build_feature_set(df, "A1")
        sub = df.sample(frac=0.4, random_state=1)                                            # different rows, different order
        pd.testing.assert_frame_equal(FS.build_feature_set(sub, "A1"), full.loc[sub.index])

    def test_other_participants_cannot_change_a_participants_features(self):
        df = table(); base = FS.build_feature_set(df, "A1")
        other = df.copy(); m = other.subject != "S2"
        other.loc[m, [c for c in RAW]] = other.loc[m, RAW] * 7.0 + 3.0
        np.testing.assert_array_equal(FS.build_feature_set(other, "A1").loc[~m].to_numpy(), base.loc[~m].to_numpy())

    def test_scale_free_features_are_invariant_to_participant_gain_but_absolute_ones_are_not(self):
        df = table(); sc = df.copy(); m = sc.subject == "S4"
        for c in ("eda_mean", "eda_std", "eda_min", "eda_max", "eda_range", "eda_tonic_mean", "eda_phasic_std", "eda_phasic_max", "eda_slope", "eda_diff_mean_abs", "eda_scr_amp_mean"):
            sc.loc[m, "wrist_" + c] *= 4.0
        a, b = FS.build_feature_set(df, "A1", 1e-12), FS.build_feature_set(sc, "A1", 1e-12)
        for n in ("A1_eda_cv", "A1_eda_slope_rel", "A1_eda_diff_rel", "A1_eda_phasic_rel", "A1_eda_range_rel", "A1_eda_scr_amp_rel"):
            np.testing.assert_allclose(a.loc[m, n].to_numpy(float), b.loc[m, n].to_numpy(float), rtol=1e-6, equal_nan=True, err_msg=n)
        self.assertFalse(np.allclose(FS.build_feature_set(df, "A0").loc[m, "wrist_eda_mean"], FS.build_feature_set(sc, "A0").loc[m, "wrist_eda_mean"]))


class TestFoldLocalSelector(unittest.TestCase):
    def test_drops_constant_nan_and_redundant_first_listed_wins(self):
        rng = np.random.RandomState(0); a = rng.randn(200)
        X = np.column_stack([a, a * 2 + 1e-3 * rng.randn(200), rng.randn(200), np.full(200, 3.0), np.full(200, np.nan), -a ** 3 + 1e-4 * rng.randn(200)])
        sel = FoldLocalSelector(0.95).fit(X)
        self.assertEqual(sel.get_support().tolist(), [True, False, True, False, False, False])      # col1 and col5 duplicate col0 (|rho| ~ 1): earliest kept
        self.assertEqual(sel.transform(X).shape, (200, 2))
        self.assertEqual(FoldLocalSelector(None).fit(X).get_support().tolist(), [True, True, True, False, False, True])   # no redundancy filter: only constants/NaN dropped

    def test_selection_is_fitted_on_training_rows_only(self):
        rng = np.random.RandomState(1); X = rng.randn(120, 3); X[:100, 2] = 5.0               # column 2 constant in the TRAINING rows
        train, held = X[:100], X[100:]
        s1 = FoldLocalSelector(0.95).fit(train)
        self.assertFalse(s1.get_support()[2])                                                  # dropped although it varies in the held-out rows
        held2 = held.copy(); held2[:, 0] = held2[:, 1]                                         # change held-out rows arbitrarily
        s2 = FoldLocalSelector(0.95).fit(train)
        np.testing.assert_array_equal(s1.get_support(), s2.get_support())
        self.assertEqual(s1.transform(held2).shape[1], 2)

    def test_errors(self):
        with self.assertRaises(ValueError):
            FoldLocalSelector(0.95).fit(np.ones((10, 3)))
        with self.assertRaises(ValueError):
            FoldLocalSelector(1.5).fit(np.random.randn(10, 3))

    def test_pipeline_wiring_default_unchanged_and_selector_inside_pipeline(self):
        X, y = np.random.RandomState(0).randn(150, 6), np.tile([0, 1, 2], 50); X[:, 0] += y
        g = np.repeat(list("abcdefghij"), 15)
        p_default = build_pipeline(SPECS["logreg"], {"C": 1.0}, TrainConfig())
        self.assertEqual(list(p_default.named_steps), ["imputer", "scaler", "model"])            # original behaviour untouched
        cfg = TrainConfig(redundancy_threshold=0.95)
        p = fit_pipeline(build_pipeline(SPECS["logreg"], {"C": 1.0}, cfg), SPECS["logreg"], np.column_stack([X, X[:, 0] * 2]), y, cfg, g)
        self.assertEqual(list(p.named_steps), ["imputer", "selector", "scaler", "model"])
        self.assertFalse(p.named_steps["selector"].get_support()[-1])                            # the duplicate column was dropped inside the fold
        self.assertEqual(proba_full(p, np.column_stack([X, X[:, 0] * 2])).shape, (150, 3))

    def test_explanation_helpers_map_back_to_all_columns(self):
        X, y = np.random.RandomState(0).randn(150, 4), np.tile([0, 1, 2], 50); X[:, 0] += y
        X = np.column_stack([X, X[:, 0] * 2]); names = list("abcde")
        cfg = TrainConfig(redundancy_threshold=0.95)
        p = fit_pipeline(build_pipeline(SPECS["rf"], {"max_depth": 4, "min_samples_leaf": 1}, cfg), SPECS["rf"], X, y, cfg, np.repeat(list("abcde"), 30))
        self.assertEqual(explain.selected_mask(p, 5).tolist(), [True, True, True, True, False])
        imp = explain.rf_importance(p, names); self.assertEqual(sorted(imp.feature), names)       # every input column is reported
        self.assertEqual(float(imp.set_index("feature").importance["e"]), 0.0); self.assertAlmostEqual(float(imp.importance.sum()), 1.0, places=6)
        self.assertEqual(explain.to_full(p, np.ones((2, 4)), 5)[:, 4].tolist(), [0.0, 0.0])
        plain = fit_pipeline(build_pipeline(SPECS["rf"], {"max_depth": 4, "min_samples_leaf": 1}, TrainConfig()), SPECS["rf"], X, y, TrainConfig(), np.repeat(list("abcde"), 30))
        self.assertTrue(explain.selected_mask(plain, 5).all())


class TestTrainerAndPredictorWithFeatureSets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = helpers.feature_table("wrist", 8)
        cls.cfg = helpers.fast_cfg(("logreg", "rf")); cls.cfg.redundancy_threshold = 0.95; cls.cfg.run_loso = False
        cls.out = run_training(cls.df, "wrist", cls.cfg, feature_set="A1")
        cls.root = Path(tempfile.mkdtemp(prefix="wsr_fs_"))
        cls.store = train.save_artifacts(cls.out, "synthetic", PreprocessConfig(), cls.cfg, 8, root=cls.root, variant="A1t")
        cls.pred = StressPredictor(cls.store)

    def test_trainer_uses_arm_features_and_records_protocol(self):
        o = self.out
        self.assertEqual(o["feature_set"], "A1"); self.assertEqual(len(o["feature_names"]), 41); self.assertEqual(o["arm_features"], FS.A1_NAMES)
        self.assertTrue(set(o["active_features"]) <= set(FS.A1_NAMES)); self.assertIn("A1", o["protocol"]["feature_set"])
        self.assertIn("0.95", o["protocol"]["fold_local_selector"]); self.assertFalse(set(o["split"]["test_subjects"]) & set(o["split"]["development_subjects"]))

    def test_explicit_test_participants_are_honoured_and_validated(self):
        out = run_training(self.df, "wrist", self.cfg, test_subjects=["S9", "S3"])
        self.assertEqual(out["split"]["test_subjects"], ["S3", "S9"]); self.assertEqual(set(out["test"].subject), {"S3", "S9"})
        for bad in (["S99"], ["S2", "S3", "S4", "S5", "S6", "S7"]):
            with self.assertRaises(ValueError):
                run_training(self.df, "wrist", self.cfg, test_subjects=bad)

    def test_variant_artifacts_live_in_their_own_folder_and_are_never_overwritten(self):
        self.assertTrue(str(self.store.dir).endswith("wrist__A1t")); self.assertFalse((self.root / "wrist").exists())
        self.assertEqual(list_variants("synthetic", "wrist", self.root), ["A1t"])
        with self.assertRaises(RuntimeError):
            train.save_artifacts(self.out, "synthetic", PreprocessConfig(), self.cfg, 8, root=self.root, variant="A1t")
        with self.assertRaises(ValueError):
            ArtifactStore("synthetic", "wrist", self.root, "../x")

    def test_predictor_reproduces_training_probabilities_from_raw_window_features(self):
        self.assertEqual(self.pred.feature_set, "A1"); self.assertEqual(self.pred.model_features, self.out["active_features"])
        self.assertEqual(len(self.pred.feature_names), 41)                                        # uploads still use the existing 41-feature schema
        key = self.out["best_model"]; t = self.out["test"]; t = t[t.model == key].sort_values(["subject", "window_start_s"]).reset_index(drop=True)
        sub = self.df.merge(t[["subject", "window_start_s"]], on=["subject", "window_start_s"]).sort_values(["subject", "window_start_s"]).reset_index(drop=True)
        np.testing.assert_allclose(self.pred.predict_features(sub)["p_stress"].to_numpy(), t["p_stress"].to_numpy(), atol=1e-9)
        shuffled = sub[list(reversed(sub.columns))]
        np.testing.assert_allclose(self.pred.predict_features(shuffled)["p_stress"].to_numpy(), t["p_stress"].to_numpy(), atol=1e-9)

    def test_model_vector_explanations_and_raw_signal_path(self):
        row = self.df.iloc[10]
        np.testing.assert_allclose(self.pred.model_vector(row), FS.build_feature_set(self.df.iloc[[10]], "A1")[self.pred.model_features].to_numpy(float)[0])
        contrib, lines = self.pred.explain_window(row)
        self.assertEqual(set(contrib.feature), set(self.pred.model_features)); self.assertFalse(contrib.description.isna().any())
        self.assertTrue(all(not l.startswith("A1_") for l in lines))                                # plain-language descriptions, not raw names
        rec = helpers.make_synthetic_subject("S30", 11)
        out, feats, _, _ = self.pred.predict_signals(rec.signals("wrist"), "S30")
        self.assertEqual(len(out), len(feats))


if __name__ == "__main__":
    unittest.main()
