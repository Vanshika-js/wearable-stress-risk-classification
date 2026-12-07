import unittest

import numpy as np
import pandas as pd

from tests import helpers
import config
from src.evaluation.metrics import compute_metrics, fbeta, selection_score
from src.evaluation.splits import LeakageError, assert_no_leakage, group_folds, leave_one_subject_out, select_test_subjects
from src.evaluation.thresholds import select_threshold, sweep_thresholds
from src.models.trainer import run_training
from src.prediction.decision import decide
from src.prediction.risk import RiskConfig, categorize, confidence_level, overall_risk


class TestDecisionAndRisk(unittest.TestCase):
    P = np.array([[0.5, 0.3, 0.2], [0.2, 0.4, 0.4], [0.1, 0.8, 0.1], [0.6, 0.35, 0.05]])

    def test_threshold_rule(self):
        dec, arg, ov = decide(self.P, 0.3)
        self.assertEqual(dec.tolist(), [1, 1, 1, 1])
        self.assertEqual(ov.tolist(), [True, False, False, True])
        dec2, _, ov2 = decide(self.P, 0.9)
        self.assertEqual(dec2.tolist(), [0, 2, 0, 0])      # falls back to best NON-stress class, never silently relabelled
        self.assertTrue(ov2[2])
        dec3, arg3, ov3 = decide(self.P, None)
        self.assertEqual(dec3.tolist(), arg3.tolist()); self.assertFalse(ov3.any())

    def test_risk_categories_and_config_validation(self):
        r = RiskConfig(0.35, 0.65)
        self.assertEqual([categorize(p, r) for p in (0.0, 0.349, 0.35, 0.649, 0.65, 1.0)], ["LOW", "LOW", "ELEVATED", "ELEVATED", "HIGH", "HIGH"])
        with self.assertRaises(ValueError):
            RiskConfig(0.7, 0.5)
        self.assertEqual(confidence_level(0.6), "High"); self.assertEqual(confidence_level(0.3), "Moderate"); self.assertEqual(confidence_level(0.05), "Low")

    def test_overall_risk_not_hidden_by_mean(self):
        sustained = np.array([0.03] * 10 + [0.95] * 5)   # mean 0.34 would be LOW
        self.assertEqual(overall_risk(sustained), "HIGH")
        self.assertEqual(overall_risk(np.full(15, 0.03)), "LOW")
        self.assertEqual(overall_risk(np.array([0.5] * 4 + [0.03] * 11)), "ELEVATED")


class TestMetrics(unittest.TestCase):
    def test_hand_computed_confusion(self):
        y = [0, 1, 1, 1, 2, 0]
        p = [[.8, .1, .1], [.2, .7, .1], [.6, .3, .1], [.7, .2, .1], [.1, .1, .8], [.2, .7, .1]]
        m = compute_metrics(y, p, None)                       # argmax -> pred [0,1,0,0,2,1]
        self.assertEqual((m["stress_tp"], m["stress_fn"], m["stress_fp"], m["stress_tn"]), (1, 2, 1, 2))
        self.assertAlmostEqual(m["stress_recall"], 1 / 3); self.assertAlmostEqual(m["stress_precision"], 0.5)
        self.assertEqual(np.array(m["confusion_matrix"]).sum(), 6)
        m2 = compute_metrics(y, p, 0.25)                      # lower threshold finds more stress
        self.assertGreater(m2["stress_recall"], m["stress_recall"])
        self.assertAlmostEqual(fbeta(0.5, 1 / 3, 2.0), 5 * 0.5 / 3 / (4 * 0.5 + 1 / 3))

    def test_all_stress_prediction_is_penalised(self):
        rng = np.random.RandomState(0)
        y = rng.choice(3, 300, p=[.5, .25, .25]); p = rng.dirichlet([1, 1, 1], 300)
        always = compute_metrics(y, p, 0.0)                    # threshold 0 -> everything is stress
        self.assertAlmostEqual(always["stress_recall"], 1.0)
        self.assertLess(selection_score(always, 0.6), always["stress_fbeta"])   # precision floor lowers its score

    def test_threshold_selection_respects_floor(self):
        rng = np.random.RandomState(1)
        y = rng.choice(3, 400, p=[.5, .25, .25]); p = rng.dirichlet([1, 1, 1], 400); p[y == 1, 1] += 0.4; p /= p.sum(1, keepdims=True)
        sw = sweep_thresholds(y, p, np.arange(0.1, 0.91, 0.05), 2.0, 0.5)
        thr, info = select_threshold(sw, 0.5)
        row = sw.iloc[(sw.threshold - thr).abs().argmin()]
        if info["floor_satisfied"]:
            self.assertGreaterEqual(row["precision"], 0.5)


class TestSplitsAndLeakage(unittest.TestCase):
    def setUp(self):
        self.groups = np.repeat([f"S{i}" for i in range(2, 12)], 20)
        self.y = np.tile([0, 1, 2, 0], 50)

    def test_test_subjects_deterministic_and_bounded(self):
        subs = [f"S{i}" for i in range(2, 17)]
        a, b = select_test_subjects(subs, 3, 42), select_test_subjects(subs, 3, 42)
        self.assertEqual(a, b); self.assertEqual(len(a), 3)
        self.assertNotEqual(a, select_test_subjects(subs, 3, 7))
        with self.assertRaises(ValueError):
            select_test_subjects(subs[:4], 3, 1)

    def test_group_folds_never_share_participants(self):
        n = 0
        for tr, te in group_folds(self.y, self.groups, 4, 0):
            self.assertFalse(set(self.groups[tr]) & set(self.groups[te])); n += 1
        self.assertEqual(n, 4)
        seen = np.concatenate([te for _, te in group_folds(self.y, self.groups, 4, 0)])
        self.assertEqual(sorted(seen), list(range(len(self.y))))       # every window tested exactly once

    def test_leakage_detected(self):
        with self.assertRaises(LeakageError):
            assert_no_leakage(self.groups, np.arange(0, 60), np.arange(40, 80))

    def test_loso(self):
        folds = list(leave_one_subject_out(self.groups))
        self.assertEqual(len(folds), 10)
        for tr, te, g in folds:
            self.assertEqual(set(self.groups[te]), {g}); self.assertNotIn(g, set(self.groups[tr]))


class TestTrainerEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = run_training(helpers.feature_table("wrist"), "wrist", helpers.fast_cfg(("logreg", "rf")))

    def test_test_participants_never_in_development(self):
        split = self.out["split"]
        self.assertFalse(set(split["test_subjects"]) & set(split["development_subjects"]))
        self.assertEqual(set(self.out["oof"]["subject"]), set(split["development_subjects"]))
        self.assertEqual(set(self.out["test"]["subject"]), set(split["test_subjects"]))

    def test_oof_covers_each_dev_window_once_per_model(self):
        n_dev = self.out["split"]["n_windows_development"]
        for k in self.out["results"]:
            self.assertEqual(int((self.out["oof"]["model"] == k).sum()), n_dev)

    def test_probabilities_valid(self):
        P = self.out["test"][[f"p_{c.lower()}" for c in config.CLASS_NAMES]].to_numpy()
        self.assertTrue(np.allclose(P.sum(1), 1.0, atol=1e-6)); self.assertTrue(((P >= 0) & (P <= 1)).all())

    def test_selection_uses_dev_only_and_artifacts_complete(self):
        best = self.out["best_model"]
        scores = {k: v["selection_score_dev"] for k, v in self.out["results"].items()}
        self.assertEqual(best, max(scores, key=lambda k: (scores[k], self.out["results"][k]["dev_oof_at_threshold"]["macro_f1"])))
        self.assertIn("permutation", self.out["importance"]); self.assertIn("rf", self.out["importance"])
        self.assertIsNotNone(self.out["loso"])

    def test_missing_class_rejected(self):
        df = helpers.feature_table("wrist")
        with self.assertRaises(ValueError):
            run_training(df[df.label != 2], "wrist", helpers.fast_cfg(("logreg",)))


if __name__ == "__main__":
    unittest.main()
