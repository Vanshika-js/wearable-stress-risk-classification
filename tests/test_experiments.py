"""Experiment runner: development comparison, decision rule, freeze/final guards, artifact separation (SYNTHETIC data only).
These tests prove code behaviour and protocol safety; they say nothing about performance on real WESAD."""
import hashlib
import json
import pickle
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from tests import helpers
from tests.logging_isolation import isolated_logging, open_file_handlers_under, release_log_files
import config
import train
from src.data.synthetic import make_synthetic_subject
from src.experiments import protocol as P
from src.experiments import runner as R
from src.features import feature_sets as FS
from src.models.artifacts import ArtifactStore
from src.prediction.predictor import StressPredictor

SPLIT = json.loads((config.ROOT / "experiments" / "stage0_split.json").read_text(encoding="utf-8"))
DEV, TEST = SPLIT["development_subjects"], SPLIT["test_subjects"]


def tree_hash(root: Path, skip_top: tuple[str, ...] = ()) -> str:
    h = hashlib.sha256()
    for p in sorted(Path(root).rglob("*")):
        rel = p.relative_to(root)
        if p.is_file() and "__pycache__" not in rel.parts and not (rel.parts and rel.parts[0] in skip_top):
            h.update(str(rel).encode()); h.update(p.read_bytes())
    return h.hexdigest()


def write_wesad(root: Path, subjects, corrupt=()):
    for k, sid in enumerate(subjects):
        f = root / sid / f"{sid}.pkl"; f.parent.mkdir(parents=True, exist_ok=True)
        if sid in corrupt:
            f.write_bytes(b"NOT A PICKLE - a read of this final-test participant would crash"); continue
        rec = make_synthetic_subject(sid, seed=k, include_chest=False)
        col = lambda a: a.reshape(-1, 1) if a.ndim == 1 else a  # noqa: E731
        with open(f, "wb") as fh:
            pickle.dump({"subject": sid, "label": rec.labels, "signal": {"chest": {}, "wrist": {k_: col(v) for k_, v in rec.wrist.items()}}}, fh)


def per_table(f2, recall=0.8):
    subs = [f"S{i}" for i in range(1, len(f2) + 1)]
    return pd.DataFrame({"subject": subs, "stress_f2": f2, "stress_recall": recall if np.ndim(recall) else [recall] * len(f2)})


class TestProtocol(unittest.TestCase):
    def test_recorded_split_is_the_approved_one(self):
        p = P.load_protocol(required=True)
        self.assertEqual(p["seed"], 42); self.assertEqual(p["test_subjects"], ["S9", "S14", "S16"]); self.assertEqual(len(p["development_subjects"]), 12)
        self.assertEqual(p["sha256"], "f3768fa6cee1b275b11f1f3bf42ab942214d72ddfe5028437894a7a7eb556c28")
        self.assertEqual(hashlib.sha256((config.ROOT / "experiments" / "stage0_split.json").read_bytes()).hexdigest(),
                         "1c7c14f93a3784ebdd911a4925edec8c5032878bd7c38a9eabf953307a012469")     # byte-identical to the Stage 0 file

    def test_tampering_is_detected(self):
        with tempfile.TemporaryDirectory() as d:
            for change in ({"seed": 7}, {"test_subjects": ["S8", "S10", "S11"]}, {"sha256": "0" * 64}):
                f = Path(d) / "s.json"; f.write_text(json.dumps({**SPLIT, **change}))
                with self.assertRaises(P.FreezeError):
                    P.load_protocol(f)
            self.assertIsNone(P.load_protocol(Path(d) / "missing.json"))
            with self.assertRaises(P.FreezeError):
                P.load_protocol(Path(d) / "missing.json", required=True)

    def test_freeze_guard(self):
        P.guard_test_access(["S2", "S3"], None, "t")                                             # development participants: fine
        for subs in (["S9"], ["S2", "S14"], ["S16", "S17"]):
            with self.assertRaises(P.FreezeError):
                P.guard_test_access(subs, None, "t")
        with tempfile.TemporaryDirectory() as d:
            fz = Path(d) / "FREEZE.json"
            with self.assertRaises(P.FreezeError):
                P.guard_test_access(["S9"], fz, "t")                                             # missing file
            fz.write_text(json.dumps({"arm": "A1", "model": "logreg", "frozen_at": "x", "dev_results_sha256": "y", "protocol_sha256": "wrong"}))
            with self.assertRaises(P.FreezeError):
                P.guard_test_access(["S9"], fz, "t")                                             # other protocol
            fz.write_text(json.dumps({"arm": "A1", "protocol_sha256": SPLIT["sha256"]}))
            with self.assertRaises(P.FreezeError):
                P.guard_test_access(["S9"], fz, "t")                                             # incomplete
            fz.write_text(json.dumps({"arm": "A1", "model": "logreg", "frozen_at": "x", "dev_results_sha256": "y", "protocol_sha256": SPLIT["sha256"]}))
            P.guard_test_access(["S9", "S14"], fz, "t")                                          # valid freeze: allowed


class TestDecisionRule(unittest.TestCase):
    ref = [0.5] * 12

    def ev(self, gains, cand_recall=0.8, auc_c=0.90, auc_r=0.85, auc_t=0.70, rf=({"median_f2_gain": 0.1}), ref_recall=0.8):
        c = per_table([0.5 + g for g in gains], cand_recall); r = per_table(self.ref, ref_recall)
        return R.evaluate_contrast(c, r, auc_c, auc_r, auc_t, rf)

    def test_all_criteria_pass(self):
        r = self.ev([0.10] * 12)
        self.assertTrue(r["qualifies"]); self.assertAlmostEqual(r["median_f2_gain"], 0.10); self.assertEqual(r["n_not_worse"], 12)

    def test_each_criterion_can_block(self):
        self.assertFalse(self.ev([0.03] * 12)["R1_median_f2_gain>=0.05"])                                  # R1 small gain
        r2 = self.ev([0.2] * 7 + [-0.05] * 5); self.assertTrue(r2["R1_median_f2_gain>=0.05"]); self.assertFalse(r2["R2_>=2/3_participants_not_worse"]); self.assertFalse(r2["qualifies"])
        self.assertTrue(self.ev([0.2] * 8 + [-0.05] * 4)["R2_>=2/3_participants_not_worse"])               # exactly 8 of 12 passes
        r3 = self.ev([0.1] * 12, cand_recall=[0.8] * 11 + [0.5]); self.assertFalse(r3["R3_worst_recall_not_lower_by>0.05"]); self.assertFalse(r3["qualifies"])
        self.assertTrue(self.ev([0.1] * 12, cand_recall=[0.8] * 11 + [0.76])["R3_worst_recall_not_lower_by>0.05"])
        self.assertFalse(self.ev([0.1] * 12, auc_c=0.80)["R4_pooled_auc_not_lower_by>0.02"])
        self.assertTrue(self.ev([0.1] * 12, auc_c=0.84)["R4_pooled_auc_not_lower_by>0.02"])
        self.assertFalse(self.ev([0.1] * 12, auc_c=float("nan"))["R4_pooled_auc_not_lower_by>0.02"])
        r5 = self.ev([0.1] * 12, rf={"median_f2_gain": -0.01}); self.assertFalse(r5["R5_rf_same_direction"]); self.assertFalse(r5["qualifies"])
        r6 = self.ev([0.1] * 12, auc_t=0.95); self.assertFalse(r6["R6_auc_exceeds_time_control_by>=0.05"]); self.assertFalse(r6["qualifies"])

    def test_optional_checks_do_not_block_when_unavailable(self):
        r = self.ev([0.1] * 12, auc_t=None, rf=None)
        self.assertIsNone(r["R5_rf_same_direction"]); self.assertIsNone(r["R6_auc_exceeds_time_control_by>=0.05"]); self.assertTrue(r["qualifies"])

    def test_misaligned_participants_rejected_and_holm(self):
        with self.assertRaises(ValueError):
            R.evaluate_contrast(per_table([0.6] * 12), per_table([0.5] * 11), 0.9, 0.8, None, None)
        h = R.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": float("nan")})
        self.assertAlmostEqual(h["a"], 0.03); self.assertAlmostEqual(h["c"], 0.06); self.assertAlmostEqual(h["b"], 0.06); self.assertTrue(np.isnan(h["d"]))

    def test_per_participant_table_uses_each_folds_own_threshold(self):
        rows = []
        for sid, thr in (("S1", 0.3), ("S2", 0.8)):
            for y, ps in ((1, 0.5), (0, 0.1), (2, 0.05)):
                rows.append({"subject": sid, "y_true": y, "p_baseline": (1 - ps) * 0.6, "p_stress": ps, "p_amusement": (1 - ps) * 0.4, "threshold": thr})
        t = R.per_participant_table(pd.DataFrame(rows), 2.0).set_index("subject")
        self.assertEqual(t.loc["S1", "stress_recall"], 1.0); self.assertEqual(t.loc["S2", "stress_recall"], 0.0)         # 0.5 >= 0.3 but < 0.8


class TestExperimentFlow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(); cls.root = Path(cls.tmp.name) / "proj"; cls.root.mkdir()
        cls.sent = {"models/real/wrist/results.json": "pilot results", "models/real/wrist/metadata.json": "{}", "data/processed/real/features_wrist.csv": "pilot features",
                    "data/processed/real/extraction_report.json": "{}", "logs/train.log": "pilot log"}
        for rel, txt in cls.sent.items():
            f = cls.root / rel; f.parent.mkdir(parents=True, exist_ok=True); f.write_text(txt)
        cls.wes = Path(cls.tmp.name) / "WESAD"
        write_wesad(cls.wes, DEV + TEST, corrupt=set(TEST))                   # final-test files are deliberately unreadable until the freeze
        cls.test_hash = {s: hashlib.sha256((cls.wes / s / f"{s}.pkl").read_bytes()).hexdigest() for s in TEST}
        cls.pilot_before = tree_hash(cls.root, skip_top=("experiments",))
        cls.dir = R.extract_dev(cls.root, "t1", str(cls.wes))
        cls.res = R.compare(cls.root, "t1", fast=True, bootstrap=40)
        cls.per = pd.read_csv(cls.dir / "per_participant_metrics.csv")

    @classmethod
    def tearDownClass(cls):
        release_log_files(cls.tmp.name)                       # Windows cannot delete a folder that still holds an open log file
        cls.tmp.cleanup()

    # ---- development extraction never touches final-test participants
    def test_extraction_opens_only_development_files(self):
        man = json.loads((self.dir / "extraction_manifest.json").read_text())
        self.assertEqual({Path(p).stem for p in man["files_opened"]}, set(DEV)); self.assertEqual(sorted(man["final_test_participants_excluded_not_opened"]), sorted(TEST))
        feats = pd.read_csv(self.dir / "features_dev_wrist.csv")
        self.assertEqual(set(feats.subject), set(DEV))
        for s, h in self.test_hash.items():
            self.assertEqual(hashlib.sha256((self.wes / s / f"{s}.pkl").read_bytes()).hexdigest(), h)

    def test_no_final_test_participant_appears_in_any_output_file(self):
        for f in self.dir.iterdir():
            if f.suffix == ".csv":
                d = pd.read_csv(f)
                if "subject" in d.columns:
                    self.assertFalse(set(d.subject) & set(TEST), f.name)
        txt = (self.dir / "comparison_results.json").read_text() + (self.dir / "comparison_report.md").read_text()
        self.assertEqual(set(self.res["participants"]), set(DEV))
        self.assertFalse(any(f'"{s}"' in txt for s in TEST))

    def test_requests_for_final_test_participants_or_reuse_are_refused(self):
        with self.assertRaises(ValueError):
            R.extract_dev(self.root, "t_bad", str(self.wes), subjects=["S9"])
        with self.assertRaises(FileExistsError):
            R.extract_dev(self.root, "t1", str(self.wes))                                          # non-empty experiment folder: never reused
        with self.assertRaises(FileExistsError):
            R.compare(self.root, "t1", fast=True, bootstrap=10)                                     # outputs exist: never overwritten
        with self.assertRaises(ValueError):
            R.experiment_dir(self.root, "../escape", must_exist=False)

    # ---- identical windows and folds for every arm, participant-independent nested validation
    def test_identical_windows_across_arms_and_models(self):
        keys = None
        for a in R.ARMS:
            for m in R.ARM_MODELS[a]:
                f = pd.read_csv(self.dir / f"loso_predictions_{a}_{m}.csv")
                k = list(zip(f.subject, f.window_start_s, f.y_true))
                keys = keys or k
                self.assertEqual(k, keys, (a, m))
        self.assertEqual(len(keys), self.res["n_windows"])

    def test_nested_loso_participant_separation_and_identical_folds(self):
        self.assertTrue(self.res["fold_fingerprints_identical_across_arms"])
        fa = self.res["fold_assignments"]
        ref = fa["A0|logreg"]
        for key, folds in fa.items():
            self.assertEqual([f["fold_fingerprint"] for f in folds], [f["fold_fingerprint"] for f in ref], key)
            self.assertEqual({f["subject"] for f in folds}, set(DEV))                                  # every development participant held out exactly once
            self.assertEqual(len(folds), 12)
            for f in folds:
                self.assertNotIn(f["subject"], f["train_participants"])                               # held-out participant never in its own training set
                self.assertEqual(set(f["train_participants"]) | {f["subject"]}, set(DEV))
                self.assertFalse(set(f["train_participants"]) & set(TEST))
        # per-fold thresholds/hyper-parameters are selected inside the fold (a different threshold per fold is allowed)
        self.assertTrue(all(0 < f["threshold"] < 1 for f in ref))

    def test_per_participant_reporting_complete(self):
        self.assertEqual(len(self.per), 12 * 7)                                                       # 7 arm/model combinations x 12 participants
        for c in ("stress_precision", "stress_recall", "stress_f1", "stress_f2", "macro_f1", "accuracy", "stress_roc_auc", "threshold", "arm", "model"):
            self.assertIn(c, self.per.columns)
        self.assertEqual(self.res["arm_feature_counts"], {"A0": 41, "A0r": 32, "A1": 25, "A_time": 1})
        self.assertEqual(set(self.per[self.per.arm == "A_time"].model), {"logreg"})
        self.assertEqual({"C1", "C2", "C3"}, set(self.res["contrasts"])); self.assertTrue(self.res["contrasts"]["C1"]["primary"])
        for c in self.res["contrasts"].values():
            self.assertEqual(c["n_participants"], 12); self.assertEqual(len(c["median_f2_gain_ci95"]), 2)
        self.assertIn(self.res["recommended_candidate_for_freeze"], ("A0", "A1"))
        rep = (self.dir / "comparison_report.md").read_text()
        self.assertIn("Per participant: A1 / logreg", rep); self.assertIn("A_time", rep)

    def test_feature_matrices_are_label_independent_on_the_real_feature_table(self):
        df = pd.read_csv(self.dir / "features_dev_wrist.csv"); rng = np.random.RandomState(0)
        sh = df.copy()
        for c in ("label", "label_raw", "purity"):
            sh[c] = rng.permutation(sh[c].to_numpy())
        for arm in R.ARMS:
            pd.testing.assert_frame_equal(FS.build_feature_set(df, arm), FS.build_feature_set(sh, arm))

    def test_pilot_artifacts_untouched_by_extraction_and_comparison(self):
        self.assertEqual(tree_hash(self.root, skip_top=("experiments",)), self.pilot_before)
        for rel, txt in self.sent.items():
            self.assertEqual((self.root / rel).read_text(), txt)

    # ---- freeze and final: single, guarded, last (runs after the read-only tests above)
    def test_zz_freeze_then_final_flow(self):
        # 1. nothing may read final-test files before a freeze (they are unreadable: a read attempt would raise a different error)
        with self.assertRaises(P.FreezeError):
            R.final(self.root, "t1", str(self.wes), fast=True)
        for s, h in self.test_hash.items():
            self.assertEqual(hashlib.sha256((self.wes / s / f"{s}.pkl").read_bytes()).hexdigest(), h)
        iso = Path(self.tmp.name) / "iso"                                                          # keep train.py's side effects out of the project folder
        with mock.patch.object(config, "MODELS_DIR", iso / "models"), mock.patch.object(config, "PROCESSED_DIR", iso / "proc"), \
                mock.patch.object(config, "LOGS_DIR", iso / "logs"), \
                mock.patch.object(train, "load_subject", side_effect=AssertionError("final-test file opened")) as ld, isolated_logging():
            self.assertEqual(train.main(["--data-path", str(self.wes), "--subjects", "S9", "S14"]), 1)       # train.py guard
            ld.assert_not_called()
        self.assertEqual(open_file_handlers_under(self.tmp.name), [])                            # no log file left open inside the temp tree (Windows cleanup)
        # 2. freeze rules
        with self.assertRaises(ValueError):
            R.freeze(self.root, "t1", "A0r")
        fz_path = R.freeze(self.root, "t1", "A1")
        fz = json.loads(fz_path.read_text())
        self.assertEqual((fz["arm"], fz["model"], fz["protocol_sha256"]), ("A1", "logreg", SPLIT["sha256"]))
        self.assertEqual(fz["dev_results_sha256"], hashlib.sha256((self.dir / "comparison_results.json").read_bytes()).hexdigest())
        with self.assertRaises(FileExistsError):
            R.freeze(self.root, "t1", "A1")
        # 3. changes after the freeze are detected before any final-test file is opened
        with mock.patch.object(R, "code_fingerprint", return_value="different"):
            with self.assertRaises(P.FreezeError):
                R.final(self.root, "t1", str(self.wes), fast=True)
        cp = self.root / "experiments" / "t1_tampered"; shutil.copytree(self.dir, cp)
        (cp / "comparison_results.json").write_text((cp / "comparison_results.json").read_text() + " ")
        with self.assertRaises(P.FreezeError):
            R.final(self.root, "t1_tampered", str(self.wes), fast=True)
        for s, h in self.test_hash.items():
            self.assertEqual(hashlib.sha256((self.wes / s / f"{s}.pkl").read_bytes()).hexdigest(), h)         # still never read
        # 4. now provide the real final-test files; the first and only evaluation runs
        write_wesad(self.wes, TEST, corrupt=())
        res = R.final(self.root, "t1", str(self.wes), fast=True)
        self.assertEqual({Path(p).stem for p in res["test_files_opened"]}, set(TEST))
        tag = "A1_final"; adir = self.root / "models" / "real" / f"wrist__{tag}"
        self.assertTrue((adir / "metadata.json").exists()); self.assertEqual(json.loads((adir / "metadata.json").read_text())["split"]["test_subjects"], sorted(TEST, key=lambda s: (len(s), s)))
        self.assertTrue((self.root / "data" / "processed" / "real" / f"features_wrist__{tag}.csv").exists())
        for rel, txt in self.sent.items():                                                         # pilot artifacts byte-identical, new files only
            self.assertEqual((self.root / rel).read_text(), txt)
        self.assertFalse((self.root / "models" / "real" / "wrist" / "model.joblib").exists())
        with self.assertRaises(FileExistsError):
            R.final(self.root, "t1", str(self.wes), fast=True)                                      # single final evaluation
        # 5. the saved final model reproduces its own held-out probabilities and works through the normal predictor
        store = ArtifactStore("real", "wrist", self.root / "models" / "real", tag); pr = StressPredictor(store)
        feats = pd.read_csv(self.root / "data" / "processed" / "real" / f"features_wrist__{tag}.csv")
        tp = store.csv("test_predictions.csv"); key = pr.best_model; tp = tp[tp.model == key].sort_values(["subject", "window_start_s"]).reset_index(drop=True)
        sub = feats.merge(tp[["subject", "window_start_s"]], on=["subject", "window_start_s"]).sort_values(["subject", "window_start_s"]).reset_index(drop=True)
        self.assertEqual(set(sub.subject), set(TEST)); self.assertEqual(pr.feature_set, "A1")
        np.testing.assert_allclose(pr.predict_features(sub)["p_stress"].to_numpy(), tp["p_stress"].to_numpy(), atol=1e-9)


class TestTrainPyGuards(unittest.TestCase):
    def test_feature_set_requires_tag_and_wrist_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            with mock.patch.object(config, "MODELS_DIR", d / "models"), mock.patch.object(config, "PROCESSED_DIR", d / "proc"), mock.patch.object(config, "LOGS_DIR", d / "logs"), isolated_logging():
                (d / "models" / "synthetic" / "wrist").mkdir(parents=True); (d / "models" / "synthetic" / "wrist" / "results.json").write_text("pilot")
                base = ["--synthetic", "--fast", "--n-synthetic", "8", "--n-test-subjects", "2", "--outer-folds", "3", "--inner-folds", "2", "--models", "logreg", "rf"]
                self.assertEqual(train.main(base + ["--sensors", "wrist", "--feature-set", "A1"]), 2)                                   # tag required
                self.assertEqual(train.main(base + ["--feature-set", "A1", "--artifact-tag", "t"]), 2)                                  # chest not supported
                self.assertEqual(train.main(base + ["--sensors", "wrist", "--feature-set", "A1", "--artifact-tag", "t", "--redundancy-threshold", "0.95"]), 0)
                self.assertTrue((d / "models" / "synthetic" / "wrist__t" / "metadata.json").exists())
                self.assertEqual(json.loads((d / "models" / "synthetic" / "wrist__t" / "metadata.json").read_text())["feature_set"], "A1")
                self.assertTrue((d / "proc" / "synthetic" / "features_wrist__t.csv").exists()); self.assertFalse((d / "proc" / "synthetic" / "features_wrist.csv").exists())
                self.assertEqual(train.main(base + ["--sensors", "wrist", "--feature-set", "A1", "--artifact-tag", "t"]), 2)           # same tag again: refused
                self.assertEqual((d / "models" / "synthetic" / "wrist" / "results.json").read_text(), "pilot")                           # base artifacts untouched


if __name__ == "__main__":
    unittest.main()
