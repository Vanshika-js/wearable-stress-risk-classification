import unittest

import numpy as np

from tests import helpers
from src.features.definitions import feature_names
from src.features.extractor import validate_features
from src.features.signal_features import ibi_features
from src.preprocessing.pipeline import process_subject


class TestFeatures(unittest.TestCase):
    def test_columns_match_registry_and_are_prefixed(self):
        for sensor in ("wrist", "chest"):
            feats = helpers.feature_table(sensor, 2)
            names = feature_names(sensor)
            self.assertTrue(all(n in feats.columns for n in names))
            self.assertTrue(all(n.startswith(sensor + "_") for n in names))
            self.assertEqual(len(names), len(set(names)))
        self.assertFalse(set(feature_names("wrist")) & set(feature_names("chest")))

    def test_values_finite_or_nan_and_physiologically_sane(self):
        f = helpers.feature_table("wrist", 2)
        self.assertFalse(np.isinf(f[feature_names("wrist")].to_numpy()).any())
        hr = f["wrist_bvp_hr_mean"].dropna()
        self.assertTrue(((hr > 40) & (hr < 140)).all())
        stress, base = f[f.label == 1], f[f.label == 0]
        self.assertGreater(stress["wrist_bvp_hr_mean"].mean(), base["wrist_bvp_hr_mean"].mean())  # by construction of the synthetic data
        self.assertGreater(stress["wrist_eda_mean"].mean(), base["wrist_eda_mean"].mean())

    def test_chest_ecg_and_resp(self):
        f = helpers.feature_table("chest", 2)
        self.assertTrue(((f["chest_ecg_hr_mean"].dropna() > 40) & (f["chest_ecg_hr_mean"].dropna() < 140)).all())
        self.assertTrue(((f["chest_resp_rate_bpm"].dropna() > 6) & (f["chest_resp_rate_bpm"].dropna() < 30)).all())

    def test_ibi_features_need_enough_clean_beats(self):
        few = ibi_features(np.arange(0, 5, 0.8))
        self.assertTrue(np.isnan(few["hr_mean"]))
        beats = np.cumsum(np.full(60, 0.8))
        ok = ibi_features(beats)
        self.assertAlmostEqual(ok["hr_mean"], 75.0, places=1)
        self.assertAlmostEqual(ok["rmssd"], 0.0, places=6)

    def test_ibi_artifact_rejection(self):
        beats = np.cumsum(np.full(60, 0.8)); beats[30:] += 0.5   # one long interval (missed beat)
        r = ibi_features(beats)
        self.assertLess(r["valid_ibi_ratio"], 1.0)
        self.assertAlmostEqual(r["hr_mean"], 75.0, places=1)

    def test_validate_features_reports_and_drops(self):
        f = helpers.feature_table("wrist", 2).copy()
        names = feature_names("wrist")
        f.loc[0, names] = np.nan
        f.loc[1, names[0]] = np.inf
        clean, rep = validate_features(f, "wrist")
        self.assertEqual(rep["n_rows_dropped_mostly_nan"], 1)
        self.assertFalse(np.isinf(clean[names].to_numpy()).any())


if __name__ == "__main__":
    unittest.main()
