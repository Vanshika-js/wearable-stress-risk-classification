import unittest

import numpy as np

from tests import helpers
import config
from config import PreprocessConfig
from src.preprocessing import filters as F
from src.preprocessing.pipeline import preprocess_signals, process_subject
from src.preprocessing.windowing import window_label, window_starts


class TestFilters(unittest.TestCase):
    def test_gap_interpolation_and_long_gap_kept(self):
        x = np.arange(100, dtype=float); x[10:12] = np.nan; x[50:80] = np.nan
        out, mask, st = F.clean_signal(x, fs=4.0, max_gap_s=2.0)
        self.assertFalse(np.isnan(out[10:12]).any())      # 2 samples = 0.5 s, filled
        self.assertTrue(np.isnan(out[50:80]).all())       # 30 samples = 7.5 s, kept NaN
        self.assertEqual(int((~mask).sum()), 30)
        self.assertEqual(st["n_interpolated"], 2)

    def test_inf_treated_as_missing(self):
        out, mask, _ = F.clean_signal(np.array([1.0, np.inf, 3.0, 4.0]), 4.0)
        self.assertTrue(np.isfinite(out).all())

    def test_bandpass_removes_dc_and_keeps_band(self):
        fs = 64.0; t = np.arange(0, 60, 1 / fs)
        x = 100 + np.sin(2 * np.pi * 1.2 * t) + 0.5 * np.sin(2 * np.pi * 20 * t)
        y = F.bandpass(x, fs, 0.5, 8.0)
        self.assertLess(abs(y.mean()), 0.05)
        self.assertGreater(y.std(), 0.6)
        self.assertLess(np.abs(np.fft.rfft(y)[int(20 * 60)]) , np.abs(np.fft.rfft(y)[int(1.2 * 60)]) * 0.2)

    def test_resample_length(self):
        self.assertEqual(len(F.resample_to(np.random.randn(7000), 700, 4)), 40)


class TestWindowing(unittest.TestCase):
    def test_window_starts_overlap(self):
        self.assertEqual(window_starts(150, 60, 30).tolist(), [0, 30, 60, 90])   # last window ends exactly at 150 s
        self.assertEqual(window_starts(149, 60, 30).tolist(), [0, 30, 60])      # incomplete window is never produced
        self.assertEqual(len(window_starts(30, 60, 30)), 0)
        with self.assertRaises(ValueError):
            window_starts(100, 0, 10)

    def test_label_purity(self):
        lab = np.concatenate([np.full(700 * 48, 1), np.full(700 * 12, 2)]).astype(np.int16)
        raw, pur = window_label(lab, 0, 60)
        self.assertEqual(raw, 1); self.assertAlmostEqual(pur, 0.8, places=3)


class TestPipeline(unittest.TestCase):
    def test_label_mapping_and_exclusions(self):
        rec = helpers.subject(0)
        feats, table, rep, _ = process_subject(rec.signals("wrist"), rec.labels, "wrist", PreprocessConfig(), "S2")
        self.assertEqual(set(feats["label"]), {0, 1, 2})
        self.assertTrue(set(feats["label_raw"]) <= set(config.LABEL_MAP))      # meditation (4) / transient (0) never kept
        self.assertGreaterEqual(feats["purity"].min(), 0.8)
        self.assertIn("non_primary_label", rep["discarded"])
        self.assertEqual(rep["n_windows_total"], len(table))
        self.assertEqual(rep["n_windows_kept"], len(feats))

    def test_stricter_purity_keeps_fewer_windows(self):
        rec = helpers.subject(0)
        loose = process_subject(rec.signals("wrist"), rec.labels, "wrist", PreprocessConfig(min_label_purity=0.5), "S2")[0]
        strict = process_subject(rec.signals("wrist"), rec.labels, "wrist", PreprocessConfig(min_label_purity=1.0), "S2")[0]
        self.assertLessEqual(len(strict), len(loose))

    def test_long_gap_discards_window(self):
        rec = helpers.make_synthetic_subject("S2", 0, include_chest=False)
        sig = {k: v.copy() for k, v in rec.wrist.items()}
        sig["EDA"][int(60 * 4):int(100 * 4)] = np.nan  # 40 s gap inside baseline
        feats, table, rep, _ = process_subject(sig, rec.labels, "wrist", PreprocessConfig(), "S2")
        self.assertGreater(rep["discarded"].get("signal_invalid", 0), 0)

    def test_chest_slow_signals_resampled(self):
        rec = helpers.subject(0)
        ps = preprocess_signals(rec.signals("chest"), "chest")
        self.assertEqual(ps.fs["EDA"], 4.0)
        self.assertAlmostEqual(len(ps.processed["EDA"]) / 4.0, len(rec.chest["EDA"]) / 700.0, delta=1.0)
        self.assertEqual(ps.fs["ECG"], 700.0)

    def test_no_labels_mode_keeps_all_windows(self):
        rec = helpers.subject(0)
        feats, table, rep, _ = process_subject(rec.signals("wrist"), None, "wrist", PreprocessConfig(), "x")
        self.assertEqual(len(feats), rep["n_windows_total"])
        self.assertNotIn("label", feats.columns)


if __name__ == "__main__":
    unittest.main()
