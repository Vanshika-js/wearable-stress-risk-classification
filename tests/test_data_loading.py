import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from tests import helpers  # noqa: F401  (sets sys.path)
from src.data.raw_csv import SchemaError, parse_raw_csv
from src.data.wesad_loader import WesadDataError, discover_subjects, load_subject, validate_subject


def _write_wesad_pickle(rec, path: Path) -> None:
    """Write a synthetic subject using the real WESAD pickle structure (columns as (N,1), 'Temp'/'Resp' names)."""
    col = lambda a: a.reshape(-1, 1) if a.ndim == 1 else a  # noqa: E731
    chest = {("Temp" if k == "TEMP" else "Resp" if k == "RESP" else k): col(v) for k, v in rec.chest.items()}
    raw = {"subject": rec.subject_id, "label": rec.labels, "signal": {"chest": chest, "wrist": {k: col(v) for k, v in rec.wrist.items()}}}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(raw, fh)


class TestLoading(unittest.TestCase):
    def test_discover_load_validate_roundtrip(self):
        rec = helpers.subject(0)
        with tempfile.TemporaryDirectory() as d:
            _write_wesad_pickle(rec, Path(d) / "WESAD" / "S2" / "S2.pkl")
            found = discover_subjects(d)
            self.assertEqual(list(found), ["S2"])
            loaded = load_subject(found["S2"])
            self.assertEqual(loaded.chest["TEMP"].ndim, 1)
            self.assertEqual(loaded.wrist["ACC"].shape[1], 3)
            self.assertTrue(validate_subject(loaded)["ok"])

    def test_missing_folder_and_empty_folder(self):
        with self.assertRaises(WesadDataError):
            discover_subjects("/path/that/does/not/exist")
        with tempfile.TemporaryDirectory() as d, self.assertRaises(WesadDataError):
            discover_subjects(d)

    def test_malformed_pickle_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "S2.pkl"
            with open(p, "wb") as fh:
                pickle.dump({"nope": 1}, fh)
            with self.assertRaises(WesadDataError):
                load_subject(p)

    def test_validation_flags_problems(self):
        rec = helpers.make_synthetic_subject("S9", 3)
        rec.wrist["EDA"] = rec.wrist["EDA"][:100]  # truncated -> duration mismatch
        rep = validate_subject(rec)
        self.assertFalse(rep["ok"])
        rec2 = helpers.make_synthetic_subject("S9", 3)
        rec2.labels = rec2.labels.copy(); rec2.labels[0] = 42
        self.assertFalse(validate_subject(rec2)["ok"])


class TestRawCsv(unittest.TestCase):
    @staticmethod
    def _frame(rec, seconds=70):
        rows = []
        for name, fs in (("BVP", 64), ("EDA", 4), ("TEMP", 4)):
            n = seconds * fs
            rows.append(pd.DataFrame({"signal": name, "time_s": np.arange(n) / fs, "value": rec.wrist[name][:n]}))
        n = seconds * 32
        for i, a in enumerate("XYZ"):
            rows.append(pd.DataFrame({"signal": f"ACC_{a}", "time_s": np.arange(n) / 32, "value": rec.wrist["ACC"][:n, i]}))
        return pd.concat(rows, ignore_index=True)

    def test_valid_upload_parsed(self):
        sig = parse_raw_csv(self._frame(helpers.subject(0)), "wrist")
        self.assertEqual(sig["ACC"].shape, (70 * 32, 3))

    def test_wrong_rate_missing_signal_and_columns_rejected(self):
        df = self._frame(helpers.subject(0))
        bad = df.copy(); bad.loc[bad.signal == "EDA", "time_s"] *= 2
        with self.assertRaises(SchemaError):
            parse_raw_csv(bad, "wrist")
        with self.assertRaises(SchemaError):
            parse_raw_csv(df[df.signal != "TEMP"], "wrist")
        with self.assertRaises(SchemaError):
            parse_raw_csv(df.rename(columns={"value": "v"}), "wrist")


if __name__ == "__main__":
    unittest.main()
