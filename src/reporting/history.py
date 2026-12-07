"""Local SQLite persistence for prediction and report history.

Only aggregate information is stored: a user-entered sample label (sanitised, but NOT anonymised: do not enter
names or ID numbers), summary statistics and the model name. No raw signals are kept.
"""
from __future__ import annotations

import math
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import config
from src.reporting.identifiers import sanitize_identifier

_SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, sample_id TEXT, source TEXT, data_source TEXT,
    sensor TEXT, model TEXT, threshold REAL, n_windows INTEGER, mean_stress_prob REAL, max_stress_prob REAL,
    overall_risk TEXT, n_stress_windows INTEGER, report_id TEXT);
CREATE TABLE IF NOT EXISTS reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT, report_id TEXT UNIQUE NOT NULL, created_at TEXT NOT NULL,
    sample_id TEXT, sensor TEXT, model TEXT, data_source TEXT, overall_risk TEXT, path TEXT NOT NULL);
"""


_REPORT_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
MAX_LIMIT = 1000


def _check_limit(limit) -> int:
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_LIMIT:
        raise ValueError(f"limit must be an integer between 1 and {MAX_LIMIT}.")
    return limit


def _check_prob(name: str, v) -> float | None:
    if v is None:
        return None
    f = float(v)
    if not math.isfinite(f) or not 0.0 <= f <= 1.0:
        raise ValueError(f"{name} must be a finite number in [0, 1], got {v!r}.")
    return f


def _check_common(f: dict) -> None:
    if f.get("overall_risk") is not None and f["overall_risk"] not in config.RISK_LABELS:
        raise ValueError(f"overall_risk must be one of {config.RISK_LABELS}, got {f['overall_risk']!r}.")
    if f.get("sensor") is not None and f["sensor"] not in config.SENSORS:
        raise ValueError(f"sensor must be one of {config.SENSORS}, got {f['sensor']!r}.")
    if f.get("data_source") is not None and f["data_source"] not in ("wesad", "synthetic"):
        raise ValueError(f"data_source must be 'wesad' or 'synthetic', got {f['data_source']!r}.")


class HistoryDB:
    def __init__(self, path: str | Path = config.DB_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._conn()) as c:
            c.executescript(_SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    def add_prediction(self, **f) -> int:
        cols = ("sample_id", "source", "data_source", "sensor", "model", "threshold", "n_windows",
                "mean_stress_prob", "max_stress_prob", "overall_risk", "n_stress_windows", "report_id")
        _check_common(f)
        f = dict(f, sample_id=sanitize_identifier(f.get("sample_id")))
        for k in ("threshold", "mean_stress_prob", "max_stress_prob"):
            f[k] = _check_prob(k, f.get(k))
        for k in ("n_windows", "n_stress_windows"):
            if f.get(k) is not None and (int(f[k]) != f[k] or f[k] < 0):
                raise ValueError(f"{k} must be a non-negative integer.")
        if f.get("n_windows") is not None and f.get("n_stress_windows") is not None and f["n_stress_windows"] > f["n_windows"]:
            raise ValueError("n_stress_windows cannot exceed n_windows.")
        with closing(self._conn()) as c:
            cur = c.execute(f"INSERT INTO predictions (created_at,{','.join(cols)}) VALUES (?,{','.join('?' * len(cols))})",
                            (self._now(), *[f.get(k) for k in cols]))
            c.commit()
            return int(cur.lastrowid)

    def add_report(self, **f) -> None:
        cols = ("report_id", "sample_id", "sensor", "model", "data_source", "overall_risk", "path")
        _check_common(f)
        if not _REPORT_ID.match(str(f.get("report_id", ""))):
            raise ValueError("report_id must be 1-64 characters of letters, digits, '-' or '_'.")
        if not f.get("path"):
            raise ValueError("path is required.")
        f = dict(f, sample_id=sanitize_identifier(f.get("sample_id")), path=str(f["path"]))
        with closing(self._conn()) as c:
            c.execute(f"INSERT OR REPLACE INTO reports (created_at,{','.join(cols)}) VALUES (?,{','.join('?' * len(cols))})",
                      (self._now(), *[f.get(k) for k in cols]))
            c.commit()

    def predictions(self, limit: int = 200) -> pd.DataFrame:
        limit = _check_limit(limit)
        with closing(self._conn()) as c:
            return pd.read_sql_query("SELECT * FROM predictions ORDER BY id DESC LIMIT ?", c, params=(limit,))

    def reports(self, limit: int = 200) -> pd.DataFrame:
        limit = _check_limit(limit)
        with closing(self._conn()) as c:
            return pd.read_sql_query("SELECT * FROM reports ORDER BY id DESC LIMIT ?", c, params=(limit,))

    def clear(self) -> None:
        with closing(self._conn()) as c:
            c.executescript("DELETE FROM predictions; DELETE FROM reports;")
            c.commit()
