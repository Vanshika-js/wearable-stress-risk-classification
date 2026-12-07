"""Opt-in local storage for compact personal check-in summaries."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import csv

import config

FIELDS = ["timestamp", "strain_percent", "today_stress", "sleep_hours", "sleep_quality",
          "energy", "workload", "caffeine_drinks", "main_pressure"]


def history_path() -> Path:
    return config.DATA_DIR / "personal_checkins.csv"


def save_checkin(summary: dict) -> Path:
    path = history_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or path.stat().st_size == 0
    row = {
        "timestamp": summary.get("timestamp") or datetime.now().astimezone().isoformat(timespec="minutes"),
        "strain_percent": summary["score"], "today_stress": summary["today"],
        "sleep_hours": summary["sleep"], "sleep_quality": summary["quality"],
        "energy": summary["energy"], "workload": summary["workload"],
        "caffeine_drinks": summary["caffeine"], "main_pressure": summary["pressure"],
    }
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)
    return path


def read_checkins():
    import pandas as pd
    path = history_path()
    if not path.exists():
        return pd.DataFrame(columns=FIELDS)
    try:
        df = pd.read_csv(path)
        return df.reindex(columns=FIELDS)
    except (OSError, ValueError, pd.errors.ParserError):
        return pd.DataFrame(columns=FIELDS)


def clear_checkins() -> None:
    path = history_path()
    if path.exists():
        path.unlink()
