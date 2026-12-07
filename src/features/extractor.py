"""Assemble per-window feature dictionaries for a sensor pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from src.features.definitions import FEATURES, feature_names  # re-exported  # noqa: F401
from src.features.signal_features import safe_extract


def extract_window_features(sensor: str, window: dict[str, np.ndarray], fs: dict[str, float], diag=None) -> dict[str, float]:
    """Features for one window. Output keys are exactly ``feature_names(sensor)``."""
    out = {n: float("nan") for n in feature_names(sensor)}
    for sig in config.RAW_FS[sensor]:
        feats = safe_extract(sig, window[sig], fs[sig], diag)
        for suffix, value in feats.items():
            key = f"{sensor}_{sig.lower()}_{suffix}"
            if key in out:
                v = float(value)
                out[key] = v if np.isfinite(v) else float("nan")
    return out


def validate_features(df: pd.DataFrame, sensor: str, max_nan_fraction_row: float = 0.5) -> tuple[pd.DataFrame, dict]:
    """Feature validation: replace inf, drop mostly-empty rows, report constant/empty columns."""
    names = feature_names(sensor)
    df = df.copy()
    df[names] = df[names].replace([np.inf, -np.inf], np.nan)
    row_nan = df[names].isna().mean(axis=1)
    keep = row_nan <= max_nan_fraction_row
    report = {
        "n_rows_in": int(len(df)), "n_rows_dropped_mostly_nan": int((~keep).sum()),
        "all_nan_features": [n for n in names if df[n].isna().all()],
        "constant_features": [n for n in names if df[n].nunique(dropna=True) <= 1],
        "nan_fraction_per_feature": {n: float(df[n].isna().mean()) for n in names},
    }
    return df[keep].reset_index(drop=True), report
