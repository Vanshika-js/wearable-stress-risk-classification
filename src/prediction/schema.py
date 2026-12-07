"""Validation of uploaded pre-extracted feature CSV files."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.raw_csv import SchemaError


def feature_csv_help(sensor: str, feature_names: list[str]) -> str:
    return (
        f"CSV with **one row per window** and one numeric column for each of the {len(feature_names)} "
        f"{sensor} features used by the trained model (exact names below). Optional columns: "
        "`window_start_s`, `subject`, `label` (0=Baseline, 1=Stress, 2=Amusement; for comparison only). "
        "Features must come from this project's extractor (60 s windows by default); features from "
        "other tools are not compatible.\n\n`" + "`, `".join(feature_names) + "`"
    )


def validate_feature_frame(df: pd.DataFrame, feature_names: list[str], max_rows: int = 20000) -> pd.DataFrame:
    """Return a frame with the model's feature columns in training order, or raise ``SchemaError``."""
    if df.empty:
        raise SchemaError("The file contains no rows.")
    if len(df) > max_rows:
        raise SchemaError(f"Too many rows ({len(df)}); limit is {max_rows}.")
    missing = [c for c in feature_names if c not in df.columns]
    if missing:
        shown = ", ".join(missing[:8]) + (" ..." if len(missing) > 8 else "")
        raise SchemaError(f"{len(missing)} required feature column(s) missing: {shown}")
    out = df.copy()
    for c in feature_names:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out[feature_names] = out[feature_names].replace([np.inf, -np.inf], np.nan)
    bad = out[feature_names].isna().all(axis=1)
    if bad.all():
        raise SchemaError("Every row has only empty/non-numeric feature values.")
    if bad.any():
        out = out[~bad].reset_index(drop=True)
    return out
