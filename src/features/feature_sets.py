"""Experiment feature sets built from the existing 41 wrist window features (wrist only).

* ``A0``     existing absolute wrist features (reference)
* ``A0r``    A0 minus participant/device-dependent proxies (ablation control)
* ``A1``     the 25 scale-free features pre-registered in protocol v2 (NOT changed using Stage 1 results)
* ``A_time`` elapsed time of the window only (a CONTROL for session-structure confounds, never a deployable model)

Every feature of every set is a deterministic function of the SAME ROW's existing window features (or, for A_time,
of the window start time). Nothing here reads labels, other rows, other participants or any statistic of the data,
so construction is label-independent and cannot leak across windows or participants. ``eps`` (uS) is a fixed constant
that keeps ratios and logs finite when mean EDA is close to zero.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.definitions import FEATURES, feature_names

EDA_EPS = 0.05          # uS; pre-registered value (protocol v2: eps = 0.05, sensitivity 0.02 / 0.10)
P = "wrist_"

# (name, signal, kind, formula, plain-language description); formulas use the existing feature names without the "wrist_" prefix.
A1_SPEC: list[tuple[str, str, str, str, str]] = [
    ("A1_log_eda_mean", "EDA", "derived", "ln(eda_mean + eps)", "Skin conductance level on a log scale"),
    ("A1_eda_cv", "EDA", "derived", "eda_std / (eda_mean + eps)", "Skin conductance variability relative to its level"),
    ("A1_eda_slope_rel", "EDA", "derived", "eda_slope / (eda_mean + eps)", "Relative trend of skin conductance"),
    ("A1_eda_diff_rel", "EDA", "derived", "eda_diff_mean_abs / (eda_mean + eps)", "Relative rate of change of skin conductance"),
    ("A1_eda_phasic_rel", "EDA", "derived", "eda_phasic_std / (eda_tonic_mean + eps)", "Fast skin conductance responses relative to the slow level"),
    ("A1_eda_range_rel", "EDA", "derived", "eda_range / (eda_mean + eps)", "Skin conductance range relative to its level"),
    ("A1_eda_scr_count", "EDA", "unchanged", "eda_scr_count", "Number of skin conductance responses"),
    ("A1_eda_scr_amp_rel", "EDA", "derived", "eda_scr_amp_mean / (eda_tonic_mean + eps)", "Skin conductance response amplitude relative to the slow level"),
    *[(f"A1_temp_{n}", "TEMP", "unchanged", f"temp_{n}", d) for n, d in (
        ("std", "Variability of skin temperature"), ("range", "Skin temperature range"),
        ("slope", "Trend of skin temperature (C/min)"), ("delta", "Skin temperature change over the window"))],
    *[(f"A1_bvp_{n}", "BVP", "unchanged", f"bvp_{n}", d) for n, d in (
        ("hr_mean", "Mean heart rate from pulse peaks (bpm)"), ("hr_std", "Heart-rate variability within the window (bpm)"),
        ("ibi_mean", "Mean inter-beat interval (s)"), ("sdnn", "Overall heart-rate variability (SDNN, s)"),
        ("rmssd", "Short-term heart-rate variability (RMSSD, s)"), ("pnn50", "Share of successive beat intervals differing by >50 ms"),
        ("n_peaks", "Number of detected pulse peaks"), ("valid_ibi_ratio", "Share of beat intervals that passed quality checks"))],
    *[(f"A1_acc_{n}", "ACC", "unchanged", f"acc_{n}", d) for n, d in (
        ("x_std", "Movement variability, x axis"), ("y_std", "Movement variability, y axis"), ("z_std", "Movement variability, z axis"),
        ("mag_std", "Variability of acceleration magnitude"), ("intensity", "Movement intensity"))]]
A1_NAMES = [s[0] for s in A1_SPEC]

# A0r: participant/device-dependent proxies removed (ACC axis means = orientation; TEMP level; BVP amplitude = perfusion / fit)
A0R_REMOVED = [P + n for n in ("acc_x_mean", "acc_y_mean", "acc_z_mean", "temp_mean", "temp_min", "temp_max", "bvp_std", "bvp_range", "bvp_amp_mean")]
TIME_COL, TIME_NAME = "window_start_s", "elapsed_time_s"
FEATURE_SET_NAMES = ("A0", "A0r", "A1", "A_time")


def arm_feature_names(feature_set: str) -> list[str]:
    """Ordered model-input columns of a feature set (the order is also the redundancy-filter priority order)."""
    if feature_set == "A0":
        return feature_names("wrist")
    if feature_set == "A0r":
        return [n for n in feature_names("wrist") if n not in A0R_REMOVED]
    if feature_set == "A1":
        return list(A1_NAMES)
    if feature_set == "A_time":
        return [TIME_NAME]
    raise ValueError(f"Unknown feature set '{feature_set}'. Choose from {FEATURE_SET_NAMES}.")


def required_input_columns(feature_set: str) -> list[str]:
    if feature_set == "A_time":
        return [TIME_COL]
    return feature_names("wrist")


def build_feature_set(df: pd.DataFrame, feature_set: str, eps: float = EDA_EPS) -> pd.DataFrame:
    """Return a frame (same index and row order as ``df``) holding only the columns of ``feature_set``."""
    missing = [c for c in required_input_columns(feature_set) if c not in df.columns]
    if missing:
        raise ValueError(f"Cannot build feature set {feature_set}: missing input column(s) {missing[:5]}.")
    if feature_set == "A0":
        out = df[arm_feature_names("A0")].copy()
    elif feature_set == "A0r":
        out = df[arm_feature_names("A0r")].copy()
    elif feature_set == "A_time":
        out = pd.DataFrame({TIME_NAME: pd.to_numeric(df[TIME_COL], errors="coerce")}, index=df.index)
    elif feature_set == "A1":
        e = df[P + "eda_mean"].astype(float) + eps
        tonic = df[P + "eda_tonic_mean"].astype(float) + eps
        e_pos, t_pos = e.where(e > 0), tonic.where(tonic > 0)          # non-positive denominators -> NaN, never inf
        derived = {"A1_log_eda_mean": np.log(e_pos), "A1_eda_cv": df[P + "eda_std"] / e_pos, "A1_eda_slope_rel": df[P + "eda_slope"] / e_pos,
                   "A1_eda_diff_rel": df[P + "eda_diff_mean_abs"] / e_pos, "A1_eda_phasic_rel": df[P + "eda_phasic_std"] / t_pos,
                   "A1_eda_range_rel": df[P + "eda_range"] / e_pos, "A1_eda_scr_amp_rel": df[P + "eda_scr_amp_mean"] / t_pos}
        cols = {name: (derived[name] if kind == "derived" else df[P + formula]) for name, _s, kind, formula, _d in A1_SPEC}
        out = pd.DataFrame(cols, index=df.index)
    else:
        raise ValueError(f"Unknown feature set '{feature_set}'.")
    return out.astype(float).replace([np.inf, -np.inf], np.nan)


def arm_definitions(feature_set: str) -> list[dict]:
    """``[{name, signal, description}]`` for the model-input columns (used for explanations in the app)."""
    if feature_set in ("A0", "A0r"):
        keep = set(arm_feature_names(feature_set))
        return [{"name": f.name, "signal": f.signal, "description": f.description} for f in FEATURES["wrist"] if f.name in keep]
    if feature_set == "A1":
        return [{"name": n, "signal": s, "description": d} for n, s, _k, _f, d in A1_SPEC]
    if feature_set == "A_time":
        return [{"name": TIME_NAME, "signal": "time", "description": "Elapsed time of the window in the recording (control only)"}]
    raise ValueError(feature_set)


def describe(name: str) -> str | None:
    for n, _s, _k, _f, d in A1_SPEC:
        if n == name:
            return d
    return None
