"""Raw sensor CSV upload schema and parser.

Long format, one row per sample::

    signal,time_s,value
    BVP,0.000,-12.3
    BVP,0.0156,-10.9
    ACC_X,0.000,-3
    ...

``time_s`` is seconds from the start of the recording. Sampling must be uniform and match the
WESAD rate of that signal within 5 %; anything else is rejected with an explicit message (we do
not silently resample user data).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config


class SchemaError(ValueError):
    """The uploaded file does not follow the documented schema."""


def expected_signal_names(sensor: str) -> list[str]:
    names: list[str] = []
    for n in config.RAW_FS[sensor]:
        names.extend([f"ACC_{a}" for a in "XYZ"] if n == "ACC" else [n])
    return names


def schema_help(sensor: str) -> str:
    rows = []
    for n, fs in config.RAW_FS[sensor].items():
        rows.append(f"- `ACC_X`, `ACC_Y`, `ACC_Z` at {fs:g} Hz" if n == "ACC" else f"- `{n}` at {fs:g} Hz")
    return (
        "Long-format CSV with columns `signal`, `time_s`, `value`. Required signals for the "
        f"**{sensor}** pipeline:\n" + "\n".join(rows) +
        "\n\nSampling must be uniform and match these rates (within 5 %). Minimum length: one analysis window."
    )


def parse_raw_csv(df: pd.DataFrame, sensor: str, min_duration_s: float = 60.0) -> dict[str, np.ndarray]:
    """Convert an uploaded long-format frame into the ``SubjectRecord.signals`` layout."""
    if sensor not in config.SENSORS:
        raise SchemaError(f"Unknown sensor '{sensor}'.")
    missing_cols = {"signal", "time_s", "value"} - set(df.columns)
    if missing_cols:
        raise SchemaError(f"Missing columns: {sorted(missing_cols)}. Expected: signal, time_s, value.")
    df = df.copy()
    df["signal"] = df["signal"].astype(str).str.strip().str.upper()
    for c in ("time_s", "value"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if df["time_s"].isna().any():
        raise SchemaError("Column 'time_s' contains non-numeric or empty values.")

    channels: dict[str, np.ndarray] = {}
    starts: dict[str, float] = {}
    durations: dict[str, float] = {}
    for name in expected_signal_names(sensor):
        sub = df[df["signal"] == name].sort_values("time_s")
        if sub.empty:
            raise SchemaError(f"Signal '{name}' is missing for the {sensor} pipeline.")
        base = name.split("_")[0]
        fs_expected = config.RAW_FS[sensor][base]
        t = sub["time_s"].to_numpy(dtype=float)
        if len(t) < 3:
            raise SchemaError(f"Signal '{name}' has too few samples.")
        dt = np.diff(t)
        if np.any(dt <= 0):
            raise SchemaError(f"Signal '{name}' has duplicate or non-increasing timestamps.")
        fs_est = 1.0 / float(np.median(dt))
        if abs(fs_est - fs_expected) / fs_expected > 0.05:
            raise SchemaError(f"Signal '{name}': estimated rate {fs_est:.2f} Hz differs from the required {fs_expected:g} Hz.")
        if float(np.std(dt) / np.median(dt)) > 0.2:
            raise SchemaError(f"Signal '{name}' is not uniformly sampled (gaps or jitter). Please resample before upload.")
        if t[-1] - t[0] < min_duration_s:
            raise SchemaError(f"Signal '{name}' is shorter than {min_duration_s:g} s.")
        channels[name] = sub["value"].to_numpy(dtype=np.float64)
        starts[name], durations[name] = float(t[0]), float(t[-1] - t[0])

    # synchronisation: all signals must start together and cover the same duration (no timestamp invention)
    if max(starts.values()) - min(starts.values()) > 0.5:
        raise SchemaError(f"Signals do not start at the same time (start times: { {k: round(v, 2) for k, v in starts.items()} }). "
                          "Align them before upload; this app does not guess offsets.")
    med = float(np.median(list(durations.values())))
    off = {k: round(v, 1) for k, v in durations.items() if abs(v - med) > 0.05 * med}
    if off:
        raise SchemaError(f"Signal durations disagree by more than 5 %: {off} (median {med:.1f} s). All signals must cover the same recording.")
    out: dict[str, np.ndarray] = {}
    for n in config.RAW_FS[sensor]:
        if n == "ACC":
            lens = {len(channels[f"ACC_{a}"]) for a in "XYZ"}
            if len(lens) != 1:
                raise SchemaError("ACC_X, ACC_Y and ACC_Z must have the same number of samples.")
            out["ACC"] = np.column_stack([channels[f"ACC_{a}"] for a in "XYZ"])
        else:
            out[n] = channels[n]
    return out
