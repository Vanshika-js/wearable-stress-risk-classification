"""End-to-end preprocessing: clean -> filter -> resample -> window -> label -> features.

The same functions are used by ``train.py`` and by the Streamlit app (raw uploads), which is
what guarantees that training-time and prediction-time features are identical.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

import config
from config import PreprocessConfig
from src.features.diagnostics import ExtractionDiagnostics
from src.features.extractor import extract_window_features, feature_names
from src.preprocessing import filters as F
from src.preprocessing.windowing import slice_window, window_label, window_starts
from src.utils.logging_utils import get_logger

log = get_logger(__name__)


@dataclass
class ProcessedSignals:
    sensor: str
    raw: dict[str, np.ndarray]          # cleaned (interpolated) signals at original rate
    processed: dict[str, np.ndarray]    # filtered / resampled signals at processed rate
    raw_fs: dict[str, float]
    fs: dict[str, float]                # processed rates
    valid: dict[str, np.ndarray]        # bool masks at the original rate
    stats: dict[str, Any] = field(default_factory=dict)
    filter_notes: dict[str, str] = field(default_factory=dict)


# Minimum length (s) of a contiguous valid segment that is filtered; shorter islands between long gaps are
# treated as invalid because a band-pass/low-pass filter has no trustworthy response on them.
MIN_SEGMENT_S = {"BVP": 5.0, "ECG": 5.0, "EMG": 5.0, "EDA": 10.0, "TEMP": 10.0, "RESP": 20.0, "ACC": 1.0}


def _channel_filter(name: str, fs_out: float):
    """Return ``(callable applied to one valid segment at fs_out, description)``."""
    if name == "BVP":
        return (lambda x: F.bandpass(x, fs_out, 0.5, 8.0, order=3)), "Butterworth band-pass 0.5-8 Hz (zero-phase)"
    if name == "ECG":
        return (lambda x: F.bandpass(x, fs_out, 0.5, 40.0, order=3)), "Butterworth band-pass 0.5-40 Hz (zero-phase)"
    if name == "EMG":
        return (lambda x: F.highpass(x, fs_out, 20.0, order=4)), "Butterworth high-pass 20 Hz (zero-phase)"
    if name == "RESP":
        return (lambda x: F.bandpass(x, fs_out, 0.1, 0.5, order=2)), "Band-pass 0.1-0.5 Hz"
    if name == "EDA":
        return (lambda x: F.lowpass(x, fs_out, 1.0, order=2)), "Low-pass 1 Hz"
    if name == "TEMP":
        return (lambda x: F.lowpass(x, fs_out, 0.5, order=2)), "Low-pass 0.5 Hz"
    if name == "ACC":
        return None, "No filtering (raw axes)"
    raise ValueError(f"No processing defined for signal '{name}'.")


def preprocess_signals(signals: dict[str, np.ndarray], sensor: str, cfg: PreprocessConfig | None = None) -> ProcessedSignals:
    """Clean, filter and (where justified) resample all channels of one sensor.

    Each contiguous valid segment is processed independently (see ``filters.process_valid_segments``);
    ``valid`` masks (at the original rate) mark samples that were genuinely filtered. Remaining NaN in
    the processed signal are interpolated only so that window feature code can run; such windows are
    admitted only if their invalid share is <= ``cfg.max_nan_fraction``.
    """
    cfg = cfg or PreprocessConfig()
    ps = ProcessedSignals(sensor, {}, {}, dict(config.RAW_FS[sensor]), dict(config.PROCESSED_FS[sensor]), {})
    for name, fs_raw in config.RAW_FS[sensor].items():
        arr = np.asarray(signals[name])

# WESAD temperature validity: remove physically implausible samples
# before cleaning, filtering, resampling, and feature extraction.
        if name == "TEMP":
            arr = arr.astype(np.float64, copy=True)
            invalid_temp = (arr < 20.0) | (arr > 45.0)
            n_invalid_temp = int(np.count_nonzero(invalid_temp))
            arr[invalid_temp] = np.nan
        else:
            n_invalid_temp = 0
        fs_out = config.PROCESSED_FS[sensor][name]
        filt, note = _channel_filter(name, fs_out)
        if fs_raw != fs_out:
            note += f"; resampled {fs_raw:g}->{fs_out:g} Hz (anti-aliased) per valid segment"
        if name == "ACC":
            axes, masks, st = [], [], []
            for a in range(3):
                c, m, s_ = F.clean_signal(arr[:, a], fs_raw, cfg.max_gap_s)
                axes.append(c); masks.append(m); st.append(s_)
            clean, valid = np.column_stack(axes), np.all(masks, axis=0)
            stats = {"nan_fraction_before": float(np.mean([s_["nan_fraction_before"] for s_ in st])),
                     "n_interpolated": int(sum(s_["n_interpolated"] for s_ in st))}
        else:
            clean, valid, stats = F.clean_signal(arr, fs_raw, cfg.max_gap_s)
        out, seg_mask, info = F.process_valid_segments(clean, valid, fs_raw, fs_out, filt, MIN_SEGMENT_S[name])
        stats = {
            **stats,
            **info,
            "n_out_of_range_temperature_samples": n_invalid_temp,
            "nan_fraction_after": float(1 - seg_mask.mean()) if seg_mask.size else 1.0,
        }
        proc = np.column_stack([F.fill_all(out[:, a]) for a in range(3)]) if out.ndim == 2 else F.fill_all(out)
        ps.stats[name], ps.filter_notes[name] = stats, note
        ps.raw[name], ps.valid[name], ps.processed[name] = clean, seg_mask, proc
    return ps


def segment_and_extract(
    ps: ProcessedSignals,
    labels: np.ndarray | None,
    cfg: PreprocessConfig | None = None,
    subject_id: str = "sample",
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Window the processed signals, align labels and extract features.

    Returns ``(features, window_table, report)``. ``window_table`` lists *every* candidate
    window with its status (``kept`` / ``low_purity`` / ``non_primary_label`` / ``signal_invalid``),
    ``features`` only contains the retained ones.
    """
    cfg = cfg or PreprocessConfig()
    durations = [len(ps.processed[n]) / ps.fs[n] for n in ps.processed]
    if labels is not None:
        durations.append(len(labels) / config.LABEL_FS)
    duration = min(durations)
    starts = window_starts(duration, cfg.window_s, cfg.step_s)
    names = feature_names(ps.sensor)
    rows: list[dict[str, Any]] = []
    table: list[dict[str, Any]] = []
    diag = ExtractionDiagnostics()
    for t0 in starts:
        t1 = t0 + cfg.window_s
        rec: dict[str, Any] = {"window_start_s": float(t0), "window_end_s": float(t1)}
        status = "kept"
        raw_label, purity = (np.nan, np.nan)
        if labels is not None:
            raw_label, purity = window_label(labels, t0, t1)
            if raw_label not in config.LABEL_MAP:
                status = "non_primary_label"
            elif purity < cfg.min_label_purity:
                status = "low_purity"
        if status == "kept":
            for n, mask in ps.valid.items():
                seg = slice_window(mask, ps.raw_fs[n], t0, t1)
                if seg.size == 0 or (1 - seg.mean()) > cfg.max_nan_fraction:
                    status = "signal_invalid"
                    break
        table.append({**rec, "label_raw": raw_label, "purity": purity, "status": status})
        if status != "kept":
            continue
        win = {n: slice_window(ps.processed[n], ps.fs[n], t0, t1) for n in ps.processed}
        feats = extract_window_features(ps.sensor, win, ps.fs, diag)
        row = {"subject": subject_id, **rec, **feats}
        if labels is not None:
            row["label_raw"] = int(raw_label)
            row["label"] = config.LABEL_MAP[int(raw_label)]
            row["purity"] = purity
        rows.append(row)
    wt = pd.DataFrame(table)
    meta_cols = ["subject", "window_start_s", "window_end_s"] + (["label_raw", "label", "purity"] if labels is not None else [])
    feats_df = pd.DataFrame(rows, columns=meta_cols + names) if rows else pd.DataFrame(columns=meta_cols + names)
    counts = wt["status"].value_counts().to_dict() if len(wt) else {}
    report = {
        "subject": subject_id, "sensor": ps.sensor, "duration_s": float(duration),
        "n_windows_total": int(len(wt)), "n_windows_kept": int(counts.get("kept", 0)),
        "discarded": {k: int(v) for k, v in counts.items() if k != "kept"},
        "class_counts": ({config.CLASS_NAMES[int(k)]: int(v) for k, v in feats_df["label"].value_counts().items()}
                         if labels is not None and len(feats_df) else {}),
        "preprocess": cfg.to_dict(), "extraction_diagnostics": diag.to_dict(),
    }
    return feats_df, wt, report


def process_subject(signals: dict[str, np.ndarray], labels: np.ndarray | None, sensor: str,
                    cfg: PreprocessConfig | None = None, subject_id: str = "sample"):
    """Convenience wrapper: preprocess + segment + extract."""
    ps = preprocess_signals(signals, sensor, cfg)
    feats, table, report = segment_and_extract(ps, labels, cfg, subject_id)
    report["signal_stats"] = ps.stats
    return feats, table, report, ps
