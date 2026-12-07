"""Signal cleaning, filtering and resampling primitives."""
from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy import signal as sps


def clean_signal(x: np.ndarray, fs: float, max_gap_s: float = 2.0) -> tuple[np.ndarray, np.ndarray, dict]:
    """Replace non-finite values by NaN, linearly interpolate short gaps.

    Returns ``(cleaned, valid_mask, stats)``. Gaps longer than ``max_gap_s`` stay NaN and are
    reported through ``valid_mask`` so that affected windows can be discarded.
    """
    x = np.asarray(x, dtype=np.float64).copy()
    x[~np.isfinite(x)] = np.nan
    nan = np.isnan(x)
    stats = {"n": int(x.size), "nan_fraction_before": float(nan.mean()) if x.size else 1.0}
    if nan.all() or not nan.any():
        stats.update(nan_fraction_after=float(nan.mean()) if x.size else 1.0, n_interpolated=0)
        return x, ~nan, stats
    idx = np.arange(x.size)
    interp = np.interp(idx, idx[~nan], x[~nan])
    padded = np.concatenate([[False], nan, [False]]).astype(np.int8)
    d = np.diff(padded)
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    max_gap = int(max_gap_s * fs)
    n_filled = 0
    for s, e in zip(starts, ends):
        if e - s <= max_gap:
            x[s:e] = interp[s:e]
            n_filled += e - s
    stats.update(nan_fraction_after=float(np.isnan(x).mean()), n_interpolated=int(n_filled))
    return x, ~np.isnan(x), stats


def fill_all(x: np.ndarray) -> np.ndarray:
    """Fill every remaining NaN (so a filter can run); callers keep the validity mask."""
    x = np.asarray(x, dtype=np.float64)
    nan = np.isnan(x)
    if not nan.any():
        return x
    if nan.all():
        return np.zeros_like(x)
    idx = np.arange(x.size)
    return np.interp(idx, idx[~nan], x[~nan])


def _apply(sos: np.ndarray, x: np.ndarray) -> np.ndarray:
    # sosfiltfilt needs a minimum length; very short inputs are returned unfiltered.
    if x.shape[0] < 3 * (sos.shape[0] * 2 + 1) + 1:
        return x
    return sps.sosfiltfilt(sos, x, axis=0)


def bandpass(x: np.ndarray, fs: float, low: float, high: float, order: int = 3) -> np.ndarray:
    nyq = fs / 2.0
    high = min(high, 0.99 * nyq)
    if not 0 < low < high:
        raise ValueError(f"Invalid band-pass range {low}-{high} Hz for fs={fs}.")
    return _apply(sps.butter(order, [low / nyq, high / nyq], btype="bandpass", output="sos"), x)


def lowpass(x: np.ndarray, fs: float, cutoff: float, order: int = 2) -> np.ndarray:
    nyq = fs / 2.0
    cutoff = min(cutoff, 0.99 * nyq)
    return _apply(sps.butter(order, cutoff / nyq, btype="lowpass", output="sos"), x)


def highpass(x: np.ndarray, fs: float, cutoff: float, order: int = 4) -> np.ndarray:
    nyq = fs / 2.0
    if cutoff >= nyq:
        raise ValueError("High-pass cutoff must be below Nyquist.")
    return _apply(sps.butter(order, cutoff / nyq, btype="highpass", output="sos"), x)


def resample_to(x: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    """Polyphase resampling with the built-in anti-aliasing FIR filter."""
    if abs(fs_in - fs_out) < 1e-9:
        return np.asarray(x)
    frac = Fraction(fs_out / fs_in).limit_denominator(1000)
    return sps.resample_poly(np.asarray(x, dtype=np.float64), frac.numerator, frac.denominator, axis=0)


def valid_runs(valid: np.ndarray) -> list[tuple[int, int]]:
    """``[(start, stop), ...]`` of contiguous True runs in a boolean mask."""
    v = np.concatenate([[0], np.asarray(valid, dtype=np.int8), [0]])
    d = np.diff(v)
    return list(zip(np.where(d == 1)[0].tolist(), np.where(d == -1)[0].tolist()))


def process_valid_segments(x: np.ndarray, valid: np.ndarray, fs_in: float, fs_out: float, filt=None,
                           min_segment_s: float = 3.0) -> tuple[np.ndarray, np.ndarray, dict]:
    """Resample and filter every contiguous VALID segment independently.

    Samples inside long invalid gaps are never used to compute filtered values of valid samples (the
    earlier approach filled gaps and filtered the whole recording, letting the fill leak into samples
    next to the gap). Valid segments shorter than ``min_segment_s`` are too short for a trustworthy
    filter response and are marked invalid.

    Returns ``(out, seg_mask, info)``: ``out`` is at ``fs_out`` with NaN wherever no valid segment
    produced a value; ``seg_mask`` (at ``fs_in``) marks samples that really were filtered; ``info``
    counts excluded short segments.
    """
    x = np.asarray(x, dtype=np.float64)
    n_out = len(x) if abs(fs_in - fs_out) < 1e-9 else int(np.ceil(len(x) * fs_out / fs_in))
    out = np.full((n_out,) + x.shape[1:], np.nan)
    seg_mask = np.zeros(len(x), dtype=bool)
    min_len = max(int(round(min_segment_s * fs_in)), 2)
    n_short = 0
    for s, e in valid_runs(valid):
        if e - s < min_len:
            n_short += 1
            continue
        seg = resample_to(x[s:e], fs_in, fs_out)
        seg = filt(seg) if filt is not None else seg
        o0 = int(round(s * fs_out / fs_in))
        o1 = min(o0 + len(seg), n_out)
        out[o0:o1] = seg[: o1 - o0]
        seg_mask[s:e] = True
    return out, seg_mask, {"n_short_segments_excluded": n_short, "n_segments": len(valid_runs(valid))}
