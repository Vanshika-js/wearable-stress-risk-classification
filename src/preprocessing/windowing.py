"""Window segmentation and label alignment."""
from __future__ import annotations

import numpy as np

import config


def window_starts(duration_s: float, window_s: float, step_s: float) -> np.ndarray:
    """Start times (s) of all complete windows that fit in ``duration_s``."""
    if window_s <= 0 or step_s <= 0:
        raise ValueError("window_s and step_s must be positive.")
    if duration_s < window_s:
        return np.array([], dtype=float)
    n = int(np.floor((duration_s - window_s) / step_s + 1e-9)) + 1
    return np.arange(n, dtype=float) * step_s


def slice_window(arr: np.ndarray, fs: float, t0: float, t1: float) -> np.ndarray:
    return arr[int(round(t0 * fs)): int(round(t1 * fs))]


def window_label(labels: np.ndarray, t0: float, t1: float, fs: float = config.LABEL_FS) -> tuple[int, float]:
    """Majority raw label of a window and its purity (fraction of samples with that label)."""
    seg = labels[int(round(t0 * fs)): int(round(t1 * fs))]
    if seg.size == 0:
        return -1, 0.0
    counts = np.bincount(seg.astype(np.int64).clip(min=0), minlength=8)
    lab = int(counts.argmax())
    return lab, float(counts[lab] / seg.size)
