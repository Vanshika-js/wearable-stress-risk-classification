"""Per-signal feature extractors. Each returns ``{suffix: value}``; invalid -> NaN.

Design rules:
* Features have a physiological or statistical rationale (see ``definitions.py``).
* HRV-type features are only produced when enough artefact-free beats exist; otherwise NaN,
  which the training pipeline imputes with *training-fold* medians.
* Frequency-domain HRV (LF/HF) is intentionally omitted: 60 s windows are too short for it.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy import ndimage, signal as sps

NAN = float("nan")
MIN_VALID_IBI = 8


def _slope_per_min(x: np.ndarray, fs: float) -> float:
    if x.size < 3:
        return NAN
    t = np.arange(x.size) / fs / 60.0
    return float(np.polyfit(t, x, 1)[0])


def _basic(x: np.ndarray) -> dict[str, float]:
    return {"mean": float(np.mean(x)), "std": float(np.std(x)), "min": float(np.min(x)),
            "max": float(np.max(x)), "range": float(np.max(x) - np.min(x))}


def ibi_features(peak_times: np.ndarray) -> dict[str, float]:
    """HR/HRV features from beat times (s) with artefact rejection."""
    out = {k: NAN for k in ("hr_mean", "hr_std", "ibi_mean", "sdnn", "rmssd", "pnn50")}
    out["valid_ibi_ratio"] = 0.0
    out["n_beats"] = float(len(peak_times))
    if len(peak_times) < 3:
        return out
    ibi = np.diff(peak_times)
    ok = (ibi >= 0.33) & (ibi <= 1.5)  # 40-180 bpm
    if ok.sum() >= 2:
        med = np.median(ibi[ok])
        ok &= np.abs(ibi - med) <= 0.3 * med  # reject ectopic / missed-beat artefacts
    out["valid_ibi_ratio"] = float(ok.sum() / len(ibi))
    if ok.sum() < MIN_VALID_IBI:
        return out
    v = ibi[ok]
    hr = 60.0 / v
    # successive differences only between *adjacent* valid intervals
    pair = ok[:-1] & ok[1:]
    d = np.diff(ibi)[pair]
    out.update(hr_mean=float(hr.mean()), hr_std=float(hr.std()), ibi_mean=float(v.mean()), sdnn=float(v.std()))
    if d.size:
        out["rmssd"] = float(np.sqrt(np.mean(d ** 2)))
        out["pnn50"] = float(np.mean(np.abs(d) > 0.05))
    return out


def bvp_features(x: np.ndarray, fs: float) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    out = {"std": float(np.std(x)), "range": float(np.ptp(x)), "n_peaks": 0.0, "amp_mean": NAN}
    sd = np.std(x)
    if sd > 0:
        peaks, props = sps.find_peaks(x, distance=max(int(0.4 * fs), 1), prominence=0.3 * sd)
        out["n_peaks"] = float(len(peaks))
        if len(peaks):
            out["amp_mean"] = float(np.mean(props["prominences"]))
        ib = ibi_features(peaks / fs)
    else:
        ib = ibi_features(np.array([]))
    ib.pop("n_beats", None)
    out.update(ib)
    return out


def ecg_features(x: np.ndarray, fs: float) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    out = {"std": float(np.std(x)), "r_amp_mean": NAN}
    d = np.diff(x, prepend=x[0]) ** 2
    k = max(int(0.1 * fs), 1)
    energy = np.convolve(d, np.ones(k) / k, mode="same")
    height = 0.3 * np.percentile(energy, 99.5)
    if height <= 0:
        out.update(ibi_features(np.array([])))
        return out
    peaks, _ = sps.find_peaks(energy, height=height, distance=max(int(0.3 * fs), 1))
    # refine to the R-peak maximum within +-50 ms
    w = int(0.05 * fs)
    refined = np.array([max(p - w, 0) + int(np.argmax(np.abs(x[max(p - w, 0): p + w + 1]))) for p in peaks], dtype=int)
    if refined.size:
        out["r_amp_mean"] = float(np.mean(np.abs(x[refined])))
    out.update(ibi_features(refined / fs))
    return out


def resp_features(x: np.ndarray, fs: float) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    out = {"rate_bpm": NAN, "interval_std": NAN, "amp_mean": NAN, "std": float(np.std(x)), "n_breaths": 0.0}
    sd = np.std(x)
    if sd <= 0:
        return out
    peaks, props = sps.find_peaks(x, distance=max(int(1.5 * fs), 1), prominence=0.3 * sd)
    out["n_breaths"] = float(len(peaks))
    if len(peaks) >= 3:
        iv = np.diff(peaks) / fs
        iv = iv[(iv >= 1.5) & (iv <= 12.0)]  # 5-40 breaths/min
        if len(iv) >= 2:
            out["rate_bpm"] = float(60.0 / iv.mean())
            out["interval_std"] = float(iv.std())
        out["amp_mean"] = float(np.mean(props["prominences"]))
    return out


def emg_features(x: np.ndarray, fs: float) -> dict[str, float]:
    a = np.abs(np.asarray(x, dtype=float))
    return {"rms": float(np.sqrt(np.mean(np.asarray(x) ** 2))), "mean_abs": float(a.mean()),
            "std": float(np.std(x)), "p95_abs": float(np.percentile(a, 95))}


def eda_features(x: np.ndarray, fs: float) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    out = _basic(x)
    out["slope"] = _slope_per_min(x, fs)
    dx = np.diff(x) * fs
    out["diff_mean_abs"] = float(np.mean(np.abs(dx))) if dx.size else NAN
    out["diff_std"] = float(np.std(dx)) if dx.size else NAN
    size = int(fs * 10) | 1  # ~10 s odd-length median filter -> tonic component
    tonic = ndimage.median_filter(x, size=min(size, x.size if x.size % 2 else x.size - 1), mode="nearest")
    phasic = x - tonic
    out["tonic_mean"] = float(np.mean(tonic))
    out["phasic_std"] = float(np.std(phasic))
    out["phasic_max"] = float(np.max(phasic))
    peaks, props = sps.find_peaks(phasic, prominence=0.01, distance=max(int(fs), 1))
    out["scr_count"] = float(len(peaks))
    out["scr_amp_mean"] = float(np.mean(props["prominences"])) if len(peaks) else 0.0
    return out


def temp_features(x: np.ndarray, fs: float) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    out = _basic(x)
    out["slope"] = _slope_per_min(x, fs)
    out["delta"] = float(x[-1] - x[0])
    return out


def acc_features(x: np.ndarray, fs: float) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    out: dict[str, float] = {}
    for i, a in enumerate("xyz"):
        out[f"{a}_mean"] = float(x[:, i].mean())
        out[f"{a}_std"] = float(x[:, i].std())
    mag = np.linalg.norm(x, axis=1)
    out["mag_mean"], out["mag_std"], out["mag_max"] = float(mag.mean()), float(mag.std()), float(mag.max())
    out["intensity"] = float(np.mean(np.abs(np.diff(mag)))) if mag.size > 1 else NAN
    return out


EXTRACTORS = {"BVP": bvp_features, "ECG": ecg_features, "RESP": resp_features, "EMG": emg_features,
              "EDA": eda_features, "TEMP": temp_features, "ACC": acc_features}


def safe_extract(signal_name: str, x: np.ndarray, fs: float, diag=None) -> dict[str, float]:
    """Run one extractor. A numerical failure yields an empty dict (features -> NaN) but is COUNTED in ``diag``
    (and logged once per signal) so systematic failures are visible and can stop training."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            out = EXTRACTORS[signal_name](x, fs)
        if diag is not None:
            diag.record_ok(signal_name)
        return out
    except Exception as exc:  # noqa: BLE001 - one bad window must not stop a run, but it must be counted
        if diag is not None:
            diag.record_failure(signal_name, exc)
        return {}
