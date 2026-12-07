"""Feature registry: every feature has a name, a signal group and a physiological rationale.

Wrist and chest features carry different prefixes (``wrist_*`` / ``chest_*``) so the two
pipelines can never be mixed by accident.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class FeatureDef:
    name: str
    sensor: str
    signal: str
    description: str  # plain-language meaning, also used in explanations


_EDA = [
    ("mean", "Average skin conductance (\u00b5S)"), ("std", "Variability of skin conductance"),
    ("min", "Lowest skin conductance"), ("max", "Highest skin conductance"),
    ("range", "Skin conductance range (max - min)"), ("slope", "Trend of skin conductance (\u00b5S/min)"),
    ("diff_mean_abs", "Average rate of change of skin conductance"), ("diff_std", "Variability of the rate of change of skin conductance"),
    ("tonic_mean", "Slow (tonic) skin conductance level"), ("phasic_std", "Strength of fast (phasic) skin conductance responses"),
    ("phasic_max", "Largest fast skin conductance deviation"), ("scr_count", "Number of skin conductance responses"),
    ("scr_amp_mean", "Average amplitude of skin conductance responses"),
]
_TEMP = [
    ("mean", "Average skin temperature (\u00b0C)"), ("std", "Variability of skin temperature"),
    ("min", "Lowest skin temperature"), ("max", "Highest skin temperature"),
    ("range", "Skin temperature range"), ("slope", "Trend of skin temperature (\u00b0C/min)"),
    ("delta", "Skin temperature change over the window"),
]
_ACC = [
    ("x_mean", "Mean acceleration, x axis"), ("y_mean", "Mean acceleration, y axis"), ("z_mean", "Mean acceleration, z axis"),
    ("x_std", "Movement variability, x axis"), ("y_std", "Movement variability, y axis"), ("z_std", "Movement variability, z axis"),
    ("mag_mean", "Mean acceleration magnitude"), ("mag_std", "Variability of acceleration magnitude"),
    ("mag_max", "Peak acceleration magnitude"), ("intensity", "Movement intensity (mean absolute change of magnitude)"),
]
_BVP = [
    ("std", "Pulse-wave amplitude variability"), ("range", "Pulse-wave amplitude range"),
    ("n_peaks", "Number of detected pulse peaks"), ("hr_mean", "Mean heart rate from pulse peaks (bpm)"),
    ("hr_std", "Heart-rate variability within the window (bpm)"), ("ibi_mean", "Mean inter-beat interval (s)"),
    ("sdnn", "Overall heart-rate variability (SDNN, s)"), ("rmssd", "Short-term heart-rate variability (RMSSD, s)"),
    ("pnn50", "Share of successive beat intervals differing by >50 ms"), ("amp_mean", "Mean pulse-peak prominence"),
    ("valid_ibi_ratio", "Share of beat intervals that passed quality checks"),
]
_ECG = [
    ("n_beats", "Number of detected heart beats"), ("hr_mean", "Mean heart rate from ECG (bpm)"),
    ("hr_std", "Heart-rate variability within the window (bpm)"), ("ibi_mean", "Mean R-R interval (s)"),
    ("sdnn", "Overall heart-rate variability (SDNN, s)"), ("rmssd", "Short-term heart-rate variability (RMSSD, s)"),
    ("pnn50", "Share of successive R-R intervals differing by >50 ms"), ("r_amp_mean", "Mean R-peak amplitude"),
    ("std", "ECG signal variability"), ("valid_ibi_ratio", "Share of R-R intervals that passed quality checks"),
]
_RESP = [
    ("rate_bpm", "Breathing rate (breaths/min)"), ("interval_std", "Irregularity of breathing intervals (s)"),
    ("amp_mean", "Mean breath amplitude"), ("std", "Respiration signal variability"), ("n_breaths", "Number of detected breaths"),
]
_EMG = [
    ("rms", "Muscle activity (RMS)"), ("mean_abs", "Mean absolute muscle activity"),
    ("std", "Muscle activity variability"), ("p95_abs", "High-end (95th percentile) muscle activity"),
]

_LAYOUT = {
    "wrist": [("BVP", _BVP), ("EDA", _EDA), ("TEMP", _TEMP), ("ACC", _ACC)],
    "chest": [("ECG", _ECG), ("RESP", _RESP), ("EMG", _EMG), ("EDA", _EDA), ("TEMP", _TEMP), ("ACC", _ACC)],
}

FEATURES: dict[str, list[FeatureDef]] = {
    sensor: [FeatureDef(f"{sensor}_{sig.lower()}_{suffix}", sensor, sig, desc)
             for sig, items in groups for suffix, desc in items]
    for sensor, groups in _LAYOUT.items()
}


def feature_names(sensor: str) -> list[str]:
    return [f.name for f in FEATURES[sensor]]


def feature_description(name: str) -> str:
    for defs in FEATURES.values():
        for f in defs:
            if f.name == name:
                return f.description
    from src.features.feature_sets import describe          # experiment feature sets (A1_*, elapsed_time_s)
    return describe(name) or name


def schema_hash(sensor: str) -> str:
    """Fingerprint of the ordered feature names; stored with trained artifacts and re-checked at prediction time."""
    return hashlib.sha256("\n".join(feature_names(sensor)).encode("utf-8")).hexdigest()[:16]
