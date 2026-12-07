"""Project-defined risk categories (NOT clinical thresholds) and confidence labels."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import config


def validate_probabilities(p, name: str = "probability") -> np.ndarray:
    """Return ``p`` as a float array after checking it is finite and within [0, 1] (tiny rounding is clipped)."""
    arr = np.asarray(p, dtype=float)
    if arr.size == 0:
        raise ValueError(f"{name}: empty input.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name}: contains NaN or infinite values.")
    if np.any(arr < -1e-9) or np.any(arr > 1 + 1e-9):
        raise ValueError(f"{name}: values must lie in [0, 1] (found min {arr.min():.4g}, max {arr.max():.4g}).")
    return np.clip(arr, 0.0, 1.0)


@dataclass
class RiskConfig:
    elevated: float = config.DEFAULT_RISK_ELEVATED
    high: float = config.DEFAULT_RISK_HIGH

    def __post_init__(self) -> None:
        if not 0.0 < self.elevated < self.high < 1.0:
            raise ValueError("Risk thresholds must satisfy 0 < elevated < high < 1.")

    def to_dict(self) -> dict:
        return {"elevated": self.elevated, "high": self.high}


def categorize(p_stress: float | np.ndarray, cfg: RiskConfig | None = None):
    """Map model stress probability to LOW / ELEVATED / HIGH."""
    cfg = cfg or RiskConfig()
    arr = np.atleast_1d(validate_probabilities(p_stress, "stress probability"))
    out = np.where(arr >= cfg.high, "HIGH", np.where(arr >= cfg.elevated, "ELEVATED", "LOW"))
    return str(out[0]) if np.ndim(p_stress) == 0 else out


def confidence_level(margin: float | np.ndarray):
    """Qualitative confidence from the top-1 minus top-2 probability margin (not calibrated)."""
    arr = np.atleast_1d(validate_probabilities(margin, "confidence margin"))
    out = np.where(arr >= config.CONFIDENCE_MARGIN_HIGH, "High",
                   np.where(arr >= config.CONFIDENCE_MARGIN_MODERATE, "Moderate", "Low"))
    return str(out[0]) if np.ndim(margin) == 0 else out


def overall_risk(p_stress: np.ndarray, cfg: RiskConfig | None = None,
                 min_fraction: float = config.OVERALL_RISK_MIN_FRACTION) -> str:
    """Risk of a multi-window recording.

    Rule (project-defined, deliberately recall-oriented): the recording is HIGH if at least
    ``min_fraction`` of its windows are HIGH, else ELEVATED if at least ``min_fraction`` of its
    windows are ELEVATED or HIGH, else LOW. A plain mean would hide sustained stress episodes
    inside long recordings.
    """
    cats = np.atleast_1d(categorize(validate_probabilities(p_stress, "stress probabilities"), cfg))
    if np.mean(cats == "HIGH") >= min_fraction:
        return "HIGH"
    if np.mean(cats != "LOW") >= min_fraction:
        return "ELEVATED"
    return "LOW"
