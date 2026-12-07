"""Central configuration for the Wearable-Signal Stress-Risk Classification project.

Everything that influences preprocessing, training or prediction lives here (or in the
JSON metadata written by ``train.py``) so that the Streamlit app reproduces predictions
exactly as the training pipeline produced them.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# --------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
LOGS_DIR = ROOT / "logs"
DB_PATH = DATA_DIR / "history.sqlite3"

# "real" artifacts come from a local WESAD training run; "synthetic" artifacts come from
# ``train.py --synthetic`` and exist only to test the interface. They never mix.
SOURCES = ("real", "synthetic")


def artifact_root(source: str) -> Path:
    return MODELS_DIR / source


def processed_dir(source: str) -> Path:
    return PROCESSED_DIR / source


# --------------------------------------------------------------------------- project
PROJECT_TITLE = "Wearable-Signal Stress-Risk Classification"
SIH_PROBLEM_ID = "SIH26186"
SIH_EVENT = "Smart India Hackathon 2026"
SEED = 42

DISCLAIMER = (
    "EXPERIMENTAL RESEARCH PROTOTYPE. This tool classifies physiological-signal patterns "
    "learned from a public research dataset. It is not a clinically validated medical device, "
    "does not diagnose any psychological or medical condition, and must not be used to make "
    "health decisions. Model probabilities are not calibrated clinical probabilities, and risk "
    "categories (LOW / ELEVATED / HIGH) are project-defined, not clinical thresholds."
)

# --------------------------------------------------------------------------- labels
# WESAD label definitions (from the dataset readme, to be re-verified against the
# readme.pdf shipped with your copy of WESAD):
LABEL_DEFINITIONS = {
    0: "not defined / transient",
    1: "baseline",
    2: "stress (TSST)",
    3: "amusement",
    4: "meditation",
    5: "ignored (per WESAD readme)",
    6: "ignored (per WESAD readme)",
    7: "ignored (per WESAD readme)",
}
# Primary three-class experiment: raw WESAD label -> model class index.
LABEL_MAP = {1: 0, 2: 1, 3: 2}
CLASS_NAMES = ("Baseline", "Stress", "Amusement")
N_CLASSES = len(CLASS_NAMES)
STRESS_INDEX = 1

# --------------------------------------------------------------------------- sensors
SENSORS = ("wrist", "chest")
# Sampling rates documented for WESAD (Empatica E4 wrist, RespiBAN chest, labels at 700 Hz).
RAW_FS: dict[str, dict[str, float]] = {
    "wrist": {"BVP": 64.0, "EDA": 4.0, "TEMP": 4.0, "ACC": 32.0},
    "chest": {"ACC": 700.0, "ECG": 700.0, "EMG": 700.0, "EDA": 700.0, "TEMP": 700.0, "RESP": 700.0},
}
LABEL_FS = 700.0
# Rates after (anti-aliased) resampling. Only chest slow signals are resampled; this is
# justified because EDA/TEMP/RESP/ACC statistics carry no information above a few Hz.
PROCESSED_FS: dict[str, dict[str, float]] = {
    "wrist": dict(RAW_FS["wrist"]),
    "chest": {"ACC": 35.0, "ECG": 700.0, "EMG": 700.0, "EDA": 4.0, "TEMP": 4.0, "RESP": 35.0},
}
# WESAD chest channel names differ in case from the names used here.
CHEST_NAME_MAP = {"Temp": "TEMP", "Resp": "RESP"}

# Synchronisation assumption (also documented in docs/METHODOLOGY.md and shown in the app):
SYNCHRONIZATION_NOTE = (
    "WESAD pickles contain no per-sample timestamps. Following the dataset documentation (the pickles hold synchronised "
    "chest, wrist and label streams), every channel is assumed to start at t = 0 of the same recording and to run at its "
    "documented sampling rate. This cannot be verified from the files: only the duration agreement between channels and "
    "labels is checked (warning above 2 s, error above 5 %). A residual clock offset between the wrist and chest devices "
    "or the labels would shift windows relative to their labels; the 80 % label-purity rule limits but does not remove this effect."
)

# --------------------------------------------------------------------------- risk
RISK_LABELS = ("LOW", "ELEVATED", "HIGH")
DEFAULT_RISK_ELEVATED = 0.35  # P(stress) at or above this -> ELEVATED (project-defined)
DEFAULT_RISK_HIGH = 0.65      # P(stress) at or above this -> HIGH (project-defined)
OVERALL_RISK_MIN_FRACTION = 0.20  # share of windows needed to assign a recording-level category
CONFIDENCE_MARGIN_HIGH = 0.50  # top-1 minus top-2 probability
CONFIDENCE_MARGIN_MODERATE = 0.20


@dataclass
class PreprocessConfig:
    window_s: float = 60.0
    step_s: float = 30.0                # 60 s window with 30 s overlap
    min_label_purity: float = 0.80
    max_nan_fraction: float = 0.20      # window discarded if any signal exceeds this
    max_gap_s: float = 2.0              # NaN gaps up to this length are interpolated

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PreprocessConfig":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


@dataclass
class TrainConfig:
    seed: int = SEED
    n_test_subjects: int = 3            # held-out participants, untouched until the end
    outer_folds: int = 4                # nested CV on development participants
    inner_folds: int = 3                # hyper-parameter tuning folds
    beta: float = 2.0                   # F-beta for the stress class (recall-weighted)
    min_stress_precision: float = 0.60  # guards against "predict everything as stress"
    threshold_grid: tuple[float, ...] = tuple(round(x, 2) for x in [i / 100 for i in range(10, 91, 2)])
    models: tuple[str, ...] = ("logreg", "rf", "svm", "extra_trees", "xgboost", "lightgbm")
    fast: bool = False                  # reduced grids, for smoke tests
    use_smote: bool = False             # optional, applied inside training folds only
    redundancy_threshold: float | None = None  # fold-local |Spearman| redundancy filter (None = off, the original behaviour)
    run_loso: bool = True
    n_jobs: int = 1
    permutation_repeats: int = 10
    shap_max_samples: int = 200

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["threshold_grid"] = list(self.threshold_grid)
        d["models"] = list(self.models)
        return d
