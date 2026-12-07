"""WESAD discovery, loading and validation.

WESAD ships one pickle per participant: ``WESAD/S2/S2.pkl`` ... ``S17/S17.pkl`` (S1 and S12 do
not exist). Each pickle holds ``{'signal': {'wrist': {...}, 'chest': {...}}, 'label': ndarray,
'subject': str}``. Labels are sampled at 700 Hz; wrist channels use the E4 rates (BVP 64 Hz,
EDA/TEMP 4 Hz, ACC 32 Hz); chest channels are 700 Hz.

SECURITY NOTE: ``pickle`` can execute arbitrary code. Only load the official WESAD files
that you downloaded yourself.
"""
from __future__ import annotations

import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

import config
from src.utils.logging_utils import get_logger

log = get_logger(__name__)
_SUBJECT_RE = re.compile(r"^S\d+$")

# Plausible physical ranges. Violations only produce warnings (units can differ by export).
_PLAUSIBLE = {
    ("wrist", "TEMP"): (20.0, 45.0),
    ("chest", "TEMP"): (20.0, 45.0),
    ("wrist", "EDA"): (0.0, 100.0),
    ("chest", "EDA"): (0.0, 100.0),
}


class WesadDataError(Exception):
    """Raised when the WESAD folder or a participant file is missing or malformed."""


@dataclass
class SubjectRecord:
    subject_id: str
    wrist: dict[str, np.ndarray]
    chest: dict[str, np.ndarray]
    labels: np.ndarray
    source: str = "wesad"  # "wesad" or "synthetic"
    meta: dict[str, Any] = field(default_factory=dict)

    def signals(self, sensor: str) -> dict[str, np.ndarray]:
        if sensor not in config.SENSORS:
            raise ValueError(f"Unknown sensor '{sensor}'. Expected one of {config.SENSORS}.")
        return self.wrist if sensor == "wrist" else self.chest

    @property
    def duration_s(self) -> float:
        return len(self.labels) / config.LABEL_FS


def discover_subjects(data_path: str | Path) -> dict[str, Path]:
    """Return ``{'S2': Path(.../S2.pkl), ...}`` sorted numerically."""
    root = Path(data_path).expanduser()
    if not root.is_dir():
        raise WesadDataError(f"WESAD path does not exist or is not a folder: {root}")
    found: dict[str, Path] = {}
    for p in sorted(root.rglob("S*.pkl")):
        if not _SUBJECT_RE.match(p.stem):
            continue
        if p.stem in found:
            raise WesadDataError(f"Participant {p.stem} appears more than once: {found[p.stem]} and {p}. Remove the duplicate.")
        found[p.stem] = p
    if not found:
        raise WesadDataError(
            f"No participant files (S2/S2.pkl, S3/S3.pkl, ...) found under {root}. "
            "Point --data-path at the folder that contains the S* participant folders."
        )
    return dict(sorted(found.items(), key=lambda kv: int(kv[0][1:])))


def _as_channel(arr: Any) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 2 and a.shape[1] == 1:
        a = a[:, 0]
    return a


def verify_subject_identity(path: Path, pickle_subject: Any) -> str:
    """Participant id must agree between file name, parent folder and the id stored inside the pickle."""
    stem, folder = path.stem, path.parent.name
    if not _SUBJECT_RE.match(stem):
        raise WesadDataError(f"{path.name}: file name is not a participant id like 'S2'.")
    if _SUBJECT_RE.match(folder) and folder.upper() != stem.upper():
        raise WesadDataError(f"Participant identity mismatch: folder '{folder}' contains file '{path.name}'.")
    if pickle_subject is None:
        log.warning("%s: pickle has no 'subject' field; using the file name as participant id.", path.name)
        return stem
    inside = str(pickle_subject).strip()
    if inside.upper() != stem.upper():
        raise WesadDataError(f"Participant identity mismatch: file '{path.name}' stores subject '{inside}'. "
                             "Refusing to continue because windows would be attributed to the wrong participant.")
    return stem


def load_subject(path: str | Path, sensors: tuple[str, ...] = config.SENSORS) -> SubjectRecord:
    """Load one participant pickle and normalise channel names/shapes."""
    path = Path(path)
    try:
        with open(path, "rb") as fh:
            raw = pickle.load(fh, encoding="latin1")  # WESAD pickles were written by Python 2
    except Exception as exc:
        raise WesadDataError(f"Could not read {path}: {exc}") from exc
    if not isinstance(raw, dict) or "signal" not in raw or "label" not in raw:
        raise WesadDataError(f"{path.name}: expected a dict with 'signal' and 'label' keys.")
    sig = raw["signal"]
    if "wrist" not in sig or "chest" not in sig:
        raise WesadDataError(f"{path.name}: 'signal' must contain 'wrist' and 'chest'.")

    out: dict[str, dict[str, np.ndarray]] = {"wrist": {}, "chest": {}}
    for sensor in config.SENSORS:
        if sensor not in sensors:
            continue
        renamed = {config.CHEST_NAME_MAP.get(k, k) if sensor == "chest" else k: v for k, v in sig[sensor].items()}
        missing = [n for n in config.RAW_FS[sensor] if n not in renamed]
        if missing:
            raise WesadDataError(f"{path.name}: missing {sensor} channels {missing}.")
        out[sensor] = {n: _as_channel(renamed[n]) for n in config.RAW_FS[sensor]}
    labels = np.asarray(raw["label"]).reshape(-1).astype(np.int16)
    sid = verify_subject_identity(path, raw.get("subject"))
    return SubjectRecord(sid, out["wrist"], out["chest"], labels)


def validate_subject(rec: SubjectRecord, sensors: tuple[str, ...] = config.SENSORS) -> dict[str, Any]:
    """Inspect one participant. Returns a report with ``errors`` (fatal) and ``warnings``."""
    rep: dict[str, Any] = {"subject": rec.subject_id, "signals": {}, "warnings": [], "errors": []}
    label_dur = len(rec.labels) / config.LABEL_FS
    if len(rec.labels) == 0:
        rep["errors"].append("Label array is empty.")
    for sensor in sensors:
        for name, fs in config.RAW_FS[sensor].items():
            arr = rec.signals(sensor).get(name)
            key = f"{sensor}.{name}"
            if arr is None or arr.shape[0] == 0:
                rep["errors"].append(f"{key}: signal missing or empty.")
                continue
            if name == "ACC" and (arr.ndim != 2 or arr.shape[1] != 3):
                rep["errors"].append(f"{key}: expected shape (N, 3), got {arr.shape}.")
                continue
            if name != "ACC" and arr.ndim != 1:
                rep["errors"].append(f"{key}: expected 1-D signal, got shape {arr.shape}.")
                continue
            finite = np.isfinite(arr)
            vals = arr[finite]
            dur = arr.shape[0] / fs
            info = {
                "fs_hz": fs, "n_samples": int(arr.shape[0]), "duration_s": float(dur),
                "nan_fraction": float(1 - finite.mean()),
                "min": float(vals.min()) if vals.size else None,
                "max": float(vals.max()) if vals.size else None,
                "std": float(vals.std()) if vals.size else None,
            }
            rep["signals"][key] = info
            if vals.size == 0 or info["std"] == 0:
                rep["warnings"].append(f"{key}: signal is empty or constant.")
            if info["nan_fraction"] > 0.05:
                rep["warnings"].append(f"{key}: {info['nan_fraction']:.1%} non-finite samples.")
            rng = _PLAUSIBLE.get((sensor, name))
            if rng and vals.size and (info["min"] < rng[0] or info["max"] > rng[1]):
                rep["warnings"].append(f"{key}: values outside plausible range {rng} (min={info['min']:.2f}, max={info['max']:.2f}).")
            if label_dur > 0:
                rel = abs(dur - label_dur) / label_dur
                if rel > 0.05:
                    rep["errors"].append(f"{key}: duration {dur:.0f}s differs from label duration {label_dur:.0f}s by {rel:.1%}.")
                elif abs(dur - label_dur) > 2.0:
                    rep["warnings"].append(f"{key}: duration differs from labels by {abs(dur - label_dur):.1f}s.")
    durs = [v["duration_s"] for v in rep["signals"].values()]
    rep["alignment"] = {"label_duration_s": label_dur,
                        "max_signal_duration_discrepancy_s": float(max(abs(d - label_dur) for d in durs)) if durs else None,
                        "assumption": config.SYNCHRONIZATION_NOTE}
    uniq, cnt = np.unique(rec.labels, return_counts=True)
    rep["label_counts"] = {int(u): int(c) for u, c in zip(uniq, cnt)}
    unknown = [int(u) for u in uniq if int(u) not in config.LABEL_DEFINITIONS]
    if unknown:
        rep["errors"].append(f"Unknown label values {unknown}; expected 0-7.")
    present = [k for k in config.LABEL_MAP if rep["label_counts"].get(k, 0) > 0]
    if len(present) < len(config.LABEL_MAP):
        rep["warnings"].append(f"Primary classes missing for this participant: {sorted(set(config.LABEL_MAP) - set(present))}.")
    rep["ok"] = not rep["errors"]
    return rep
