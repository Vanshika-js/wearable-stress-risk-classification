"""Reading and writing everything ``train.py`` produces, so the app can reproduce predictions.

Layout (per source ``real|synthetic`` and sensor ``wrist|chest``)::

    models/<source>/<sensor>/
        metadata.json            preprocessing config, feature definitions, split, thresholds, versions
        results.json             all metrics (nested-CV on development participants, held-out test, LOSO)
        models/<key>.joblib      fitted pipelines (imputer + scaler + model)
        oof_predictions.csv      out-of-fold validation probabilities (development participants)
        test_predictions.csv     held-out participant probabilities
        loso_predictions.csv     leave-one-subject-out probabilities (all participants)
        threshold_sweeps.csv     threshold sweep on validation predictions
        importance_*.csv, shap_*.csv/npz
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

import config
from src.utils.io_utils import load_json, save_json


class ArtifactStore:
    def __init__(self, source: str, sensor: str, root: Path | None = None, variant: str | None = None):
        if source not in config.SOURCES:
            raise ValueError(f"source must be one of {config.SOURCES}")
        if variant is not None and not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", variant):
            raise ValueError("variant must be 1-40 characters of letters, digits, '-' or '_'.")
        self.source, self.sensor, self.variant = source, sensor, variant
        # a variant lives in its own folder next to the base model, so pilot artifacts are never overwritten
        self.dir = (root or config.artifact_root(source)) / (sensor if variant is None else f"{sensor}__{variant}")
        self.models_dir = self.dir / "models"

    # ------------------------------------------------------------------ status
    def is_trained(self) -> bool:
        return ((self.dir / "metadata.json").exists() and (self.dir / "results.json").exists()
                and any(self.models_dir.glob("*.joblib")))

    def mtime(self) -> float:
        p = self.dir / "metadata.json"
        return p.stat().st_mtime if p.exists() else 0.0

    # ------------------------------------------------------------------ write
    def save_json(self, name: str, obj: Any) -> None:
        save_json(obj, self.dir / name)

    def save_model(self, key: str, pipe) -> None:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipe, self.models_dir / f"{key}.joblib", compress=3)

    def save_csv(self, name: str, df: pd.DataFrame) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(self.dir / name, index=False)

    def save_npz(self, name: str, **arrays: np.ndarray) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.dir / name, **arrays)

    # ------------------------------------------------------------------ read
    def metadata(self) -> dict[str, Any]:
        return load_json(self.dir / "metadata.json")

    def results(self) -> dict[str, Any]:
        return load_json(self.dir / "results.json")

    def model(self, key: str):
        return joblib.load(self.models_dir / f"{key}.joblib")

    def model_keys(self) -> list[str]:
        return sorted(p.stem for p in self.models_dir.glob("*.joblib"))

    def csv(self, name: str) -> pd.DataFrame | None:
        p = self.dir / name
        return pd.read_csv(p) if p.exists() else None

    def npz(self, name: str):
        p = self.dir / name
        return np.load(p, allow_pickle=False) if p.exists() else None


def list_variants(source: str, sensor: str, root: Path | None = None) -> list[str]:
    """Names of trained variant folders ``<sensor>__<variant>`` for a source."""
    base = root or config.artifact_root(source)
    if not base.is_dir():
        return []
    out = []
    for p in sorted(base.glob(f"{sensor}__*")):
        v = p.name.split("__", 1)[1]
        if ArtifactStore(source, sensor, root, v).is_trained():
            out.append(v)
    return out
