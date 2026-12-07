"""Shared test fixtures. All data here is SYNTHETIC and used only to test code paths."""
from __future__ import annotations

import sys
import tempfile
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

import train  # noqa: E402
from config import PreprocessConfig, TrainConfig  # noqa: E402
from src.data.synthetic import make_synthetic_subject  # noqa: E402
from src.models.trainer import run_training  # noqa: E402


@lru_cache(maxsize=None)
def subject(i: int = 0):
    return make_synthetic_subject(f"S{i + 2}", seed=i)


@lru_cache(maxsize=None)
def feature_table(sensor: str = "wrist", n: int = 7) -> pd.DataFrame:
    tables, _ = train.extract_dataset((subject(i) for i in range(n)), [sensor], PreprocessConfig(), "synthetic")
    return tables[sensor]


def fast_cfg(models=("logreg", "rf")) -> TrainConfig:
    return TrainConfig(models=tuple(models), fast=True, n_test_subjects=2, outer_folds=3, inner_folds=2,
                       run_loso=True, permutation_repeats=2)


@lru_cache(maxsize=None)
def trained_store(sensor: str = "wrist"):
    """Train on synthetic data into a temp folder and return (store, training_output)."""
    out = run_training(feature_table(sensor), sensor, fast_cfg())
    root = Path(tempfile.mkdtemp(prefix="wsr_test_"))
    store = train.save_artifacts(out, "synthetic", PreprocessConfig(), fast_cfg(), 7, root=root)
    return store, out
