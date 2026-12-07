"""Session context and cached loaders shared by all pages."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
import streamlit as st

import config
from src.models.artifacts import ArtifactStore, list_variants
from src.prediction.predictor import StressPredictor
from src.prediction.risk import RiskConfig
from src.reporting.history import HistoryDB


@dataclass
class Context:
    mode: str                  # "Standard" | "Advanced"
    theme: str                 # "light" | "dark"
    source: str               # "real" | "synthetic"
    sensor: str               # "wrist" | "chest"
    wesad_path: str
    risk: RiskConfig
    predictor: StressPredictor | None
    store: ArtifactStore
    variant: str | None = None

    @property
    def advanced(self) -> bool:
        return self.mode == "Advanced"


@st.cache_resource(show_spinner=False)
def _predictor(source: str, sensor: str, variant: str | None, mtime: float) -> StressPredictor:
    return StressPredictor(ArtifactStore(source, sensor, variant=variant))


def get_predictor(source: str, sensor: str, variant: str | None = None) -> StressPredictor | None:
    store = ArtifactStore(source, sensor, variant=variant)
    return _predictor(source, sensor, variant, store.mtime()) if store.is_trained() else None


@st.cache_data(show_spinner=False)
def _features(source: str, sensor: str, variant: str | None, mtime: float) -> pd.DataFrame | None:
    p = config.processed_dir(source) / f"features_{sensor}{'__' + variant if variant else ''}.csv"
    return pd.read_csv(p) if p.exists() else None


def get_features(source: str, sensor: str, variant: str | None = None) -> pd.DataFrame | None:
    return _features(source, sensor, variant, ArtifactStore(source, sensor, variant=variant).mtime())


@st.cache_resource(show_spinner=False)
def get_history() -> HistoryDB:
    return HistoryDB()


def trained_sources() -> list[str]:
    return [
        source
        for source in config.SOURCES
        if any(
            ArtifactStore(source, sensor).is_trained()
            or bool(list_variants(source, sensor))
            for sensor in config.SENSORS
        )
    ]


def trained_sensors(source: str) -> list[str]:
    return [k for k in config.SENSORS if ArtifactStore(source, k).is_trained() or bool(list_variants(source, k))]
