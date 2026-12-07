"""Prediction from saved artifacts - the single code path used by both Standard and Advanced views."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

import config
from config import PreprocessConfig
from src.explainability.explain import local_contributions, local_text
from src.features.definitions import schema_hash
from src.features.feature_sets import EDA_EPS, build_feature_set
from src.models.artifacts import ArtifactStore
from src.models.registry import proba_full, to_matrix
from src.prediction.decision import decide
from src.prediction.risk import RiskConfig, categorize, confidence_level
from src.prediction.schema import validate_feature_frame
from src.preprocessing.pipeline import process_subject
from src.utils.logging_utils import get_logger

log = get_logger(__name__)
PROBA_COLS = [f"p_{c.lower()}" for c in config.CLASS_NAMES]


class StressPredictor:
    def __init__(self, store: ArtifactStore):
        if not store.is_trained():
            raise FileNotFoundError(f"No trained artifacts found in {store.dir}. Run train.py first.")
        self.store = store
        self.meta: dict[str, Any] = store.metadata()
        self._models: dict[str, Any] = {}
        saved = self.meta.get("feature_schema_hash")
        if saved is not None and saved != schema_hash(self.meta["sensor"]):
            raise ValueError("Saved artifacts were trained with different feature definitions than this code version; "
                             "retrain with train.py to avoid silently mismatched features.")

    # ------------------------------------------------------------------ properties
    @property
    def feature_names(self) -> list[str]:
        return self.meta["feature_names"]

    @property
    def model_features(self) -> list[str]:
        """Columns actually fed to the models, in training order (schema features minus those inactive in development data)."""
        return self.meta.get("active_features") or self.meta["feature_names"]

    @property
    def feature_set(self) -> str:
        return self.meta.get("feature_set", "A0")

    def _arm_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Model-input columns: the existing features (A0) or the row-wise construction of the trained feature set (A0r, A1)."""
        return frame if self.feature_set == "A0" else build_feature_set(frame, self.feature_set, float(self.meta.get("eps", EDA_EPS)))

    def model_vector(self, feature_row) -> np.ndarray:
        """One window's model-input vector (in ``model_features`` order) from a row of the standard window features."""
        row = pd.DataFrame([dict(feature_row)]).apply(pd.to_numeric, errors="coerce")
        return self._arm_frame(row)[self.model_features].to_numpy(dtype=float)[0]

    @property
    def best_model(self) -> str:
        return self.meta["best_model"]

    @property
    def is_synthetic(self) -> bool:
        return self.meta.get("data_source") == "synthetic"

    @property
    def preprocess_config(self) -> PreprocessConfig:
        return PreprocessConfig.from_dict(self.meta["preprocess"])

    def model_keys(self) -> list[str]:
        return [k for k in self.meta["models"] if k in self.store.model_keys()]

    def model_display(self, key: str) -> str:
        return self.meta["models"][key]["display"]

    def default_threshold(self, key: str | None = None) -> float:
        return float(self.meta["models"][key or self.best_model]["threshold"])

    def pipeline(self, key: str | None = None):
        key = key or self.best_model
        if key not in self._models:
            pipe = self.store.model(key)
            n_in = len(pipe.named_steps["imputer"].statistics_)
            if n_in != len(self.model_features):
                raise ValueError(f"Model '{key}' expects {n_in} features but metadata lists {len(self.model_features)}; artifacts are inconsistent.")
            self._models[key] = pipe
        return self._models[key]

    # ------------------------------------------------------------------ prediction
    def predict_features(self, feats: pd.DataFrame, model_key: str | None = None, threshold: float | None = None,
                         risk: RiskConfig | None = None) -> pd.DataFrame:
        key = model_key or self.best_model
        thr = self.default_threshold(key) if threshold is None else float(threshold)
        clean = validate_feature_frame(feats, self.feature_names).reset_index(drop=True)
        proba = proba_full(self.pipeline(key), to_matrix(self._arm_frame(clean), self.model_features))
        decision, argmax, override = decide(proba, thr)
        order = np.sort(proba, axis=1)
        margin = order[:, -1] - order[:, -2]
        keep = [c for c in ("subject", "window_start_s", "window_end_s", "label") if c in clean.columns]
        out = clean[keep].copy()
        if "window_start_s" not in out.columns:  # uploaded features without timing
            out.insert(0, "window_start_s", np.arange(len(out)) * self.preprocess_config.step_s)
            clean.insert(0, "window_start_s", out["window_start_s"].to_numpy())
        out.insert(0, "window_index", np.arange(len(out)))     # row k of `out` <-> row k of the stored feature frame
        clean.insert(0, "window_index", np.arange(len(clean)))
        out[PROBA_COLS] = proba
        names = np.array(config.CLASS_NAMES)
        out["argmax_class"], out["predicted_class"] = names[argmax], names[decision]
        out["threshold_override"] = override
        out["decision_probability"] = proba[np.arange(len(proba)), decision]
        out["confidence_margin"] = margin
        out["confidence_level"] = confidence_level(margin)
        out["risk_category"] = categorize(proba[:, config.STRESS_INDEX], risk)
        out["model"], out["threshold"] = key, thr
        assert len(out) == len(clean) == len(proba)
        out.attrs["feature_frame"] = clean
        return out

    def predict_signals(self, signals: dict[str, np.ndarray], subject_id: str = "upload", **kw):
        """Raw signals -> features (same preprocessing as training) -> predictions."""
        feats, table, report, ps = process_subject(signals, None, self.meta["sensor"], self.preprocess_config, subject_id)
        if feats.empty:
            raise ValueError("No analysable windows: recording too short or too many invalid samples. "
                             f"Window length is {self.preprocess_config.window_s:g} s.")
        return self.predict_features(feats, **kw), feats, table, report

    # ------------------------------------------------------------------ explanation
    def explain_window(self, feature_row: pd.Series | dict, model_key: str | None = None,
                       target_index: int = config.STRESS_INDEX, top_k: int = 3) -> tuple[pd.DataFrame, list[str]]:
        x = self.model_vector(feature_row)
        contrib = local_contributions(self.pipeline(model_key), x, self.model_features, target_index)
        defs = self.meta.get("model_feature_definitions") or self.meta["feature_definitions"]
        contrib["description"] = contrib["feature"].map({d["name"]: d["description"] for d in defs})
        return contrib, local_text(contrib, top_k, config.CLASS_NAMES[target_index].lower())
