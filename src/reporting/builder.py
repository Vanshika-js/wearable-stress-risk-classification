"""Turn real prediction output into the data structure consumed by the PDF generator (with validation)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

import config
from src.prediction.predictor import StressPredictor
from src.prediction.risk import RiskConfig, confidence_level, overall_risk
from src.reporting.identifiers import sanitize_identifier
from src.reporting.pdf_report import new_report_id

_KEY_FEATURES = {
    "wrist": ["wrist_bvp_hr_mean", "wrist_eda_mean", "wrist_temp_mean", "wrist_acc_intensity"],
    "chest": ["chest_ecg_hr_mean", "chest_resp_rate_bpm", "chest_eda_mean", "chest_emg_rms"],
}
REQUIRED_PRED_COLS = ("window_start_s", "p_stress", "predicted_class", "risk_category", "confidence_margin", "model", "threshold")


def validate_prediction_frame(pred: pd.DataFrame) -> None:
    """Raise ``ValueError`` with a clear message unless ``pred`` is a usable, non-empty prediction table."""
    if pred is None or not isinstance(pred, pd.DataFrame):
        raise ValueError("Predictions must be a pandas DataFrame.")
    if pred.empty:
        raise ValueError("No windows were analysed, so there is nothing to report. Check the input recording length and quality.")
    missing = [c for c in REQUIRED_PRED_COLS if c not in pred.columns]
    if missing:
        raise ValueError(f"Prediction table is missing required column(s): {missing}.")
    p = pred["p_stress"].to_numpy(dtype=float)
    if not np.all(np.isfinite(p)) or p.min() < -1e-9 or p.max() > 1 + 1e-9:
        raise ValueError("p_stress must be finite and within [0, 1].")
    bad = set(pred["risk_category"]) - set(config.RISK_LABELS)
    if bad:
        raise ValueError(f"Unknown risk categories {sorted(bad)}; expected {config.RISK_LABELS}.")
    bad = set(pred["predicted_class"]) - set(config.CLASS_NAMES)
    if bad:
        raise ValueError(f"Unknown predicted classes {sorted(bad)}; expected {config.CLASS_NAMES}.")
    if pred["model"].nunique() != 1 or pred["threshold"].nunique() != 1:
        raise ValueError("A report must describe a single model and threshold.")


def summarize_predictions(pred: pd.DataFrame, risk: RiskConfig) -> dict[str, Any]:
    validate_prediction_frame(pred)
    p = pred["p_stress"].to_numpy(dtype=float)
    return {"n_windows": int(len(pred)), "mean_stress_prob": float(p.mean()), "max_stress_prob": float(p.max()),
            "overall_risk": overall_risk(p, risk), "n_stress_windows": int((pred["predicted_class"] == "Stress").sum()),
            "class_counts": {k: int(v) for k, v in pred["predicted_class"].value_counts().items()}}


def _check_alignment(pred: pd.DataFrame, feats: pd.DataFrame) -> None:
    """Prediction row k must correspond to feature row k (same windows, same order)."""
    if len(feats) != len(pred):
        raise ValueError(f"Feature rows ({len(feats)}) and prediction rows ({len(pred)}) are not aligned.")
    if "window_index" in pred.columns and "window_index" in feats.columns and not np.array_equal(pred["window_index"].to_numpy(), feats["window_index"].to_numpy()):
        raise ValueError("Feature rows and prediction rows have different window indices.")
    if "window_start_s" in feats.columns and not np.allclose(pred["window_start_s"].to_numpy(dtype=float), feats["window_start_s"].to_numpy(dtype=float)):
        raise ValueError("Feature rows and prediction rows have different window start times.")


def _participant_status(pred: pd.DataFrame, split: dict) -> str:
    if "subject" not in pred.columns:
        return "uploaded sample (not a WESAD participant of this training run)"
    subs = sorted(set(pred["subject"].astype(str)))
    status = []
    for s in subs:
        if s in split["test_subjects"]:
            status.append(f"{s}: held-out participant (never used for training, tuning or selection)")
        elif s in split["development_subjects"]:
            status.append(f"{s}: development participant (used to train/select this model; NOT an independent test)")
        else:
            status.append(f"{s}: not part of this training run")
    return "; ".join(status)


def build_report_data(predictor: StressPredictor, pred: pd.DataFrame, sample_id: str, risk: RiskConfig,
                      report_id: str | None = None) -> dict[str, Any]:
    validate_prediction_frame(pred)
    meta, key = predictor.meta, str(pred["model"].iloc[0])
    feats = pred.attrs.get("feature_frame")
    summary = summarize_predictions(pred, risk)
    data: dict[str, Any] = {
        "report_id": report_id or new_report_id(), "sample_id": sanitize_identifier(sample_id), "sensor": meta["sensor"],
        "model_name": predictor.model_display(key), "data_source": meta["data_source"],
        "threshold": float(pred["threshold"].iloc[0]), "summary": summary, "risk_config": risk.to_dict(),
        "windows": [{"window_start_s": float(r.window_start_s), "p_stress": float(r.p_stress),
                     "predicted_class": r.predicted_class, "risk_category": r.risk_category} for r in pred.itertuples()],
        "confidence_text": (f"Average model confidence margin {pred['confidence_margin'].mean():.2f} "
                            f"({confidence_level(float(pred['confidence_margin'].mean()))}); this is not a calibrated probability."),
    }
    if feats is not None:
        _check_alignment(pred, feats)
        i = int(pred["p_stress"].to_numpy().argmax())
        contrib, lines = predictor.explain_window(feats.iloc[i], key)
        unit = str(contrib["effect_unit"].iloc[0])
        data["effect_unit"] = unit
        data["top_features"] = [{"feature": r.feature, "label": r.description, "value": float(r.value),
                                 "typical_value": float(r.typical_value), "contribution": float(r.contribution),
                                 "effect": float(r.logit_contribution if unit == "log-odds" else r.contribution * 100.0)}
                                for r in contrib.head(8).itertuples() if np.isfinite(r.value) and np.isfinite(r.typical_value)]
        data["explanation"] = lines
        defs = {d["name"]: d["description"] for d in meta["feature_definitions"]}
        data["signal_summary"] = [(defs[f], f"mean {feats[f].mean():.3g} (min {feats[f].min():.3g}, max {feats[f].max():.3g})")
                                  for f in _KEY_FEATURES[meta["sensor"]] if f in feats.columns and feats[f].notna().any()]
    res = predictor.store.results()["models"][key]
    t, sp = res["test_at_threshold"], meta["split"]
    data["model_info"] = [
        ("Training data", "WESAD (wearable stress and affect dataset)" if meta["data_source"] == "wesad" else "SYNTHETIC demo data"),
        ("Participants in this training run", f"{sp['n_subjects_total']} total: {sp['n_subjects_development']} development (training, tuning, selection), "
                                             f"{sp['n_subjects_test']} held-out (final evaluation only)" if "n_subjects_total" in sp else
                                             f"{len(sp['development_subjects'])} development, {len(sp['test_subjects'])} held-out"),
        ("This sample", _participant_status(pred, sp)),
        ("Trained", meta["trained_at"]), ("Window", f"{meta['preprocess']['window_s']:g} s, step {meta['preprocess']['step_s']:g} s"),
        ("Decision rule", meta["decision_rule"]),
        ("Held-out participants", ", ".join(sp["test_subjects"])),
        ("Held-out stress recall / precision / F1", f"{t['stress_recall']:.2f} / {t['stress_precision']:.2f} / {t['stress_f1']:.2f} "
                                                   f"(only {len(sp['test_subjects'])} participants: a noisy estimate)")]
    data["n_training_participants"] = sp.get("n_subjects_total", len(sp["development_subjects"]) + len(sp["test_subjects"]))
    return data
