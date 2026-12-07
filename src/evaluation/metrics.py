"""Recall-focused metrics for the three-class problem (stress is the class of interest)."""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score)

import config
from src.prediction.decision import decide


def fbeta(precision: float, recall: float, beta: float) -> float:
    b2 = beta ** 2
    denom = b2 * precision + recall
    return float((1 + b2) * precision * recall / denom) if denom > 0 else 0.0


def compute_metrics(y_true, proba, threshold, beta: float = 2.0,
                    n_classes: int = config.N_CLASSES) -> dict[str, Any]:
    """All headline metrics for one set of predictions using the stress-threshold decision rule."""
    y_true = np.asarray(y_true, dtype=int)
    proba = np.asarray(proba, dtype=float)
    pred, _, override = decide(proba, threshold)
    labels = list(range(n_classes))
    cm = confusion_matrix(y_true, pred, labels=labels)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p, r, f, s = precision_recall_fscore_support(y_true, pred, labels=labels, zero_division=0)
        _, _, f_w, _ = precision_recall_fscore_support(y_true, pred, labels=labels, average="weighted", zero_division=0)
    si = config.STRESS_INDEX
    is_s, pred_s = y_true == si, pred == si
    tp, fn = int((is_s & pred_s).sum()), int((is_s & ~pred_s).sum())
    fp, tn = int((~is_s & pred_s).sum()), int((~is_s & ~pred_s).sum())
    out: dict[str, Any] = {
        "n": int(len(y_true)), "threshold": (None if threshold is None else float(np.mean(threshold))),
        "accuracy": float((pred == y_true).mean()) if len(y_true) else float("nan"),
        "macro_f1": float(np.mean(f)), "weighted_f1": float(f_w),
        "stress_precision": float(p[si]), "stress_recall": float(r[si]), "stress_f1": float(f[si]),
        "stress_fbeta": fbeta(float(p[si]), float(r[si]), beta), "beta": beta,
        "stress_fpr": float(fp / (fp + tn)) if (fp + tn) else float("nan"),
        "stress_fn": fn, "stress_fp": fp, "stress_tp": tp, "stress_tn": tn,
        "per_class": {config.CLASS_NAMES[i]: {"precision": float(p[i]), "recall": float(r[i]),
                                              "f1": float(f[i]), "support": int(s[i])} for i in labels},
        "confusion_matrix": cm.tolist(), "n_threshold_overrides": int(override.sum()),
    }
    # ranking metrics (threshold independent); undefined when a class is absent
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            out["stress_roc_auc"] = float(roc_auc_score(is_s, proba[:, si])) if 0 < is_s.sum() < len(is_s) else float("nan")
            out["stress_pr_auc"] = float(average_precision_score(is_s, proba[:, si])) if is_s.sum() else float("nan")
            out["macro_roc_auc_ovr"] = (float(roc_auc_score(y_true, proba, multi_class="ovr", labels=labels))
                                        if len(np.unique(y_true)) == n_classes else float("nan"))
        except ValueError:
            out.update(stress_roc_auc=float("nan"), stress_pr_auc=float("nan"), macro_roc_auc_ovr=float("nan"))
    return out


def selection_score(m: dict[str, Any], min_precision: float) -> float:
    """Recall-weighted selection score: stress F-beta, softly penalised below a precision floor.

    The penalty ``(precision / floor)^2`` stops a model that flags (almost) every window as
    stress from winning purely on recall.
    """
    f = m["stress_fbeta"]
    pr = m["stress_precision"]
    return float(f * min(1.0, pr / min_precision) ** 2) if min_precision > 0 else float(f)
