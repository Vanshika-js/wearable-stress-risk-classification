"""Stress-threshold sweep and selection (performed on validation predictions only)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.metrics import compute_metrics, selection_score


def sweep_thresholds(y_true, proba, grid, beta: float = 2.0, min_precision: float = 0.0) -> pd.DataFrame:
    rows = []
    for t in grid:
        m = compute_metrics(y_true, proba, float(t), beta)
        rows.append({"threshold": float(t), "precision": m["stress_precision"], "recall": m["stress_recall"],
                     "f1": m["stress_f1"], "fbeta": m["stress_fbeta"], "fpr": m["stress_fpr"],
                     "false_negatives": m["stress_fn"], "false_positives": m["stress_fp"],
                     "macro_f1": m["macro_f1"], "accuracy": m["accuracy"],
                     "score": selection_score(m, min_precision)})
    return pd.DataFrame(rows)


def select_threshold(sweep: pd.DataFrame, min_precision: float) -> tuple[float, dict]:
    """Highest selection score; ties -> higher precision, then higher threshold."""
    ok = sweep[sweep["precision"] >= min_precision]
    floor_met = not ok.empty
    pool = ok if floor_met else sweep
    best = pool.sort_values(["score", "precision", "threshold"], ascending=[False, False, False]).iloc[0]
    info = {"floor_satisfied": bool(floor_met), "min_precision": min_precision,
            "validation_precision": float(best["precision"]), "validation_recall": float(best["recall"]),
            "validation_fbeta": float(best["fbeta"]), "validation_fpr": float(best["fpr"])}
    return float(best["threshold"]), info
