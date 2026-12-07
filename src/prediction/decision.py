"""Stress-threshold decision rule shared by training, evaluation and the app.

Rule (documented in docs/METHODOLOGY.md):
  1. If P(stress) >= threshold            -> predict Stress.
  2. Otherwise                            -> predict the more probable of the NON-stress classes.
``threshold=None`` means plain arg-max; an array gives one threshold per row (used to pool LOSO folds). Windows where the rule differs from arg-max are flagged
(``override``) so the interface never silently hides that the threshold changed the outcome.
"""
from __future__ import annotations

import numpy as np

import config


def decide(proba: np.ndarray, threshold: "float | np.ndarray | None", stress_index: int = config.STRESS_INDEX) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(decision, argmax, override)`` for an ``(n, n_classes)`` probability matrix."""
    proba = np.asarray(proba, dtype=float)
    argmax = proba.argmax(axis=1)
    if threshold is None:
        return argmax.copy(), argmax, np.zeros(len(argmax), dtype=bool)
    non_stress = proba.copy()
    non_stress[:, stress_index] = -np.inf
    fallback = non_stress.argmax(axis=1)
    is_stress = proba[:, stress_index] >= threshold
    decision = np.where(is_stress, stress_index, fallback)
    return decision, argmax, decision != argmax
