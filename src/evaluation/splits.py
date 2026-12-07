"""Participant-independent splitting with explicit leakage and class-coverage checks."""
from __future__ import annotations

from typing import Iterator

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

import config
from src.utils.logging_utils import get_logger

log = get_logger(__name__)


class LeakageError(RuntimeError):
    """The same participant appears on both sides of a split."""


class FoldClassError(RuntimeError):
    """A training fold lacks one or more classes, so a valid multiclass model cannot be fitted."""


def select_test_subjects(subjects: list[str], n_test: int, seed: int) -> list[str]:
    """Deterministically choose held-out participants (kept untouched until final evaluation)."""
    subjects = sorted(set(subjects), key=lambda s: (len(s), s))
    if n_test >= len(subjects) - 2:
        raise ValueError(f"Need at least 3 development participants; have {len(subjects)} total, {n_test} requested for test.")
    rng = np.random.RandomState(seed)
    return sorted(rng.choice(subjects, size=n_test, replace=False).tolist(), key=lambda s: (len(s), s))


def assert_no_leakage(groups: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray) -> None:
    overlap = set(groups[train_idx]) & set(groups[test_idx])
    if overlap:
        raise LeakageError(f"Participant leakage: {sorted(overlap)} in both train and test.")


def missing_classes(y: np.ndarray, n_classes: int = config.N_CLASSES) -> list[int]:
    return [c for c in range(n_classes) if not np.any(y == c)]


def check_fold_classes(y_train: np.ndarray, y_val: np.ndarray, fold_name: str,
                       n_classes: int = config.N_CLASSES, warnings_out: list[str] | None = None) -> None:
    """Raise if the training part lacks a class; warn (and record) if the validation part lacks one.

    A validation part without a class makes that class's recall/precision undefined for the fold;
    pooled metrics over all folds remain valid, but per-fold numbers must not be over-interpreted.
    """
    mt = missing_classes(y_train, n_classes)
    if mt:
        raise FoldClassError(f"{fold_name}: training data has no windows of class(es) "
                             f"{[config.CLASS_NAMES[c] for c in mt]}; cannot fit a {n_classes}-class model. "
                             "Use fewer folds or more participants.")
    mv = missing_classes(y_val, n_classes)
    if mv:
        msg = f"{fold_name}: validation data has no windows of class(es) {[config.CLASS_NAMES[c] for c in mv]}; per-fold metrics for them are undefined."
        log.warning(msg)
        if warnings_out is not None:
            warnings_out.append(msg)


def group_folds(y: np.ndarray, groups: np.ndarray, n_splits: int, seed: int, fold_name: str = "CV",
                warnings_out: list[str] | None = None, max_tries: int = 25) -> list[tuple[np.ndarray, np.ndarray]]:
    """Stratified, shuffled, participant-grouped folds (each participant in exactly one test fold).

    Different shuffles are tried (deterministically: seed, seed+1, ...) until every training AND
    validation part contains all classes. If only the validation condition cannot be met, the best
    attempt is returned with a recorded warning; if a training part lacks a class, ``FoldClassError`` is raised.
    """
    n_groups = len(np.unique(groups))
    if n_groups < 2:
        raise ValueError(f"{fold_name}: at least 2 participants are required to form participant-grouped folds, found {n_groups}.")
    n_splits = max(2, min(n_splits, n_groups))
    best, best_missing = None, None
    for t in range(max_tries):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + t)
        folds = list(cv.split(np.zeros(len(y)), y, groups))
        train_missing = sum(len(missing_classes(y[tr])) for tr, _ in folds)
        val_missing = sum(len(missing_classes(y[te])) for _, te in folds)
        score = (train_missing, val_missing)
        if best is None or score < best_missing:
            best, best_missing = folds, score
        if score == (0, 0):
            break
    for k, (tr, te) in enumerate(best):
        assert_no_leakage(groups, tr, te)
        check_fold_classes(y[tr], y[te], f"{fold_name} fold {k + 1}/{len(best)}", warnings_out=warnings_out)
    return best


def leave_one_subject_out(groups: np.ndarray, subset: list[str] | None = None) -> Iterator[tuple[np.ndarray, np.ndarray, str]]:
    """LOSO over ``subset`` participants (default all). Training data = every OTHER participant in ``groups``."""
    ids = sorted(set(groups) if subset is None else set(subset), key=lambda s: (len(s), s))
    for g in ids:
        te = np.where(groups == g)[0]
        tr = np.where(groups != g)[0]
        assert_no_leakage(groups, tr, te)
        yield tr, te, g
