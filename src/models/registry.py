"""Candidate models, their hyper-parameter grids and pipeline construction.

Every model is wrapped in ``imputer -> scaler -> model`` so that all preprocessing is *fitted on
the training fold only*. Class imbalance is handled with class/sample weights inside each fit;
SMOTE is optional (``--smote``) and, when used, lives inside the pipeline (training folds only).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier)
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

import config
from config import TrainConfig
from src.evaluation.splits import group_folds
from src.utils.logging_utils import get_logger

log = get_logger(__name__)


class GroupCalibratedSVC(ClassifierMixin, BaseEstimator):
    """RBF-SVM whose probabilities are calibrated with PARTICIPANT-GROUPED cross-fitting.

    ``SVC(probability=True)`` and ``CalibratedClassifierCV`` calibrate on ordinary stratified folds, which
    place windows of the same participant on both sides of a calibration split. Here:

    1. ``groups`` (participant ids of the training rows) must be passed to ``fit`` (``model__groups=...``
       inside the pipeline); a missing ``groups`` raises instead of silently using ordinary folds.
    2. Out-of-fold SVM decision scores are produced with participant-grouped folds
       (``splits.group_folds``: no participant on both sides, every training part contains all classes).
    3. A multinomial logistic regression on those out-of-fold scores maps scores to class probabilities
       (Platt-style sigmoid/softmax calibration).
    4. The final SVM is refit on all training rows; ``predict_proba = calibrator(decision_function)``.
    Limitation: the final SVM sees more data than each cross-fit SVM, so the score scale differs slightly
    (the same approximation scikit-learn's ``ensemble=False`` makes).
    """

    def __init__(self, C: float = 1.0, class_weight=None, n_splits: int = 3, random_state: int = 0):
        self.C, self.class_weight, self.n_splits, self.random_state = C, class_weight, n_splits, random_state

    def _svc(self) -> SVC:
        return SVC(C=self.C, kernel="rbf", gamma="scale", decision_function_shape="ovr",
                   class_weight=self.class_weight, random_state=self.random_state)

    def fit(self, X, y, groups=None):
        if groups is None:
            raise ValueError("GroupCalibratedSVC.fit requires participant 'groups'; refusing to calibrate on ordinary folds.")
        X, y, groups = np.asarray(X, dtype=float), np.asarray(y, dtype=int), np.asarray(groups)
        if len(groups) != len(y):
            raise ValueError("groups must have one entry per training row.")
        warn: list[str] = []
        folds = group_folds(y, groups, self.n_splits, self.random_state, fold_name="SVM calibration", warnings_out=warn)
        self.classes_ = np.unique(y)
        scores = np.zeros((len(y), len(self.classes_)))
        self.calibration_splits_ = []
        for tr, te in folds:
            scores[te] = self._svc().fit(X[tr], y[tr]).decision_function(X[te])
            self.calibration_splits_.append((sorted(set(groups[tr].tolist())), sorted(set(groups[te].tolist()))))
        self.calibration_warnings_ = warn
        self.calibrator_ = LogisticRegression(C=1.0, max_iter=2000, class_weight=self.class_weight).fit(scores, y)
        self.svc_ = self._svc().fit(X, y)
        return self

    def decision_function(self, X):
        return self.svc_.decision_function(np.asarray(X, dtype=float))

    def predict_proba(self, X):
        return self.calibrator_.predict_proba(self.decision_function(X))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class FoldLocalSelector(BaseEstimator, TransformerMixin):
    """Feature selection fitted on the TRAINING rows of a fold only (it lives inside the pipeline).

    1. drops columns that are all-NaN or constant in the training rows;
    2. if ``redundancy_threshold`` is set, scans the remaining columns IN THEIR ORIGINAL ORDER and drops any column whose
       absolute Spearman correlation with an already kept column is >= the threshold (first-listed wins; the order is
       fixed by the written feature-set definition, never by outcomes or labels).
    Labels are not used. Held-out rows cannot influence which columns are kept because ``fit`` never sees them.
    """

    def __init__(self, redundancy_threshold: float | None = 0.95):
        self.redundancy_threshold = redundancy_threshold

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        thr = self.redundancy_threshold
        if thr is not None and not 0.0 < thr <= 1.0:
            raise ValueError("redundancy_threshold must be in (0, 1] or None.")
        informative = [j for j in range(X.shape[1]) if np.isfinite(X[:, j]).any() and np.nanmax(X[:, j]) != np.nanmin(X[:, j])]
        kept: list[int] = []
        if informative:
            corr = pd.DataFrame(X[:, informative]).corr(method="spearman").abs().to_numpy()
            kept_pos: list[int] = []
            for a, j in enumerate(informative):
                if thr is None or not any(corr[a, b] >= thr for b in kept_pos):    # NaN correlations never count as redundant
                    kept_pos.append(a); kept.append(j)
        if not kept:
            raise ValueError("FoldLocalSelector: no informative (non-constant) feature in the training rows.")
        self.support_ = np.zeros(X.shape[1], dtype=bool)
        self.support_[kept] = True
        self.n_features_in_ = X.shape[1]
        return self

    def get_support(self) -> np.ndarray:
        return self.support_

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.support_]


@dataclass
class ModelSpec:
    key: str
    display: str
    build: Callable[[dict, int, bool, int, bool], Any]  # params, seed, balanced, n_jobs, fast
    grid: list[dict]
    fast_grid: list[dict]
    kind: str                      # "tree" | "linear" | "kernel" (selects the SHAP explainer)
    uses_sample_weight: bool = False
    needs_groups: bool = False     # estimator must receive participant groups at fit time
    note: str = ""


def _logreg(p, seed, balanced, n_jobs, fast):
    return LogisticRegression(C=p["C"], max_iter=3000, class_weight="balanced" if balanced else None, random_state=seed)


def _rf(p, seed, balanced, n_jobs, fast):
    return RandomForestClassifier(n_estimators=60 if fast else 300, max_depth=p["max_depth"],
                                  min_samples_leaf=p["min_samples_leaf"], n_jobs=n_jobs, random_state=seed,
                                  class_weight="balanced_subsample" if balanced else None)


def _et(p, seed, balanced, n_jobs, fast):
    return ExtraTreesClassifier(n_estimators=60 if fast else 300, max_depth=p["max_depth"],
                                min_samples_leaf=p["min_samples_leaf"], n_jobs=n_jobs, random_state=seed,
                                class_weight="balanced_subsample" if balanced else None)


def _svm(p, seed, balanced, n_jobs, fast):
    return GroupCalibratedSVC(C=p["C"], class_weight="balanced" if balanced else None, n_splits=3, random_state=seed)


def _xgb(p, seed, balanced, n_jobs, fast):
    from xgboost import XGBClassifier
    return XGBClassifier(objective="multi:softprob", n_estimators=60 if fast else 250, max_depth=p["max_depth"],
                         learning_rate=p["learning_rate"], subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                         eval_metric="mlogloss", random_state=seed, n_jobs=n_jobs, verbosity=0)


def _lgbm(p, seed, balanced, n_jobs, fast):
    from lightgbm import LGBMClassifier
    return LGBMClassifier(n_estimators=60 if fast else 250, num_leaves=p["num_leaves"], learning_rate=p["learning_rate"],
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, min_child_samples=10,
                          class_weight="balanced" if balanced else None, random_state=seed, n_jobs=n_jobs, verbose=-1)


def _hgb(p, seed, balanced, n_jobs, fast):
    return HistGradientBoostingClassifier(max_iter=60 if fast else 200, max_leaf_nodes=p["num_leaves"],
                                          learning_rate=p["learning_rate"], random_state=seed,
                                          class_weight="balanced" if balanced else None)


_TREE_GRID = [{"max_depth": d, "min_samples_leaf": m} for d in (None, 8) for m in (1, 3)]
_GBM_GRID = [{"num_leaves": n, "learning_rate": lr} for n in (15, 31) for lr in (0.05, 0.1)]

SPECS: dict[str, ModelSpec] = {
    "logreg": ModelSpec("logreg", "Logistic Regression", _logreg, [{"C": c} for c in (0.1, 1.0, 10.0)], [{"C": 1.0}], "linear"),
    "rf": ModelSpec("rf", "Random Forest", _rf, _TREE_GRID, _TREE_GRID[:1], "tree"),
    "svm": ModelSpec("svm", "Support Vector Machine (RBF, participant-grouped calibration)", _svm,
                     [{"C": c} for c in (0.5, 2.0, 8.0)], [{"C": 2.0}], "kernel", needs_groups=True),
    "extra_trees": ModelSpec("extra_trees", "Extra Trees", _et, _TREE_GRID, _TREE_GRID[:1], "tree"),
    "xgboost": ModelSpec("xgboost", "XGBoost", _xgb,
                         [{"max_depth": d, "learning_rate": lr} for d in (3, 5) for lr in (0.05, 0.1)],
                         [{"max_depth": 3, "learning_rate": 0.1}], "tree", uses_sample_weight=True),
    "lightgbm": ModelSpec("lightgbm", "LightGBM", _lgbm, _GBM_GRID, _GBM_GRID[:1], "tree"),
    "hist_gb": ModelSpec("hist_gb", "HistGradientBoosting (LightGBM alternative)", _hgb, _GBM_GRID, _GBM_GRID[:1], "kernel",
                         note="scikit-learn alternative used when LightGBM is not installed"),
}


def _importable(mod: str) -> bool:
    try:
        __import__(mod)
        return True
    except Exception:  # noqa: BLE001
        return False


def resolve_models(requested: tuple[str, ...] | list[str]) -> list[ModelSpec]:
    """Map requested keys to specs; unavailable optional libraries are skipped or substituted."""
    out: list[ModelSpec] = []
    for key in requested:
        if key not in SPECS:
            raise ValueError(f"Unknown model '{key}'. Available: {sorted(SPECS)}")
        if key == "xgboost" and not _importable("xgboost"):
            log.warning("xgboost is not installed - skipping XGBoost.")
            continue
        if key == "lightgbm" and not _importable("lightgbm"):
            log.warning("lightgbm is not installed - substituting scikit-learn HistGradientBoosting.")
            key = "hist_gb"
        out.append(SPECS[key])
    if not out:
        raise ValueError("No usable models selected.")
    return out


def build_pipeline(spec: ModelSpec, params: dict, cfg: TrainConfig):
    if cfg.use_smote and spec.needs_groups:
        raise ValueError(f"--smote cannot be combined with '{spec.key}': resampling inside the pipeline would break the "
                         "participant grouping needed for its calibration. Remove one of them.")
    balanced = not cfg.use_smote
    est = spec.build(params, cfg.seed, balanced, cfg.n_jobs, cfg.fast)
    steps = [("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
    if cfg.redundancy_threshold is not None:      # fold-local constant/all-NaN + redundancy filtering (after imputation, before scaling)
        steps.append(("selector", FoldLocalSelector(cfg.redundancy_threshold)))
    steps.append(("scaler", StandardScaler()))
    if cfg.use_smote:
        try:
            from imblearn.over_sampling import SMOTE
            from imblearn.pipeline import Pipeline as ImbPipeline
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("--smote requires the 'imbalanced-learn' package.") from exc
        steps.append(("smote", SMOTE(random_state=cfg.seed, k_neighbors=3)))
        return ImbPipeline(steps + [("model", est)])
    return Pipeline(steps + [("model", est)])


def fit_pipeline(pipe, spec: ModelSpec, X: np.ndarray, y: np.ndarray, cfg: TrainConfig, groups: np.ndarray | None = None):
    """Fit one pipeline. ``groups`` (participant ids of the rows) is mandatory for group-aware estimators."""
    if spec.needs_groups:
        if groups is None:
            raise ValueError(f"Model '{spec.key}' needs participant groups at fit time.")
        pipe.fit(X, y, model__groups=np.asarray(groups))
    elif spec.uses_sample_weight and not cfg.use_smote:
        pipe.fit(X, y, model__sample_weight=compute_sample_weight("balanced", y))
    else:
        pipe.fit(X, y)
    return pipe


def proba_full(pipe, X: np.ndarray, n_classes: int = config.N_CLASSES) -> np.ndarray:
    """predict_proba with columns guaranteed to be ordered by class index 0..n_classes-1."""
    p = pipe.predict_proba(X)
    classes = [int(c) for c in pipe.classes_]
    if classes == list(range(n_classes)):
        return p
    out = np.zeros((len(X), n_classes))
    out[:, classes] = p
    return out


def to_matrix(df: pd.DataFrame, names: list[str]) -> np.ndarray:
    return df[names].to_numpy(dtype=float)
