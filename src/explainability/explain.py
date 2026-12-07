"""Global and local explanations.

* Global: Random-Forest impurity importance, permutation importance (on held-out participants,
  scored with the stress F-beta objective) and SHAP when the ``shap`` package is installed.
* Local: a model-agnostic *perturbation* explanation (replace one feature by its training median
  and measure the change in P(target class)) that works for every model, plus SHAP-based local
  values in the app when available.

Importance is not causation: these numbers describe what the fitted model relies on.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

import config
from src.evaluation.metrics import compute_metrics
from src.features.definitions import feature_description
from src.models.registry import proba_full
from src.utils.logging_utils import get_logger

log = get_logger(__name__)


def selected_mask(pipe, n_features: int) -> np.ndarray:
    """Boolean mask over the pipeline's INPUT columns that survived the fold-local selector (all True if there is none)."""
    sel = pipe.named_steps.get("selector")
    return sel.get_support() if sel is not None else np.ones(n_features, dtype=bool)


def to_full(pipe, values_k: np.ndarray, n_features: int) -> np.ndarray:
    """Map per-kept-column values (n, k) back to all input columns (n, n_features); dropped columns get 0."""
    mask = selected_mask(pipe, n_features)
    full = np.zeros((values_k.shape[0], n_features))
    full[:, mask] = values_k
    return full


def rf_importance(pipe, names: list[str]) -> pd.DataFrame:
    imp = to_full(pipe, np.asarray(pipe.named_steps["model"].feature_importances_).reshape(1, -1), len(names))[0]
    return pd.DataFrame({"feature": names, "importance": imp}).sort_values("importance", ascending=False).reset_index(drop=True)


def permutation_table_folds(fold_records, X: np.ndarray, y: np.ndarray, names: list[str], threshold: float | None,
                            beta: float, repeats: int, seed: int) -> pd.DataFrame:
    """Permutation importance on DEVELOPMENT out-of-fold data.

    ``fold_records`` = ``[(train_idx, held_out_idx, pipeline_fitted_without_held_out_participants), ...]``.
    Each pipeline is evaluated only on rows of participants it never saw, scored with the stress F-beta objective;
    results are averaged over folds and repeats. The final held-out test participants are not involved.
    """
    def scorer(est, Xs, ys):  # noqa: ANN001
        return compute_metrics(ys, proba_full(est, Xs), threshold, beta)["stress_fbeta"]

    per_fold = []
    for k, (_, te, pipe) in enumerate(fold_records):
        res = permutation_importance(pipe, X[te], y[te], scoring=scorer, n_repeats=repeats, random_state=seed + k, n_jobs=1)
        per_fold.append(res.importances)                      # (n_features, repeats)
    allr = np.concatenate(per_fold, axis=1)
    return (pd.DataFrame({"feature": names, "importance_mean": allr.mean(axis=1), "importance_std": allr.std(axis=1)})
            .sort_values("importance_mean", ascending=False).reset_index(drop=True))


def _class_values(values: Any, class_index: int) -> np.ndarray:
    """Normalise SHAP output across versions (list of arrays vs (n, f, c) array)."""
    if isinstance(values, list):
        return np.asarray(values[class_index])
    values = np.asarray(values)
    return values[:, :, class_index] if values.ndim == 3 else values


def shap_global_folds(fold_records, kind: str, X: np.ndarray, names: list[str], max_samples: int = 200,
                      seed: int = config.SEED, class_index: int = config.STRESS_INDEX):
    """SHAP for the stress class computed on DEVELOPMENT out-of-fold rows only.

    Returns ``(summary_df, shap_values, display_X)`` or ``None`` if ``shap`` is unavailable/fails. Each fold's
    pipeline explains only the participants it never saw. ``display_X`` holds imputed (unscaled) feature values
    so that the beeswarm colour scale is comparable across folds.
    """
    try:
        import shap
    except ImportError:
        log.warning("shap not installed - skipping SHAP.")
        return None
    try:
        rng = np.random.RandomState(seed)
        per_fold = max(10, max_samples // max(len(fold_records), 1))
        vals_all, disp_all = [], []
        for tr, te, pipe in fold_records:
            pre, est = pipe[:-1], pipe.named_steps["model"]
            rows = te[rng.choice(len(te), min(per_fold, len(te)), replace=False)]
            Xt = pre.transform(X[rows])
            if kind == "tree":
                vals = shap.TreeExplainer(est).shap_values(Xt)
            else:
                bg = pre.transform(X[tr][rng.choice(len(tr), min(25, len(tr)), replace=False)])
                Xt = Xt[:40]; rows = rows[:40]
                vals = shap.KernelExplainer(est.predict_proba, bg).shap_values(Xt, nsamples=100)
            vals_all.append(to_full(pipe, _class_values(vals, class_index), len(names)))
            disp_all.append(pipe.named_steps["imputer"].transform(X[rows]))
        sv, disp = np.concatenate(vals_all), np.concatenate(disp_all)
        df = (pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(sv).mean(axis=0)})
              .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))
        return df, sv, disp
    except Exception as exc:  # noqa: BLE001
        log.warning("SHAP computation failed (%s) - continuing without SHAP.", exc)
        return None


SATURATION_PP = 0.005   # if no feature moves P(target) by at least 0.5 percentage points, the score is saturated


def _logit(p: np.ndarray | float) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def local_contributions(pipe, x_row: np.ndarray, names: list[str], target_index: int = config.STRESS_INDEX) -> pd.DataFrame:
    """Perturbation explanation: change in P(target) when each feature is set to its training median.

    ``contribution`` (probability units): positive = the feature's actual value pushed P(target) *up* relative to a
    typical (median) value. ``logit_contribution`` is the same change on the log-odds scale, which stays informative when
    the score is saturated near 0 or 1 (percentage-point changes vanish there). Rows are ranked by ``contribution``
    unless the score is saturated, in which case by ``logit_contribution`` (``effect_unit`` = "log-odds").
    Missing values contribute 0.
    """
    x_row = np.asarray(x_row, dtype=float).reshape(1, -1)
    base = pipe.named_steps["imputer"].statistics_.astype(float)
    nf = x_row.shape[1]
    p0 = proba_full(pipe, x_row)[0, target_index]
    xm = np.repeat(x_row, nf, axis=0)
    idx = np.arange(nf)
    xm[idx, idx] = np.where(np.isnan(base), x_row[0], base)
    p_mod = proba_full(pipe, xm)[:, target_index]
    df = pd.DataFrame({"feature": names, "value": x_row[0], "typical_value": base,
                       "contribution": p0 - p_mod, "logit_contribution": _logit(p0) - _logit(p_mod)})
    saturated = float(df["contribution"].abs().max()) < SATURATION_PP
    df["effect_unit"] = "log-odds" if saturated else "pp"
    key = "logit_contribution" if saturated else "contribution"
    return df.sort_values(key, key=np.abs, ascending=False).reset_index(drop=True)


def local_text(contrib: pd.DataFrame, top_k: int = 3, target_name: str = "stress") -> list[str]:
    """Plain-language sentences for the top contributing features."""
    log_odds = len(contrib) > 0 and contrib["effect_unit"].iloc[0] == "log-odds"
    lines = []
    for _, r in contrib.head(top_k).iterrows():
        eff = r["logit_contribution"] if log_odds else r["contribution"]
        if not np.isfinite(eff) or abs(eff) < (0.05 if log_odds else 0.001) or not np.isfinite(r["value"]):
            continue
        rel = "higher" if r["value"] > r["typical_value"] else "lower"
        verb = "raised" if eff > 0 else "lowered"
        size = (f"the model's {target_name} log-odds by {abs(eff):.2f} (the score is already saturated, so percentage-point changes are tiny)"
                if log_odds else f"the model's {target_name} score by {abs(eff) * 100:.1f} percentage points")
        lines.append(f"{feature_description(r['feature'])} was {rel} than typical ({r['value']:.3g} vs {r['typical_value']:.3g}), which {verb} {size}.")
    return lines


def local_shap(pipe, kind: str, background_t: np.ndarray | None, x_row: np.ndarray, names: list[str],
               class_index: int = config.STRESS_INDEX) -> pd.DataFrame | None:
    """SHAP values for one window (None if ``shap`` is missing or the explainer fails).

    ``background_t`` is a matrix of already-transformed (imputed + scaled) training-like rows, only
    needed for non-tree models (KernelExplainer).
    """
    try:
        import shap
    except ImportError:
        return None
    try:
        pre, est = pipe[:-1], pipe.named_steps["model"]
        xt = pre.transform(np.asarray(x_row, dtype=float).reshape(1, -1))
        if kind == "tree":
            vals = shap.TreeExplainer(est).shap_values(xt)
        else:
            if background_t is None:
                return None
            vals = shap.KernelExplainer(est.predict_proba, background_t[:25]).shap_values(xt, nsamples=100)
        sv = to_full(pipe, _class_values(vals, class_index)[:1], len(names))[0]
        return (pd.DataFrame({"feature": names, "shap_value": sv})
                .sort_values("shap_value", key=np.abs, ascending=False).reset_index(drop=True))
    except Exception as exc:  # noqa: BLE001
        log.warning("Local SHAP failed: %s", exc)
        return None
