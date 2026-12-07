"""Participant-independent training, nested validation, threshold selection and final evaluation.

Protocol (see docs/METHODOLOGY.md). The held-out test participants are touched ONLY in phase 4.

Phase 0  choose held-out participants (seeded) and active features from DEVELOPMENT data only
Phase 1  per model, on development participants: nested participant-grouped CV
         (inner folds tune hyper-parameters, outer folds give out-of-fold probabilities), stress-threshold
         selection on those out-of-fold probabilities, final tuning and refit on all development participants,
         and (optional) leave-one-subject-out over DEVELOPMENT participants in which hyper-parameters AND the
         threshold are re-selected inside every LOSO training fold
Phase 2  model selection on development validation results only
Phase 3  explainability (permutation importance, SHAP) on development out-of-fold held-out folds only
Phase 4  FIRST access to the held-out participants: one evaluation of every fitted model
"""
from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Callable

import numpy as np
import pandas as pd

import config
from config import TrainConfig
from src.evaluation.metrics import compute_metrics, selection_score
from src.evaluation.splits import (assert_no_leakage, check_fold_classes, group_folds, leave_one_subject_out,
                                   missing_classes, select_test_subjects)
from src.evaluation.thresholds import select_threshold, sweep_thresholds
from src.explainability import explain
from src.features.definitions import feature_names
from src.features.feature_sets import EDA_EPS, arm_feature_names, build_feature_set
from src.models.registry import ModelSpec, build_pipeline, fit_pipeline, proba_full, resolve_models
from src.utils.logging_utils import get_logger

log = get_logger(__name__)
PROBA_COLS = [f"p_{c.lower()}" for c in config.CLASS_NAMES]


def _fit(spec: ModelSpec, params: dict, X: np.ndarray, y: np.ndarray, cfg: TrainConfig, groups: np.ndarray):
    return fit_pipeline(build_pipeline(spec, params, cfg), spec, X, y, cfg, groups)


def find_inactive_features(df_dev: pd.DataFrame, names: list[str]) -> dict[str, str]:
    """Features that carry no information in the DEVELOPMENT data (all NaN, or a single constant value)."""
    out = {}
    for n in names:
        col = df_dev[n].replace([np.inf, -np.inf], np.nan)
        if col.isna().all():
            out[n] = "all_nan"
        elif col.nunique(dropna=True) <= 1:
            out[n] = "constant"
    return out


def tune_params(spec: ModelSpec, X, y, groups, cfg: TrainConfig, seed: int, fold_name: str = "tuning",
                warn: list[str] | None = None) -> tuple[dict, list[dict], np.ndarray]:
    """Pick hyper-parameters by participant-grouped inner CV (arg-max decisions, F-beta with precision floor).

    Also returns the inner out-of-fold probabilities of the chosen parameters; callers that must choose a
    stress threshold without touching held-out data (LOSO) use them.
    """
    grid = spec.fast_grid if cfg.fast else spec.grid
    folds = group_folds(y, groups, cfg.inner_folds, seed, fold_name, warn)
    table, oofs = [], []
    for params in grid:
        oof = np.zeros((len(y), config.N_CLASSES))
        for tr, te in folds:
            oof[te] = proba_full(_fit(spec, params, X[tr], y[tr], cfg, groups[tr]), X[te])
        m = compute_metrics(y, oof, None, cfg.beta)
        table.append({"params": params, "score": selection_score(m, cfg.min_stress_precision),
                      "stress_recall": m["stress_recall"], "stress_precision": m["stress_precision"], "macro_f1": m["macro_f1"]})
        oofs.append(oof)
    best = max(range(len(table)), key=lambda i: (table[i]["score"], table[i]["macro_f1"]))
    return table[best]["params"], (table if len(grid) > 1 else []), oofs[best]


def nested_oof(spec: ModelSpec, X, y, groups, cfg: TrainConfig, warn: list[str]):
    """Out-of-fold probabilities where hyper-parameters were tuned *inside* each outer training fold.

    Returns ``(oof, chosen_params, fold_records)``; ``fold_records`` holds ``(train_idx, test_idx, fitted_pipeline)``
    so that explainability can be computed on the held-out folds without refitting.
    """
    oof = np.full((len(y), config.N_CLASSES), np.nan)
    chosen, records = [], []
    for k, (tr, te) in enumerate(group_folds(y, groups, cfg.outer_folds, cfg.seed, "outer CV", warn)):
        params, _, _ = tune_params(spec, X[tr], y[tr], groups[tr], cfg, cfg.seed + k + 1, f"inner CV (outer fold {k + 1})", warn)
        pipe = _fit(spec, params, X[tr], y[tr], cfg, groups[tr])
        oof[te] = proba_full(pipe, X[te])
        chosen.append(params)
        records.append((tr, te, pipe))
    if np.isnan(oof).any():
        raise RuntimeError("Out-of-fold predictions do not cover all development windows.")
    return oof, chosen, records


def fold_fingerprint(y: np.ndarray, groups: np.ndarray, tr: np.ndarray, te: np.ndarray, cfg: TrainConfig, seed: int) -> str:
    """Hash of one LOSO fold: held-out participant(s), training participants and the INNER fold partition.

    Inner folds depend only on labels-as-stratification-targets, participant ids and the seed, never on the feature matrix,
    so every arm (feature set) must produce the same fingerprint; the experiment runner asserts this.
    """
    inner = [(sorted(set(groups[tr][a].tolist())), sorted(set(groups[tr][b].tolist())))
             for a, b in group_folds(y[tr], groups[tr], cfg.inner_folds, seed, "fingerprint", None)]
    payload = {"held_out": sorted(set(groups[te].tolist())), "train": sorted(set(groups[tr].tolist())), "inner": inner}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def loso_nested(spec: ModelSpec, X, y, groups, df_meta: pd.DataFrame, cfg: TrainConfig, warn: list[str]):
    """Leave-one-subject-out over DEVELOPMENT participants with ALL selection repeated inside each fold.

    For every held-out participant: hyper-parameters are tuned by grouped inner CV on the remaining participants
    only, the stress threshold is chosen on that inner CV's out-of-fold predictions, the model is refit on the
    remaining participants and then applied once to the held-out participant. Nothing about the held-out
    participant (or the final test participants) influences these choices.
    """
    frames, info = [], []
    for i, (tr, te, sid) in enumerate(leave_one_subject_out(groups)):
        check_fold_classes(y[tr], y[te], f"LOSO fold {sid}", warnings_out=warn)
        params, _, inner_oof = tune_params(spec, X[tr], y[tr], groups[tr], cfg, cfg.seed + 1000 + i, f"LOSO {sid} inner CV", warn)
        sweep = sweep_thresholds(y[tr], inner_oof, cfg.threshold_grid, cfg.beta, cfg.min_stress_precision)
        thr, tinfo = select_threshold(sweep, cfg.min_stress_precision)
        pipe = _fit(spec, params, X[tr], y[tr], cfg, groups[tr])
        fr = _pred_frame(df_meta.iloc[te], proba_full(pipe, X[te]), spec.key, "loso_dev")
        fr["threshold"] = thr
        frames.append(fr)
        info.append({"subject": sid, "params": params, "threshold": thr, "floor_satisfied": tinfo["floor_satisfied"],
                     "fold_fingerprint": fold_fingerprint(y, groups, tr, te, cfg, cfg.seed + 1000 + i),
                     "train_participants": sorted(set(groups[tr].tolist())), "n_train_windows": int(len(tr)), "n_test_windows": int(len(te))})
    return pd.concat(frames, ignore_index=True), info


def _pred_frame(df: pd.DataFrame, proba: np.ndarray, model: str, split: str) -> pd.DataFrame:
    out = df[["subject", "window_start_s", "label"]].rename(columns={"label": "y_true"}).reset_index(drop=True)
    out[PROBA_COLS] = proba
    out["model"], out["split"] = model, split
    return out


def per_subject_metrics(pred: pd.DataFrame, threshold, beta: float) -> list[dict]:
    """Per-participant metrics; ``threshold`` is a float or a ``{subject: threshold}`` mapping."""
    rows = []
    for sid, g in pred.groupby("subject"):
        t = threshold[sid] if isinstance(threshold, dict) else threshold
        m = compute_metrics(g["y_true"].to_numpy(), g[PROBA_COLS].to_numpy(), t, beta)
        rows.append({"subject": sid, "n_windows": m["n"], "n_stress": m["per_class"]["Stress"]["support"],
                     "accuracy": m["accuracy"], "stress_recall": m["stress_recall"],
                     "stress_precision": m["stress_precision"], "stress_f1": m["stress_f1"],
                     "stress_fn": m["stress_fn"], "stress_fp": m["stress_fp"]})
    return rows


def _feature_stats(df: pd.DataFrame, names: list[str]) -> dict[str, Any]:
    stats = {}
    for n in names:
        col = df[n]
        stats[n] = {"median": col.median(), "p05": col.quantile(0.05), "p95": col.quantile(0.95),
                    "class_mean": {config.CLASS_NAMES[int(c)]: df.loc[df["label"] == c, n].mean() for c in sorted(df["label"].unique())}}
    return stats


def run_training(df: pd.DataFrame, sensor: str, cfg: TrainConfig,
                 progress: Callable[[str], None] | None = None, *, feature_set: str = "A0",
                 test_subjects: list[str] | None = None, eps: float = EDA_EPS) -> dict[str, Any]:
    """Train and evaluate every candidate model for one sensor pipeline (see module docstring for the phases)."""
    say = progress or (lambda msg: log.info(msg))
    schema_names = feature_names(sensor)                       # the 41/49 existing window features (upload schema)
    for col in ("subject", "label", "window_start_s", *schema_names):
        if col not in df.columns:
            raise ValueError(f"Feature table is missing column '{col}'.")
    df = df.reset_index(drop=True)
    if feature_set != "A0":
        if sensor != "wrist":
            raise ValueError("Feature sets other than A0 are defined for the wrist pipeline only.")
        if feature_set == "A_time":
            raise ValueError("A_time is a control used by the experiment runner, not a trainable app model.")
        arm = build_feature_set(df, feature_set, eps)          # row-wise, label-independent (see feature_sets.py)
        df = pd.concat([df.drop(columns=[c for c in arm.columns if c in df.columns]), arm], axis=1)
        all_names = list(arm.columns)
    else:
        all_names = list(schema_names)
    groups_all = df["subject"].to_numpy(dtype=str)
    subjects = sorted(set(groups_all), key=lambda s: (len(s), s))
    if set(df["label"].astype(int)) != set(range(config.N_CLASSES)):
        raise ValueError(f"All {config.N_CLASSES} classes must be present; found {sorted(set(df['label']))}.")

    # ---------------------------------------------------------------- phase 0
    if test_subjects is None:
        test_subjects = select_test_subjects(subjects, cfg.n_test_subjects, cfg.seed)
    else:
        test_subjects = sorted(test_subjects, key=lambda x: (len(x), x))
        unknown = set(test_subjects) - set(subjects)
        if unknown or len(subjects) - len(test_subjects) < 3:
            raise ValueError(f"Explicit test participants {sorted(unknown) or test_subjects} are not usable (need >= 3 development participants).")
    is_test = np.isin(groups_all, test_subjects)
    dev_subjects = [s for s in subjects if s not in test_subjects]
    assert_no_leakage(groups_all, np.where(~is_test)[0], np.where(is_test)[0])
    dfd = df[~is_test].reset_index(drop=True)          # development data: everything below uses ONLY this
    miss = missing_classes(dfd["label"].to_numpy(dtype=int))
    if miss:
        raise ValueError(f"Development participants have no windows of class(es) {[config.CLASS_NAMES[c] for c in miss]}.")
    inactive = find_inactive_features(dfd, all_names)
    names = [n for n in all_names if n not in inactive]
    if not names:
        raise ValueError("No informative features remain after removing all-NaN/constant features.")
    if inactive:
        log.warning("[%s] %d feature(s) excluded from the models (development data): %s", sensor, len(inactive), inactive)
    Xd = dfd[names].to_numpy(dtype=float)
    yd = dfd["label"].to_numpy(dtype=int)
    gd = dfd["subject"].to_numpy(dtype=str)
    say(f"[{sensor}] {len(df)} windows | development participants {dev_subjects} | held-out participants {test_subjects} (not accessed until final evaluation)")

    specs = resolve_models(cfg.models)
    if cfg.use_smote and any(s.needs_groups for s in specs):
        raise ValueError("--smote cannot be combined with the SVM (group-aware calibration). Remove 'svm' from --models or drop --smote.")
    warn: list[str] = []
    results: dict[str, Any] = {}
    models: dict[str, Any] = {}
    fold_records: dict[str, list] = {}
    oof_frames, loso_frames, sweeps = [], [], []

    # ---------------------------------------------------------------- phase 1 (development only)
    for spec in specs:
        t0 = time.time()
        say(f"[{sensor}] {spec.display}: nested participant-grouped CV on development participants ...")
        oof, chosen, records = nested_oof(spec, Xd, yd, gd, cfg, warn)
        sweep = sweep_thresholds(yd, oof, cfg.threshold_grid, cfg.beta, cfg.min_stress_precision)
        thr, thr_info = select_threshold(sweep, cfg.min_stress_precision)
        dev_thr, dev_arg = compute_metrics(yd, oof, thr, cfg.beta), compute_metrics(yd, oof, None, cfg.beta)
        params, tuning, _ = tune_params(spec, Xd, yd, gd, cfg, cfg.seed, "final tuning", warn)
        models[spec.key] = _fit(spec, params, Xd, yd, cfg, gd)
        fold_records[spec.key] = records
        res: dict[str, Any] = {
            "display": spec.display, "params": params, "outer_fold_params": chosen, "tuning_table": tuning,
            "threshold": thr, "threshold_info": thr_info, "dev_oof_at_threshold": dev_thr, "dev_oof_argmax": dev_arg,
            "selection_score_dev": selection_score(dev_thr, cfg.min_stress_precision)}
        if spec.needs_groups:
            cal = models[spec.key].named_steps["model"].calibration_splits_
            res["calibration"] = {"method": "participant-grouped cross-fitted sigmoid (multinomial logistic on out-of-fold SVM scores)",
                                  "n_calibration_folds": len(cal),
                                  "calibration_folds_disjoint_by_participant": all(not set(a) & set(b) for a, b in cal)}
        oof_frames.append(_pred_frame(dfd, oof, spec.key, "dev_oof"))
        sweeps.append(sweep.assign(model=spec.key))
        if cfg.run_loso:
            say(f"[{sensor}] {spec.display}: nested LOSO over {len(dev_subjects)} development participants ...")
            loso, linfo = loso_nested(spec, Xd, yd, gd, dfd, cfg, warn)
            thr_by_subject = {r["subject"]: r["threshold"] for r in linfo}
            loso_frames.append(loso)
            res["loso_overall"] = compute_metrics(loso["y_true"], loso[PROBA_COLS].to_numpy(), loso["threshold"].to_numpy(), cfg.beta)
            res["loso_per_subject"] = per_subject_metrics(loso, thr_by_subject, cfg.beta)
            res["loso_fold_info"] = linfo
        res["train_seconds"] = round(time.time() - t0, 1)
        results[spec.key] = res
        say(f"[{sensor}] {spec.display}: development out-of-fold stress recall={dev_thr['stress_recall']:.3f} "
            f"precision={dev_thr['stress_precision']:.3f} (threshold {thr:.2f}, {res['train_seconds']}s)")

    # ---------------------------------------------------------------- phase 2: selection (development only)
    best_key = max(results, key=lambda k: (results[k]["selection_score_dev"], results[k]["dev_oof_at_threshold"]["macro_f1"]))
    best_spec, best_thr = next(s for s in specs if s.key == best_key), results[best_key]["threshold"]
    say(f"[{sensor}] selected model (development validation only): {results[best_key]['display']}")

    # ---------------------------------------------------------------- phase 3: explainability on development folds
    importance: dict[str, pd.DataFrame] = {}
    if "rf" in models:
        importance["rf"] = explain.rf_importance(models["rf"], names)      # impurity on development training data only
    importance["permutation"] = explain.permutation_table_folds(fold_records[best_key], Xd, yd, names, best_thr, cfg.beta,
                                                                cfg.permutation_repeats, cfg.seed)
    shap_out = explain.shap_global_folds(fold_records[best_key], best_spec.kind, Xd, names, cfg.shap_max_samples, cfg.seed)
    rng = np.random.RandomState(cfg.seed)
    bg_rows = Xd[rng.choice(len(Xd), min(25, len(Xd)), replace=False)]
    background_t = models[best_key][:-1].transform(bg_rows)

    # ---------------------------------------------------------------- phase 4: FIRST access to held-out participants
    dft = df[is_test].reset_index(drop=True)
    Xt, yt = dft[names].to_numpy(dtype=float), dft["label"].to_numpy(dtype=int)
    test_frames = []
    for spec in specs:
        res = results[spec.key]
        p = proba_full(models[spec.key], Xt)
        res["test_at_threshold"] = compute_metrics(yt, p, res["threshold"], cfg.beta)
        res["test_argmax"] = compute_metrics(yt, p, None, cfg.beta)
        test_frames.append(_pred_frame(dft, p, spec.key, "test"))
        res["test_per_subject"] = per_subject_metrics(test_frames[-1], res["threshold"], cfg.beta)
        t = res["test_at_threshold"]
        say(f"[{sensor}] FINAL held-out {spec.display}: stress recall={t['stress_recall']:.3f} precision={t['stress_precision']:.3f} (threshold {res['threshold']:.2f})")

    class_counts = lambda arr: {config.CLASS_NAMES[i]: int((arr == i).sum()) for i in range(config.N_CLASSES)}  # noqa: E731
    split = {"test_subjects": test_subjects, "development_subjects": dev_subjects,
             "n_subjects_total": len(subjects), "n_subjects_development": len(dev_subjects), "n_subjects_test": len(test_subjects),
             "n_windows_development": int((~is_test).sum()), "n_windows_test": int(is_test.sum()),
             "outer_folds": cfg.outer_folds, "inner_folds": cfg.inner_folds,
             "class_counts_all": class_counts(df["label"].to_numpy(dtype=int)), "class_counts_development": class_counts(yd),
             "class_counts_test": class_counts(yt), "windows_per_subject": {s: int((groups_all == s).sum()) for s in subjects}}
    protocol = {
        "held_out_first_accessed": "phase 4 (final evaluation), after model, threshold and explainability were fixed",
        "feature_activity_determined_on": "development participants only",
        "hyperparameter_tuning": "participant-grouped inner CV on development participants",
        "threshold_selection": "development nested out-of-fold predictions",
        "model_selection": "development nested out-of-fold predictions",
        "explainability": "development out-of-fold held-out folds (permutation importance, SHAP); RF impurity importance from development training data",
        "loso": ("leave-one-subject-out over DEVELOPMENT participants; hyper-parameters and threshold re-selected inside every LOSO training fold"
                 if cfg.run_loso else "skipped"),
        "svm_calibration": "participant-grouped cross-fitted sigmoid calibration",
        "feature_set": feature_set, "feature_construction": "row-wise from the same window's existing features; no labels, no other rows",
        "fold_local_selector": (f"constant/all-NaN + |Spearman| >= {cfg.redundancy_threshold} first-listed-wins, fitted on each training fold"
                                if cfg.redundancy_threshold is not None else "off"),
        "synchronization": config.SYNCHRONIZATION_NOTE}
    quality = {"inactive_features": inactive, "active_features": names,
               "nan_fraction_development": {n: float(dfd[n].isna().mean()) for n in all_names}}
    return {"sensor": sensor, "feature_names": schema_names, "feature_set": feature_set, "eps": eps, "arm_features": all_names,
            "active_features": names, "feature_quality": quality, "split": split,
            "protocol": protocol, "fold_warnings": warn, "results": results, "models": models, "best_model": best_key,
            "best_threshold": best_thr, "importance": importance, "shap": shap_out, "shap_background": background_t,
            "oof": pd.concat(oof_frames, ignore_index=True), "test": pd.concat(test_frames, ignore_index=True),
            "loso": pd.concat(loso_frames, ignore_index=True) if loso_frames else None,
            "sweeps": pd.concat(sweeps, ignore_index=True), "feature_stats": _feature_stats(dfd, names)}
