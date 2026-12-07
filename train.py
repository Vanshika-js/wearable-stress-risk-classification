#!/usr/bin/env python
"""Train and evaluate the stress-risk models on a LOCAL copy of WESAD.

Usage::

    python train.py --data-path "D:/datasets/WESAD"
    python train.py --data-path /data/WESAD --sensors wrist --models logreg rf xgboost
    python train.py --synthetic --fast            # interface/testing only, NOT real results

Outputs go to ``models/real/<sensor>/`` (``models/synthetic/<sensor>/`` for ``--synthetic``) and
processed feature tables to ``data/processed/<source>/``. The Streamlit app reads them from there.
Training is deliberately independent of the app: nothing is trained when the app starts.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

import config
from config import PreprocessConfig, TrainConfig
from src.data.synthetic import SYNTHETIC_NOTICE, make_synthetic_subject
from src.data.wesad_loader import WesadDataError, discover_subjects, load_subject, validate_subject
from src.features.definitions import FEATURES, feature_names, schema_hash
from src.features.diagnostics import ExtractionDiagnostics, assert_extraction_health
from src.features.extractor import validate_features
from src.experiments.protocol import FreezeError, guard_test_access
from src.features.feature_sets import EDA_EPS, arm_definitions
from src.models.artifacts import ArtifactStore
from src.models.trainer import run_training
from src.preprocessing.pipeline import process_subject
from src.utils.io_utils import library_versions, save_json
from src.utils.logging_utils import get_logger, setup_logging

log = get_logger("train")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-path", type=str, help="Folder containing the WESAD participant folders (S2, S3, ...).")
    p.add_argument("--synthetic", action="store_true", help="Use SYNTHETIC demo data (interface testing only).")
    p.add_argument("--n-synthetic", type=int, default=8, help="Number of synthetic participants.")
    p.add_argument("--sensors", nargs="+", default=list(config.SENSORS), choices=list(config.SENSORS))
    p.add_argument("--subjects", nargs="+", help="Restrict to these participants, e.g. S2 S3 S4.")
    p.add_argument("--models", nargs="+", default=list(TrainConfig().models))
    p.add_argument("--window", type=float, default=60.0, help="Window length in seconds.")
    p.add_argument("--step", type=float, default=30.0, help="Window step in seconds (60 s window + 30 s step = 30 s overlap).")
    p.add_argument("--purity", type=float, default=0.80, help="Minimum label purity of a window.")
    p.add_argument("--n-test-subjects", type=int, default=3)
    p.add_argument("--outer-folds", type=int, default=4)
    p.add_argument("--inner-folds", type=int, default=3)
    p.add_argument("--beta", type=float, default=2.0, help="F-beta for stress (2 = recall weighted twice as precision).")
    p.add_argument("--min-precision", type=float, default=0.60, help="Stress-precision floor used in selection.")
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--fast", action="store_true", help="Small grids / few trees (smoke tests).")
    p.add_argument("--smote", action="store_true", help="Use SMOTE inside training folds (needs imbalanced-learn).")
    p.add_argument("--no-loso", action="store_true", help="Skip the leave-one-subject-out analysis.")
    p.add_argument("--reuse-features", action="store_true", help="Reuse cached feature tables (only if produced with identical settings).")
    p.add_argument("--feature-set", default="A0", choices=["A0", "A0r", "A1"], help="wrist feature set (A0 = existing features, the default).")
    p.add_argument("--artifact-tag", default=None, help="save artifacts under models/<source>/<sensor>__<tag> (required for non-A0 feature sets; never overwrites).")
    p.add_argument("--test-subjects", nargs="+", default=None, help="explicit held-out participants (e.g. S9 S14 S16, only after a freeze).")
    p.add_argument("--redundancy-threshold", type=float, default=None, help="fold-local |Spearman| redundancy filter, e.g. 0.95 (off by default).")
    p.add_argument("--freeze-file", default=None, help="FREEZE.json that authorises reading the final-test participants.")
    p.add_argument("--max-extraction-failure-rate", type=float, default=0.05,
                   help="Abort if a feature extractor raises on more than this share of windows (default 5 %%).")
    return p


def extract_dataset(records, sensors: list[str], pcfg: PreprocessConfig, source_name: str, max_failure_rate: float = 0.05):
    """Validate + preprocess + extract features for every participant. ``records`` yields SubjectRecord."""
    frames: dict[str, list[pd.DataFrame]] = {s: [] for s in sensors}
    diags = {s: ExtractionDiagnostics() for s in sensors}
    reports: dict[str, Any] = {"preprocess": pcfg.to_dict(), "data_source": source_name, "subjects": {}}
    for rec in records:
        val = validate_subject(rec, tuple(sensors))
        for w in val["warnings"]:
            log.warning("%s: %s", rec.subject_id, w)
        if not val["ok"]:
            log.error("%s skipped - validation errors: %s", rec.subject_id, val["errors"])
            reports["subjects"][rec.subject_id] = {"validation": val, "skipped": True}
            continue
        entry: dict[str, Any] = {"validation": val}
        for sensor in sensors:
            t0 = time.time()
            feats, _, rep, _ = process_subject(rec.signals(sensor), rec.labels, sensor, pcfg, rec.subject_id)
            frames[sensor].append(feats)
            diags[sensor].merge(ExtractionDiagnostics.from_dict(rep["extraction_diagnostics"]))
            entry[sensor] = rep
            log.info("%s %s: %d/%d windows kept %s (%.1fs)", rec.subject_id, sensor, rep["n_windows_kept"],
                     rep["n_windows_total"], rep["discarded"], time.time() - t0)
        reports["subjects"][rec.subject_id] = entry
        del rec
        gc.collect()
    reports["extraction_diagnostics"] = {s: d.to_dict() for s, d in diags.items()}
    for s in sensors:
        if sum(diags[s].failures.values()):
            log.warning("[%s] feature-extraction failures: %s", s, diags[s].to_dict()["failures"])
        assert_extraction_health(diags[s], max_failure_rate, context=f"({s} pipeline) ")
    out = {}
    for s in sensors:
        if not frames[s]:
            raise RuntimeError(f"No valid participants could be processed for the {s} pipeline.")
        out[s] = pd.concat(frames[s], ignore_index=True)
    return out, reports


def _records(args) -> Any:
    if args.synthetic:
        log.warning(SYNTHETIC_NOTICE)
        for i in range(args.n_synthetic):
            yield make_synthetic_subject(f"S{i + 2}", seed=i)
        return
    paths = discover_subjects(args.data_path)
    if args.subjects:
        wanted = {s.upper() for s in args.subjects}
        paths = {k: v for k, v in paths.items() if k in wanted}
        if not paths:
            raise WesadDataError(f"None of the requested participants {sorted(wanted)} were found.")
    guard_test_access(set(paths), args.freeze_file, "train.py")       # final-test participants: only after a valid freeze
    log.info("Found %d participant file(s): %s", len(paths), ", ".join(paths))
    for sid, path in paths.items():
        log.info("Loading %s (%s) ...", sid, path)
        yield load_subject(path, tuple(args.sensors))


def save_artifacts(out: dict[str, Any], source: str, pcfg: PreprocessConfig, tcfg: TrainConfig, n_subjects: int,
                   root: Path | None = None, variant: str | None = None) -> ArtifactStore:
    sensor = out["sensor"]
    store = ArtifactStore(source, sensor, root, variant)
    if variant is not None and (store.dir / "metadata.json").exists():
        raise RuntimeError(f"{store.dir} already holds a trained model; refusing to overwrite (choose another --artifact-tag).")
    for key, pipe in out["models"].items():
        store.save_model(key, pipe)
    store.save_csv("oof_predictions.csv", out["oof"])
    store.save_csv("test_predictions.csv", out["test"])
    if out["loso"] is not None:
        store.save_csv("loso_predictions.csv", out["loso"])
    store.save_csv("threshold_sweeps.csv", out["sweeps"])
    for name, tab in out["importance"].items():
        store.save_csv(f"importance_{name}.csv", tab)
    shap_ok = out["shap"] is not None
    if shap_ok:
        summary, values, x_disp = out["shap"]
        store.save_csv("importance_shap.csv", summary)
        store.save_npz("shap_values.npz", values=values, X=x_disp, background=out["shap_background"],
                       feature_names=pd.Series(out["active_features"]).to_numpy(dtype=str))
    results = {k: v for k, v in out["results"].items()}
    store.save_json("results.json", {"sensor": sensor, "best_model": out["best_model"], "models": results, "split": out["split"],
                                     "protocol": out["protocol"], "fold_warnings": out["fold_warnings"]})
    meta = {
        "project": config.PROJECT_TITLE, "sih_problem_id": config.SIH_PROBLEM_ID,
        "data_source": "synthetic" if source == "synthetic" else "wesad",
        "synthetic_notice": SYNTHETIC_NOTICE if source == "synthetic" else None,
        "sensor": sensor, "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": tcfg.seed, "preprocess": pcfg.to_dict(), "train_config": tcfg.to_dict(),
        "classes": list(config.CLASS_NAMES), "label_map": {str(k): v for k, v in config.LABEL_MAP.items()},
        "stress_index": config.STRESS_INDEX, "feature_names": out["feature_names"], "active_features": out["active_features"],
        "feature_set": out.get("feature_set", "A0"), "eps": out.get("eps", EDA_EPS), "arm_features": out.get("arm_features", out["feature_names"]),
        "model_feature_definitions": arm_definitions(out.get("feature_set", "A0")) if sensor == "wrist" else None,
        "variant": variant, "redundancy_threshold": tcfg.redundancy_threshold,
        "feature_quality": out["feature_quality"], "feature_schema_hash": schema_hash(sensor),
        "protocol": out["protocol"], "fold_warnings": out["fold_warnings"], "synchronization_note": config.SYNCHRONIZATION_NOTE,
        "feature_definitions": [{"name": f.name, "signal": f.signal, "description": f.description} for f in FEATURES[sensor]],
        "best_model": out["best_model"],
        "models": {k: {"display": v["display"], "params": v["params"], "threshold": v["threshold"]} for k, v in out["results"].items()},
        "decision_rule": "Stress if P(stress) >= threshold, otherwise the more probable non-stress class.",
        "risk_defaults": {"elevated": config.DEFAULT_RISK_ELEVATED, "high": config.DEFAULT_RISK_HIGH},
        "split": out["split"], "feature_stats": out["feature_stats"], "n_subjects": n_subjects,
        "shap_available": shap_ok, "versions": library_versions(),
    }
    store.save_json("metadata.json", meta)
    return store


def _check_cache(csv_path: Path, sensor: str, pcfg: PreprocessConfig, source: str) -> None:
    """Refuse to reuse cached features produced with other window settings / feature definitions."""
    meta_path = csv_path.with_suffix(".meta.json")
    if not meta_path.exists():
        raise RuntimeError(f"{csv_path.name}: no settings record ({meta_path.name}); rerun without --reuse-features.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("preprocess") != pcfg.to_dict() or meta.get("schema_hash") != schema_hash(sensor) or meta.get("data_source") != source:
        raise RuntimeError(f"{csv_path.name} was produced with different preprocessing settings or feature definitions "
                           f"(cached {meta.get('preprocess')}, requested {pcfg.to_dict()}). Rerun without --reuse-features.")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(log_file="train.log")
    if not args.synthetic and not args.data_path:
        log.error("Provide --data-path PATH_TO_WESAD (or --synthetic for interface testing).")
        return 2
    source = "synthetic" if args.synthetic else "real"
    tag = args.artifact_tag
    if args.feature_set != "A0" and not tag:
        log.error("--artifact-tag is required with --feature-set %s (so pilot artifacts are never overwritten).", args.feature_set)
        return 2
    if args.feature_set != "A0" and args.sensors != ["wrist"]:
        log.error("Feature sets other than A0 are wrist-only: use --sensors wrist.")
        return 2
    suffix = f"__{tag}" if tag else ""
    if tag:
        for sensor_ in args.sensors:
            if (config.artifact_root(source) / f"{sensor_}__{tag}" / "metadata.json").exists():
                log.error("Artifacts for tag '%s' already exist; refusing to overwrite. Choose another --artifact-tag.", tag)
                return 2
    pcfg = PreprocessConfig(window_s=args.window, step_s=args.step, min_label_purity=args.purity)
    tcfg = TrainConfig(seed=args.seed, n_test_subjects=args.n_test_subjects, outer_folds=args.outer_folds,
                       inner_folds=args.inner_folds, beta=args.beta, min_stress_precision=args.min_precision,
                       models=tuple(args.models), fast=args.fast, use_smote=args.smote, run_loso=not args.no_loso,
                       n_jobs=args.n_jobs, redundancy_threshold=args.redundancy_threshold)
    pdir = config.processed_dir(source)
    pdir.mkdir(parents=True, exist_ok=True)
    try:
        cached = {s: pdir / f"features_{s}{suffix}.csv" for s in args.sensors}
        if args.reuse_features and all(p.exists() for p in cached.values()):
            for s_, p_ in cached.items():
                _check_cache(p_, s_, pcfg, source)
            log.info("Reusing cached feature tables from %s", pdir)
            tables, reports = {s: pd.read_csv(p) for s, p in cached.items()}, None
        else:
            tables, reports = extract_dataset(_records(args), args.sensors, pcfg, source, args.max_extraction_failure_rate)
        for sensor, tab in tables.items():
            tab, vrep = validate_features(tab, sensor)
            tab.to_csv(pdir / f"features_{sensor}{suffix}.csv", index=False)
            if reports is not None:   # freshly extracted: record the settings so --reuse-features can verify them
                save_json({"preprocess": pcfg.to_dict(), "schema_hash": schema_hash(sensor), "data_source": source,
                           "subjects": sorted(tab["subject"].unique().tolist())}, pdir / f"features_{sensor}{suffix}.meta.json")
            if reports is not None:
                reports.setdefault("feature_validation", {})[sensor] = vrep
            log.info("%s features: %d windows x %d features -> %s", sensor, len(tab), len(feature_names(sensor)), pdir / f"features_{sensor}{suffix}.csv")
            if vrep["all_nan_features"]:
                log.warning("%s: features that are entirely NaN: %s", sensor, vrep["all_nan_features"])
            tables[sensor] = tab
        if reports is not None:
            save_json(reports, pdir / f"extraction_report{suffix}.json")
        for sensor, tab in tables.items():
            out = run_training(tab, sensor, tcfg, feature_set=args.feature_set, test_subjects=args.test_subjects)
            store = save_artifacts(out, source, pcfg, tcfg, tab["subject"].nunique(), variant=tag)
            best = out["results"][out["best_model"]]
            log.info("=== %s | best: %s | held-out test stress recall %.3f, precision %.3f, F1 %.3f (threshold %.2f) ===",
                     sensor, best["display"], best["test_at_threshold"]["stress_recall"],
                     best["test_at_threshold"]["stress_precision"], best["test_at_threshold"]["stress_f1"], out["best_threshold"])
            log.info("Artifacts saved to %s", store.dir)
    except (WesadDataError, ValueError, RuntimeError, FreezeError) as exc:
        log.error("Training aborted: %s", exc)
        return 1
    log.info("Done. Launch the app with:  streamlit run app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
