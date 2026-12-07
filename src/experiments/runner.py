"""Reduced development experiment: A0 / A0r / A1 (+ A_time control) with identical participants, windows and folds.

Commands (see run_experiments.py)
  extract-dev  features for the 12 DEVELOPMENT participants only (final-test files are never opened)
  compare      nested leave-one-participant-out for every arm/model, per-participant metrics, contrasts C1-C3
  freeze       record the chosen arm (A1 only if contrast C1 qualified, else A0) together with hashes
  final        after a valid freeze only: read S9/S14/S16 once, train on the 12 development participants, evaluate on the 3

Everything is written into experiments/<name>/ or into new variant folders; existing pilot artifacts are never overwritten.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

import config
from config import PreprocessConfig, TrainConfig
from src.data.wesad_loader import WesadDataError, discover_subjects, load_subject
from src.evaluation.metrics import compute_metrics
from src.experiments import protocol as P
from src.features.extractor import validate_features
from src.features.feature_sets import EDA_EPS, build_feature_set
from src.models.registry import SPECS
from src.models.trainer import PROBA_COLS, loso_nested, run_training
from src.utils.io_utils import save_json
from src.utils.logging_utils import get_logger

log = get_logger(__name__)
ARMS = ("A0", "A0r", "A1", "A_time")
ARM_MODELS = {"A0": ("logreg", "rf"), "A0r": ("logreg", "rf"), "A1": ("logreg", "rf"), "A_time": ("logreg",)}
PRIMARY_MODEL, REDUNDANCY = "logreg", 0.95
CONTRASTS = [("C1", "A1", "A0"), ("C2", "A0r", "A0"), ("C3", "A1", "A0r")]       # (id, candidate, reference); C1 is primary
CRITERIA = {"min_median_f2_gain": 0.05, "min_fraction_not_worse": 2 / 3, "max_worst_recall_drop": 0.05,
            "max_pooled_auc_drop": 0.02, "min_auc_margin_over_time": 0.05}
_NAME = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


# ------------------------------------------------------------------------------------------ paths and safe writing
def experiment_dir(root: Path, name: str, must_exist: bool) -> Path:
    if not _NAME.match(name):
        raise ValueError("Experiment name must be 1-40 characters of letters, digits, '-' or '_'.")
    d = (Path(root) / "experiments" / name).resolve()
    if must_exist and not d.is_dir():
        raise FileNotFoundError(f"Experiment folder {d} does not exist; run the earlier step first.")
    if not must_exist and d.exists() and any(d.iterdir()):
        raise FileExistsError(f"{d} already exists and is not empty; refusing to overwrite. Choose a new --exp name.")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _write_new(path: Path, text: str) -> None:
    with open(path, "x", encoding="utf-8") as fh:               # exclusive creation: an existing file is never overwritten
        fh.write(text)


def _csv_new(path: Path, df: pd.DataFrame) -> None:
    if path.exists():
        raise FileExistsError(f"{path} already exists; refusing to overwrite.")
    df.to_csv(path, index=False)


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_fingerprint() -> str:
    """Hash of the source files that define the experiment; recorded at freeze and re-checked before the final evaluation."""
    h = hashlib.sha256()
    for rel in ("src/features/feature_sets.py", "src/features/signal_features.py", "src/preprocessing/pipeline.py", "src/models/trainer.py",
                "src/models/registry.py", "src/evaluation/metrics.py", "src/experiments/runner.py", "src/experiments/protocol.py"):
        h.update(rel.encode()); h.update((config.ROOT / rel).read_bytes())
    return h.hexdigest()


# ------------------------------------------------------------------------------------------ extraction
def _extract(paths: dict[str, Path], pcfg: PreprocessConfig, max_failure: float):
    import train as _train                                       # project-root script; reuses the validated extraction code
    opened: list[str] = []

    def records():
        for sid, path in paths.items():
            log.info("Loading %s ...", sid)
            opened.append(str(path))
            yield load_subject(path, ("wrist",))

    tables, reports = _train.extract_dataset(records(), ["wrist"], pcfg, "real", max_failure)
    tab, vrep = validate_features(tables["wrist"], "wrist")
    reports.setdefault("feature_validation", {})["wrist"] = vrep
    return tab, reports, opened


def extract_dev(root: Path, name: str, wesad: str, subjects: list[str] | None = None, max_failure: float = 0.05) -> Path:
    proto = P.load_protocol(required=True)
    dev, test = list(proto["development_subjects"]), set(proto["test_subjects"])
    if subjects:
        bad = set(subjects) - set(dev)
        if bad:
            raise ValueError(f"{sorted(bad)} are not development participants; refusing.")
        dev = [s for s in dev if s in subjects]
    found = discover_subjects(wesad)                             # lists names only; nothing is read yet
    paths = {s: p for s, p in found.items() if s in dev}         # final-test participants are dropped here
    assert not (set(paths) & test)
    missing = [s for s in dev if s not in paths]
    if missing:
        raise WesadDataError(f"Development participants not found under {wesad}: {missing}")
    d = experiment_dir(root, name, must_exist=False)
    pcfg = PreprocessConfig()
    tab, reports, opened = _extract(paths, pcfg, max_failure)
    _csv_new(d / "features_dev_wrist.csv", tab)
    _write_new(d / "dev_extraction_report.json", json.dumps(reports, indent=2, default=str))
    _write_new(d / "extraction_manifest.json", json.dumps({
        "protocol_sha256": proto["sha256"], "development_processed": sorted(set(tab["subject"])), "files_opened": opened,
        "final_test_participants_excluded_not_opened": sorted(test), "preprocess": pcfg.to_dict(), "n_windows": int(len(tab)),
        "created": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))
    return d


# ------------------------------------------------------------------------------------------ metrics and decision rule
def per_participant_table(frame: pd.DataFrame, beta: float) -> pd.DataFrame:
    rows = []
    for sid, g in frame.groupby("subject"):
        m = compute_metrics(g["y_true"].to_numpy(), g[PROBA_COLS].to_numpy(), g["threshold"].to_numpy(), beta)
        rows.append({"subject": sid, "n_windows": m["n"], "n_stress": m["per_class"]["Stress"]["support"], "threshold": float(g["threshold"].iloc[0]),
                     "stress_precision": m["stress_precision"], "stress_recall": m["stress_recall"], "stress_f1": m["stress_f1"],
                     "stress_f2": m["stress_fbeta"], "macro_f1": m["macro_f1"], "accuracy": m["accuracy"], "stress_roc_auc": m["stress_roc_auc"],
                     "stress_fn": m["stress_fn"], "stress_fp": m["stress_fp"]})
    return pd.DataFrame(rows).sort_values("subject", key=lambda c: c.map(lambda x: (len(x), x))).reset_index(drop=True)   # S2, S3, ... S17


def _pooled_auc(frame: pd.DataFrame) -> float:
    y = (frame["y_true"] == config.STRESS_INDEX).to_numpy()
    return float(roc_auc_score(y, frame["p_stress"])) if 0 < y.sum() < len(y) else float("nan")


def bootstrap_participants(a: pd.DataFrame, b: pd.DataFrame, fa: pd.DataFrame, fb: pd.DataFrame, n: int = 2000, seed: int = config.SEED) -> dict:
    """Participant-level bootstrap (resample participants with replacement) of the median F2 gain and the pooled AUC gain."""
    rng = np.random.RandomState(seed)
    subs = a["subject"].to_numpy()
    d = (a.set_index("subject")["stress_f2"] - b.set_index("subject")["stress_f2"]).loc[subs].to_numpy()
    ga, gb = {s: g for s, g in fa.groupby("subject")}, {s: g for s, g in fb.groupby("subject")}
    med, auc = [], []
    for _ in range(n):
        pick = rng.choice(len(subs), len(subs), replace=True)
        med.append(float(np.median(d[pick])))
        try:
            xa, xb = pd.concat([ga[subs[i]] for i in pick]), pd.concat([gb[subs[i]] for i in pick])
            auc.append(_pooled_auc(xa) - _pooled_auc(xb))
        except ValueError:
            continue
    ci = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] if len(v) else [float("nan")] * 2  # noqa: E731
    return {"median_f2_gain_ci95": ci(med), "pooled_auc_gain_ci95": ci(auc), "n_resamples": n}


def evaluate_contrast(cand: pd.DataFrame, ref: pd.DataFrame, auc_cand: float, auc_ref: float, auc_time: float | None,
                      rf: dict | None = None) -> dict[str, Any]:
    """Decision criteria R1-R6 for one contrast; ``cand``/``ref`` are per-participant tables of the primary model."""
    c, r = cand.set_index("subject"), ref.set_index("subject")
    if list(c.index) != list(r.index):
        raise ValueError("Per-participant tables are not aligned (different participants).")
    diff = (c["stress_f2"] - r["stress_f2"]).to_numpy()
    n = len(diff)
    k = CRITERIA
    out: dict[str, Any] = {
        "median_f2_gain": float(np.median(diff)), "n_not_worse": int((diff >= 0).sum()), "n_participants": n,
        "worst_recall_candidate": float(c["stress_recall"].min()), "worst_recall_reference": float(r["stress_recall"].min()),
        "pooled_auc_candidate": auc_cand, "pooled_auc_reference": auc_ref, "pooled_auc_time_control": auc_time,
        "per_participant_f2_gain": {s: float(v) for s, v in zip(c.index, diff)}}
    out["R1_median_f2_gain>=0.05"] = bool(out["median_f2_gain"] >= k["min_median_f2_gain"])
    out["R2_>=2/3_participants_not_worse"] = bool(out["n_not_worse"] >= int(np.ceil(k["min_fraction_not_worse"] * n)))
    out["R3_worst_recall_not_lower_by>0.05"] = bool(out["worst_recall_candidate"] >= out["worst_recall_reference"] - k["max_worst_recall_drop"])
    out["R4_pooled_auc_not_lower_by>0.02"] = bool(np.isfinite(auc_cand) and auc_cand >= auc_ref - k["max_pooled_auc_drop"])
    out["R5_rf_same_direction"] = None if rf is None else bool(rf["median_f2_gain"] > 0)
    out["R6_auc_exceeds_time_control_by>=0.05"] = None if auc_time is None else bool(auc_cand >= auc_time + k["min_auc_margin_over_time"])
    req = [out["R1_median_f2_gain>=0.05"], out["R2_>=2/3_participants_not_worse"], out["R3_worst_recall_not_lower_by>0.05"], out["R4_pooled_auc_not_lower_by>0.02"]]
    req += [v for v in (out["R5_rf_same_direction"], out["R6_auc_exceeds_time_control_by>=0.05"]) if v is not None]
    out["qualifies"] = bool(all(req))
    try:
        d = diff[diff != 0]
        out["wilcoxon_p"] = float(wilcoxon(d).pvalue) if len(d) >= 5 else float("nan")
    except ValueError:
        out["wilcoxon_p"] = float("nan")
    return out


def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(((k, v) for k, v in pvals.items() if np.isfinite(v)), key=lambda kv: kv[1])
    adj, running, m = {}, 0.0, len(items)
    for i, (k, v) in enumerate(items):
        running = max(running, min(1.0, (m - i) * v)); adj[k] = running
    return {k: adj.get(k, float("nan")) for k in pvals}


# ------------------------------------------------------------------------------------------ comparison
def compare(root: Path, name: str, fast: bool = False, models: tuple[str, ...] | None = None, bootstrap: int = 2000) -> dict:
    d = experiment_dir(root, name, must_exist=True)
    proto = P.load_protocol(required=True)
    for out_name in ("comparison_results.json", "comparison_report.md"):
        if (d / out_name).exists():
            raise FileExistsError(f"{d / out_name} exists; refusing to overwrite (use a new experiment name).")
    df = pd.read_csv(d / "features_dev_wrist.csv")
    subjects = sorted(set(df["subject"]), key=lambda s: (len(s), s))
    if set(subjects) & set(proto["test_subjects"]) or not set(subjects) <= set(proto["development_subjects"]):
        raise P.FreezeError(f"Feature table contains non-development participants {sorted(set(subjects) - set(proto['development_subjects']))}; refusing.")
    df = df.reset_index(drop=True)
    y, groups = df["label"].to_numpy(int), df["subject"].to_numpy(str)
    cfg = TrainConfig(models=tuple(models or ("logreg", "rf")), fast=fast, redundancy_threshold=REDUNDANCY, run_loso=True, n_jobs=1)
    warn: list[str] = []
    frames: dict[tuple[str, str], pd.DataFrame] = {}
    infos: dict[tuple[str, str], list] = {}
    index_ref = None
    for arm in ARMS:
        Xdf = build_feature_set(df, arm, EDA_EPS)
        if index_ref is None:
            index_ref = Xdf.index.to_list()
        elif Xdf.index.to_list() != index_ref:
            raise RuntimeError("Arms use different windows; comparison would be unfair.")
        X = Xdf.to_numpy(dtype=float)
        for model in ARM_MODELS[arm]:
            if model not in cfg.models:
                continue
            log.info("Nested LOSO: arm %s, model %s (%d features, %d windows, %d participants)", arm, model, X.shape[1], len(X), len(subjects))
            frames[(arm, model)], infos[(arm, model)] = loso_nested(SPECS[model], X, y, groups, df, cfg, warn)
    # identical folds for every arm and model: same held-out participant, same training participants, same inner partition
    prints = {k: [i["fold_fingerprint"] for i in v] for k, v in infos.items()}
    first = next(iter(prints.values()))
    if any(v != first for v in prints.values()):
        raise RuntimeError("Fold fingerprints differ between arms/models: comparisons would not use identical splits.")
    per = {k: per_participant_table(f, cfg.beta) for k, f in frames.items()}
    pooled = {k: compute_metrics(f["y_true"], f[PROBA_COLS].to_numpy(), f["threshold"].to_numpy(), cfg.beta) for k, f in frames.items()}
    auc = {k: _pooled_auc(f) for k, f in frames.items()}
    t_auc = auc.get(("A_time", PRIMARY_MODEL))
    contrasts: dict[str, Any] = {}
    for cid, cand, ref in CONTRASTS:
        rf = None
        if (cand, "rf") in per and (ref, "rf") in per:
            rf = {"median_f2_gain": float(np.median(per[(cand, "rf")].set_index("subject")["stress_f2"] - per[(ref, "rf")].set_index("subject")["stress_f2"]))}
        r = evaluate_contrast(per[(cand, PRIMARY_MODEL)], per[(ref, PRIMARY_MODEL)], auc[(cand, PRIMARY_MODEL)], auc[(ref, PRIMARY_MODEL)], t_auc, rf)
        r.update(candidate=cand, reference=ref, primary=cid == "C1")
        r.update(bootstrap_participants(per[(cand, PRIMARY_MODEL)], per[(ref, PRIMARY_MODEL)], frames[(cand, PRIMARY_MODEL)], frames[(ref, PRIMARY_MODEL)], bootstrap))
        contrasts[cid] = r
    adj = holm({c: contrasts[c]["wilcoxon_p"] for c in contrasts})
    for c in contrasts:
        contrasts[c]["wilcoxon_p_holm"] = adj[c]
    candidate = "A1" if contrasts["C1"]["qualifies"] else "A0"
    results = {"protocol_sha256": proto["sha256"], "participants": subjects, "n_windows": int(len(df)), "criteria": CRITERIA,
               "primary_model": PRIMARY_MODEL, "redundancy_threshold": REDUNDANCY, "eps": EDA_EPS, "fast": fast,
               "fold_fingerprints_identical_across_arms": True, "fold_warnings": warn, "recommended_candidate_for_freeze": candidate,
               "contrasts": contrasts, "pooled": {f"{a}|{m}": {k: v for k, v in pm.items() if k != "per_class"} for (a, m), pm in pooled.items()},
               "pooled_stress_roc_auc": {f"{a}|{m}": v for (a, m), v in auc.items()},
               "arm_feature_counts": {a: int(build_feature_set(df.head(2), a).shape[1]) for a in ARMS},
               "fold_assignments": {f"{a}|{m}": [{k: v for k, v in i.items() if k in ("subject", "fold_fingerprint", "train_participants", "threshold", "params")} for i in info]
                                    for (a, m), info in infos.items()}}
    _csv_new(d / "per_participant_metrics.csv", pd.concat([t.assign(arm=a, model=m) for (a, m), t in per.items()], ignore_index=True))
    for (a, m), f in frames.items():
        _csv_new(d / f"loso_predictions_{a}_{m}.csv", f)
    _write_new(d / "comparison_results.json", json.dumps(results, indent=2, default=lambda o: None if (isinstance(o, float) and not np.isfinite(o)) else str(o)))
    _write_new(d / "comparison_report.md", render_comparison(results, per))
    return results


def render_comparison(res: dict, per: dict) -> str:
    t = lambda df: "```\n" + df.to_string(index=False, float_format=lambda v: f"{v:.3f}") + "\n```"  # noqa: E731
    L = ["# Development comparison (nested leave-one-participant-out; development participants only)", "",
         f"Participants ({len(res['participants'])}): {', '.join(res['participants'])}. Windows: {res['n_windows']}. Final-test participants were not read.",
         f"Fold fingerprints identical across all arms and models: {res['fold_fingerprints_identical_across_arms']}. Redundancy filter: |Spearman| >= {res['redundancy_threshold']} (fold-local). eps = {res['eps']} uS.", "",
         "## Contrasts (primary model: Logistic Regression)"]
    for cid, c in res["contrasts"].items():
        L += ["", f"### {cid}: {c['candidate']} vs {c['reference']}" + (" (PRIMARY)" if c["primary"] else ""),
              f"- median per-participant stress F2 gain {c['median_f2_gain']:+.3f} (95 % participant-bootstrap CI {c['median_f2_gain_ci95'][0]:+.3f} .. {c['median_f2_gain_ci95'][1]:+.3f}); "
              f"{c['n_not_worse']}/{c['n_participants']} participants not worse; Wilcoxon p {c['wilcoxon_p']:.3f} (Holm {c['wilcoxon_p_holm']:.3f})",
              f"- worst-participant stress recall {c['worst_recall_candidate']:.3f} vs {c['worst_recall_reference']:.3f}; pooled stress AUC {c['pooled_auc_candidate']:.3f} vs {c['pooled_auc_reference']:.3f} "
              f"(gain CI {c['pooled_auc_gain_ci95'][0]:+.3f} .. {c['pooled_auc_gain_ci95'][1]:+.3f}); A_time control AUC {c['pooled_auc_time_control']}",
              "- criteria: " + ", ".join(f"{k}={v}" for k, v in c.items() if k[:2] in ("R1", "R2", "R3", "R4", "R5", "R6")),
              f"- **qualifies: {c['qualifies']}**"]
    L += ["", f"## Recommended candidate for freeze: **{res['recommended_candidate_for_freeze']}** (A1 only if C1 qualifies; otherwise A0 stays)", "",
          "Models are not ranked on pooled window-level metrics alone; read the per-participant tables below.", ""]
    for (a, m), tab in per.items():
        L += [f"## Per participant: {a} / {m}", t(tab[["subject", "n_windows", "n_stress", "threshold", "stress_precision", "stress_recall", "stress_f1", "stress_f2", "macro_f1", "accuracy", "stress_roc_auc"]]), ""]
    L += ["## Fold-level warnings", *(["- " + w for w in res["fold_warnings"]] or ["- none"]), "",
          "Limits: 12 development participants, overlapping windows, descriptive intervals; A_time is a control, not a contender."]
    return "\n".join(L)


# ------------------------------------------------------------------------------------------ freeze and final
def freeze(root: Path, name: str, arm: str = "auto") -> Path:
    d = experiment_dir(root, name, must_exist=True)
    res_path = d / "comparison_results.json"
    if not res_path.exists():
        raise FileNotFoundError("Run `compare` first.")
    if (d / "FREEZE.json").exists():
        raise FileExistsError("This experiment is already frozen.")
    res = json.loads(res_path.read_text(encoding="utf-8"))
    chosen = res["recommended_candidate_for_freeze"] if arm == "auto" else arm
    if chosen not in ("A0", "A1"):
        raise ValueError("Only A0 or A1 can be frozen as the final candidate (A0r and A_time are controls).")
    proto = P.load_protocol(required=True)
    fz = {"arm": chosen, "model": PRIMARY_MODEL, "models": ["logreg", "rf"], "eps": EDA_EPS, "redundancy_threshold": REDUNDANCY, "protocol_sha256": proto["sha256"],
          "dev_results_sha256": _sha256(res_path), "code_fingerprint": code_fingerprint(), "chosen_by": "recommendation (C1 rule)" if arm == "auto" else "manual",
          "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    _write_new(d / "FREEZE.json", json.dumps(fz, indent=2))
    return d / "FREEZE.json"


def final(root: Path, name: str, wesad: str, fast: bool = False, max_failure: float = 0.05) -> dict:
    """Single final evaluation on S9/S14/S16. Every check happens BEFORE any final-test file is opened."""
    import train as _train
    d = experiment_dir(root, name, must_exist=True)
    fz = P.load_freeze(d / "FREEZE.json")
    if (d / "FINAL.json").exists():
        raise FileExistsError("The final evaluation was already run for this experiment; it must be done only once.")
    if _sha256(d / "comparison_results.json") != fz["dev_results_sha256"]:
        raise P.FreezeError("comparison_results.json changed after the freeze.")
    if code_fingerprint() != fz["code_fingerprint"]:
        raise P.FreezeError("Experiment code changed after the freeze; re-run the development comparison and freeze again.")
    proto = P.load_protocol(required=True)
    tag = f"{fz['arm']}_final"
    models_root = Path(root) / "models" / "real"
    if (models_root / f"wrist__{tag}" / "metadata.json").exists():
        raise FileExistsError(f"{models_root / f'wrist__{tag}'} already exists; refusing to overwrite.")
    found = discover_subjects(wesad)
    paths = {s: found[s] for s in proto["test_subjects"] if s in found}
    if set(paths) != set(proto["test_subjects"]):
        raise WesadDataError(f"Final-test participants missing under {wesad}: {sorted(set(proto['test_subjects']) - set(paths))}")
    P.guard_test_access(set(paths), d / "FREEZE.json", "run_experiments final")   # valid freeze required; first read of test files is below
    pcfg = PreprocessConfig()
    test_tab, reports, opened = _extract(paths, pcfg, max_failure)
    dev_tab = pd.read_csv(d / "features_dev_wrist.csv")
    table = pd.concat([dev_tab, test_tab], ignore_index=True)
    cfg = TrainConfig(models=tuple(fz["models"]), fast=fast, redundancy_threshold=fz["redundancy_threshold"], run_loso=True, n_jobs=1)
    out = run_training(table, "wrist", cfg, feature_set=fz["arm"], test_subjects=list(proto["test_subjects"]), eps=fz["eps"])
    import train as T
    store = T.save_artifacts(out, "real", pcfg, cfg, table["subject"].nunique(), root=models_root, variant=tag)
    pdir = Path(root) / "data" / "processed" / "real"
    pdir.mkdir(parents=True, exist_ok=True)
    feats_path = pdir / f"features_wrist__{tag}.csv"
    _csv_new(feats_path, table)
    _write_new(pdir / f"extraction_report__{tag}.json", json.dumps(reports, indent=2, default=str))
    summary = {m: {k: v["test_at_threshold"][k] for k in ("stress_recall", "stress_precision", "stress_f1", "macro_f1", "accuracy")} for m, v in out["results"].items()}
    res = {"arm": fz["arm"], "artifacts": str(store.dir), "features_table": str(feats_path), "test_participants": proto["test_subjects"],
           "test_files_opened": opened, "held_out_results_at_dev_selected_threshold": summary, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    _write_new(d / "FINAL.json", json.dumps(res, indent=2, default=str))
    return res
