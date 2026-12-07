#!/usr/bin/env python
"""Development-only four-model comparison on wrist + chest fusion features.

Never reads final-test participants or raw WESAD files. Uses nested leave-one-
participant-out evaluation with the project's existing fold-local preprocessing,
grouped tuning, and inner-OOF stress-F2 threshold selection.
"""
from __future__ import annotations
import json, hashlib, time, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

import config
from config import TrainConfig
from src.models.registry import SPECS
from src.features.definitions import feature_names
from src.models.trainer import loso_nested, PROBA_COLS
from src.evaluation.metrics import compute_metrics

MODELS = ("logreg", "rf", "svm", "xgboost")
EXPECTED_DEV = set(json.loads((config.ROOT / "experiments/stage0_split.json").read_text())["development_subjects"])
FORBIDDEN_TEST = set(json.loads((config.ROOT / "experiments/stage0_split.json").read_text())["test_subjects"])
OUT = config.ROOT / "experiments" / "four_model_dev_fusion_all90_20261130"

def main():
    if OUT.exists():
        raise FileExistsError(f"Output already exists: {OUT}. Rename OUT in this script for a fresh run.")
    source = config.ROOT / "experiments/fusion_dev_v1_20261130/features_dev_fusion.csv"
    df = pd.read_csv(source)
    present = set(df.subject.astype(str))
    if present != EXPECTED_DEV:
        raise RuntimeError(f"Feature table participant mismatch. expected={sorted(EXPECTED_DEV)}, found={sorted(present)}")
    if present & FORBIDDEN_TEST:
        raise RuntimeError("Final-test participant found in development table; refusing.")
    feature_cols = [
        c for c in df.columns
        if c.startswith("wrist_") or c.startswith("chest_")
    ]

    wrist_cols = [c for c in feature_cols if c.startswith("wrist_")]
    chest_cols = [c for c in feature_cols if c.startswith("chest_")]

    if len(wrist_cols) != 41 or len(chest_cols) != 49:
        raise RuntimeError(
            f"Expected 41 wrist + 49 chest features; "
            f"found {len(wrist_cols)} wrist + {len(chest_cols)} chest"
        )

    if len(feature_cols) != 90:
        raise RuntimeError(
            f"Expected 90 fusion features, found {len(feature_cols)}"
        )

    if not np.isfinite(df[feature_cols].to_numpy(float)).all():
        raise RuntimeError("Fusion feature matrix contains NaN or infinity")

    print(
        f"Using {len(feature_cols)} fusion features "
        f"({len(wrist_cols)} wrist + {len(chest_cols)} chest)",
        flush=True
    )
    missing = sorted(set(feature_cols) - set(df.columns))
    if missing:
        raise RuntimeError(f"Registered chest feature(s) missing from table: {missing}")
    X = df[feature_cols].to_numpy(float)
    y = df.label.to_numpy(int)
    groups = df.subject.to_numpy(str)
    cfg = TrainConfig(models=MODELS, fast=False, redundancy_threshold=0.95,
                      run_loso=True, n_jobs=1, beta=2.0, min_stress_precision=0.60)
    OUT.mkdir(parents=True)
    (OUT / "SOURCE_AND_PROTOCOL.txt").write_text(
        "Input: experiments/fusion_dev_v1_20261130/features_dev_fusion.csv (matched-window wrist + corrected chest fusion features)\n"
        f"Input SHA256: {hashlib.sha256(source.read_bytes()).hexdigest()}\n"
        f"Participants: {', '.join(sorted(present, key=lambda s:(len(s),s)))}\n"
        "Final test S9/S14/S16 explicitly excluded and not read.\n"
        "Nested LOSO on 12 development participants. Thresholds chosen using inner OOF stress F2, precision floor 0.60.\n"
        "Sensor: wrist + chest fusion, 41 wrist and 49 chest features. This is a development comparison, not a fresh final-test evaluation.\n", encoding="utf-8")
    all_frames, fold_meta, summary = [], {}, {}
    for key in MODELS:
        print(f"START {key} ({SPECS[key].display})", flush=True)
        start=time.time()
        frame, info = loso_nested(SPECS[key], X, y, groups, df, cfg, [])
        frame.to_csv(OUT / f"oof_loso_{key}.csv", index=False)
        fold_meta[key]=info
        rows=[]
        for sid,g in frame.groupby("subject"):
            m=compute_metrics(g.y_true.to_numpy(int), g[PROBA_COLS].to_numpy(float), g.threshold.to_numpy(float), 2.0)
            rows.append({"subject":sid,"windows":m["n"],"stress_precision":m["stress_precision"],
                         "stress_recall":m["stress_recall"],"stress_f1":m["stress_f1"],
                         "stress_f2":m["stress_fbeta"],"macro_f1":m["macro_f1"],"accuracy":m["accuracy"],
                         "stress_auc":m["stress_roc_auc"],"threshold":float(g.threshold.iloc[0])})
        part=pd.DataFrame(rows).sort_values("subject",key=lambda c:c.map(lambda s:(len(s),s)))
        part.to_csv(OUT/f"per_participant_{key}.csv",index=False)
        pooled=compute_metrics(frame.y_true.to_numpy(int),frame[PROBA_COLS].to_numpy(float),
                                frame.threshold.to_numpy(float),2.0)
        summary[key]={"display":SPECS[key].display,"median_participant_stress_f2":float(part.stress_f2.median()),
          "mean_participant_stress_f2":float(part.stress_f2.mean()),
          "median_participant_stress_recall":float(part.stress_recall.median()),
          "mean_participant_stress_recall":float(part.stress_recall.mean()),
          "median_participant_stress_precision":float(part.stress_precision.median()),
          "pooled_accuracy":float(pooled["accuracy"]),"pooled_macro_f1":float(pooled["macro_f1"]),
          "pooled_stress_precision":float(pooled["stress_precision"]),"pooled_stress_recall":float(pooled["stress_recall"]),
          "pooled_stress_f1":float(pooled["stress_f1"]),"pooled_stress_f2":float(pooled["stress_fbeta"]),
          "participant_results":rows,"runtime_seconds":round(time.time()-start,1)}
        all_frames.append(frame)
        print(f"DONE {key} in {summary[key]['runtime_seconds']} sec; median participant stress F2={summary[key]['median_participant_stress_f2']:.4f}",flush=True)
    # Rank development candidates by median participant F2 (recall-weighted), then median recall.
    rank=sorted(MODELS,key=lambda k:(summary[k]["median_participant_stress_f2"],
                                      summary[k]["median_participant_stress_recall"]),reverse=True)
    result={"purpose":"development-only model comparison","models":summary,
            "ranking_by_median_participant_stress_F2_then_recall":rank,
            "provisional_development_candidate":rank[0],
            "warning":"Not a new independent test. The original held-out participants were already used for the frozen LR/RF evaluation. Do not report this development ranking as final-test performance.",
            "config":{"participants":sorted(present,key=lambda s:(len(s),s)),"n_windows":len(df),
                      "features":len(feature_cols),"feature_set":"wrist + chest fusion; validated sensor prefixes","outer":"leave-one-participant-out",
                      "inner":"participant-grouped CV with threshold selected on inner OOF stress F2",
                      "stress_precision_floor":0.60,"stress_fbeta":2,"models":MODELS}}
    (OUT/"four_model_dev_results.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    pd.DataFrame([{"model":k,**{a:b for a,b in summary[k].items() if not isinstance(b,(list,dict))}} for k in MODELS]).to_csv(OUT/"model_summary.csv",index=False)
    (OUT/"README.md").write_text("# Four-model development comparison\\n\\nSee `four_model_dev_results.json` and `model_summary.csv`. Per-participant results and fold-specific OOF predictions are included. This uses development participants only and is not an independent final test.\\n",encoding="utf-8")
    print("RESULTS",OUT,flush=True)
if __name__=="__main__": main()
