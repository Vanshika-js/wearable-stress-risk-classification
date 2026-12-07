#!/usr/bin/env python
"""
Safe Phase 1: extract chest-only WESAD features for development participants.

Run from the project root:
    python scripts/extract_chest_dev.py --wesad "D:/WESAD"

This script:
- reads only the protocol's development participants;
- does NOT open held-out final-test participants;
- uses the project's existing chest preprocessing/windowing/feature extractors;
- does NOT train models or modify frozen wrist artifacts;
- refuses to overwrite an existing experiment output folder.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

# Ensure imports resolve from the project root even when called by relative path.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
import train
from config import PreprocessConfig
from src.data.wesad_loader import discover_subjects, load_subject
from src.experiments import protocol as protocol_module
from src.features.definitions import feature_names, schema_hash
from src.features.extractor import validate_features
from src.utils.io_utils import save_json


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wesad", required=True,
                        help="Path to the WESAD directory containing participant folders/files.")
    parser.add_argument("--exp-name", default="chest_multimodal_v1",
                        help="New experiment folder name under experiments/ (must not already contain files).")
    parser.add_argument("--max-extraction-failure-rate", type=float, default=0.05)
    args = parser.parse_args()

    protocol = protocol_module.load_protocol(required=True)
    development = list(protocol["development_subjects"])
    held_out = set(protocol["test_subjects"])

    found = discover_subjects(args.wesad)  # discover names/paths; do not load test participant data
    paths = {sid: found[sid] for sid in development if sid in found}
    missing = [sid for sid in development if sid not in paths]
    if missing:
        raise FileNotFoundError(
            f"Missing development participants under {args.wesad}: {missing}"
        )
    if set(paths) & held_out:
        raise RuntimeError("Safety check failed: held-out participant entered extraction.")

    out_dir = ROOT / "experiments" / args.exp_name
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(
            f"{out_dir} already exists and is not empty. Choose a new --exp-name; "
            "this script never overwrites experiment outputs."
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    preprocess = PreprocessConfig(window_s=60.0, step_s=30.0, min_label_purity=0.80)

    def records():
        for sid in development:
            # Explicitly load chest only; no wrist stream is requested.
            yield load_subject(paths[sid], ("chest",))

    tables, report = train.extract_dataset(
        records(),
        ["chest"],
        preprocess,
        "real",
        args.max_extraction_failure_rate,
    )
    chest_df, validation_report = validate_features(tables["chest"], "chest")

    # Confirm only approved development subjects are present in the output.
    extracted_subjects = sorted(chest_df["subject"].unique().tolist())
    if not set(extracted_subjects) <= set(development):
        raise RuntimeError(f"Unexpected participant IDs in chest table: {extracted_subjects}")
    if set(extracted_subjects) & held_out:
        raise RuntimeError("Safety check failed: held-out participant appears in chest features.")

    csv_path = out_dir / "features_dev_chest.csv"
    if csv_path.exists():
        raise FileExistsError(csv_path)
    chest_df.to_csv(csv_path, index=False)

    report["feature_validation"] = {"chest": validation_report}
    save_json(report, out_dir / "chest_extraction_report.json")
    manifest = {
        "experiment": args.exp_name,
        "sensor": "chest",
        "protocol_sha256": protocol.get("sha256"),
        "development_subjects_expected": development,
        "development_subjects_extracted": extracted_subjects,
        "held_out_subjects_not_opened": sorted(held_out),
        "held_out_subjects_in_output": [],
        "window_seconds": preprocess.window_s,
        "step_seconds": preprocess.step_s,
        "minimum_label_purity": preprocess.min_label_purity,
        "n_windows": int(len(chest_df)),
        "n_features_registered": len(feature_names("chest")),
        "feature_schema_hash": schema_hash("chest"),
        "feature_columns": feature_names("chest"),
        "output_csv": str(csv_path),
        "purpose": "development-only chest feature extraction; no model training",
    }
    save_json(manifest, out_dir / "chest_manifest.json")

    print("\nCHEST DEVELOPMENT EXTRACTION COMPLETE")
    print(f"Output folder : {out_dir}")
    print(f"Feature table: {csv_path}")
    print(f"Rows/windows : {len(chest_df)}")
    print(f"Participants: {extracted_subjects}")
    print(f"Registered chest features: {len(feature_names('chest'))}")
    print("Held-out final-test participants were excluded.")
    print("No model was trained and no frozen wrist artifact was changed.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nCHEST EXTRACTION FAILED: {exc}", file=sys.stderr)
        raise
