from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

WRIST_PATH = ROOT / "experiments" / "v4" / "features_dev_wrist.csv"
CHEST_PATH = (
    ROOT / "experiments"
    / "chest_multimodal_v1_tempclean_20261130"
    / "features_dev_chest.csv"
)

OUT_DIR = ROOT / "experiments" / "fusion_dev_v1_20261130"
OUT_CSV = OUT_DIR / "features_dev_fusion.csv"
REPORT_PATH = OUT_DIR / "fusion_validation_report.json"

KEYS = ["subject", "window_start_s", "window_end_s"]
METADATA = KEYS + ["label_raw", "label", "purity"]

FORBIDDEN_TEST_SUBJECTS = {"S9", "S14", "S16"}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fail(message):
    raise RuntimeError(message)


def main():
    if not WRIST_PATH.exists():
        fail(f"Wrist source not found: {WRIST_PATH}")

    if not CHEST_PATH.exists():
        fail(f"Corrected chest source not found: {CHEST_PATH}")

    if OUT_CSV.exists() or REPORT_PATH.exists():
        fail(
            "Fusion output already exists. "
            "Refusing to overwrite: "
            f"{OUT_DIR}"
        )

    wrist = pd.read_csv(WRIST_PATH)
    chest = pd.read_csv(CHEST_PATH)

    for name, df in [("wrist", wrist), ("chest", chest)]:
        missing = [c for c in METADATA if c not in df.columns]
        if missing:
            fail(f"{name} missing metadata columns: {missing}")

        if df[KEYS].isna().any().any():
            fail(f"{name} contains missing window keys")

        if df.duplicated(KEYS).any():
            fail(f"{name} contains duplicate window keys")

    wrist_features = [c for c in wrist.columns if c not in METADATA]
    chest_features = [c for c in chest.columns if c not in METADATA]

    collisions = sorted(set(wrist_features) & set(chest_features))
    if collisions:
        fail(f"Feature-name collisions: {collisions}")

    if len(wrist_features) != 41:
        fail(f"Expected 41 wrist features, found {len(wrist_features)}")

    if len(chest_features) != 49:
        fail(f"Expected 49 chest features, found {len(chest_features)}")

    if len(wrist) != 837 or len(chest) != 837:
        fail(
            f"Expected 837 rows in both sources; "
            f"got wrist={len(wrist)}, chest={len(chest)}"
        )

    wrist_subjects = set(wrist["subject"].astype(str))
    chest_subjects = set(chest["subject"].astype(str))

    if wrist_subjects != chest_subjects:
        fail("Participant sets differ between wrist and chest")

    forbidden_found = sorted(
        (wrist_subjects | chest_subjects) & FORBIDDEN_TEST_SUBJECTS
    )
    if forbidden_found:
        fail(f"Forbidden held-out subjects found: {forbidden_found}")

    # Check metadata agreement for every exact window key.
    chest_meta = chest[KEYS + ["label_raw", "label", "purity"]]

    check = wrist[METADATA].merge(
        chest_meta,
        on=KEYS,
        how="outer",
        suffixes=("_wrist", "_chest"),
        indicator=True,
        validate="one_to_one",
    )

    if not (check["_merge"] == "both").all():
        fail("Wrist/chest window keys do not match exactly")

    for column in ["label_raw", "label"]:
        left = check[f"{column}_wrist"].to_numpy()
        right = check[f"{column}_chest"].to_numpy()

        if not np.array_equal(left, right):
            fail(f"Metadata mismatch for {column}")

    left_purity = check["purity_wrist"].to_numpy(dtype=float)
    right_purity = check["purity_chest"].to_numpy(dtype=float)

    if not np.allclose(left_purity, right_purity, equal_nan=True):
        fail("Metadata mismatch for purity")

    # Convert feature columns to numeric and validate finite values.
    for name, df, features in [
        ("wrist", wrist, wrist_features),
        ("chest", chest, chest_features),
    ]:
        for column in features:
            df[column] = pd.to_numeric(df[column], errors="raise")

        values = df[features].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            fail(f"{name} feature matrix contains NaN or infinity")

    # Keep wrist metadata and wrist features, then join chest features.
    fusion = wrist[METADATA + wrist_features].merge(
        chest[KEYS + chest_features],
        on=KEYS,
        how="inner",
        validate="one_to_one",
    )

    expected_columns = len(METADATA) + 41 + 49

    if len(fusion) != 837:
        fail(f"Fusion row count is {len(fusion)}, expected 837")

    if len(fusion.columns) != expected_columns:
        fail(
            f"Fusion column count is {len(fusion.columns)}, "
            f"expected {expected_columns}"
        )

    if fusion.duplicated(KEYS).any():
        fail("Fusion output contains duplicate windows")

    fusion_features = wrist_features + chest_features

    if not np.isfinite(
        fusion[fusion_features].to_numpy(dtype=float)
    ).all():
        fail("Fusion output contains non-finite feature values")

    OUT_DIR.mkdir(parents=True, exist_ok=False)
    fusion.to_csv(OUT_CSV, index=False)

    report = {
        "status": "PASS",
        "rows": len(fusion),
        "metadata_columns": len(METADATA),
        "wrist_features": len(wrist_features),
        "chest_features": len(chest_features),
        "total_sensor_features": len(fusion_features),
        "total_columns": len(fusion.columns),
        "matched_windows": len(fusion),
        "unmatched_windows": 0,
        "feature_name_collisions": collisions,
        "participants": sorted(wrist_subjects),
        "held_out_subjects_found": forbidden_found,
        "wrist_source_sha256": sha256(WRIST_PATH),
        "chest_source_sha256": sha256(CHEST_PATH),
        "fusion_file": str(OUT_CSV),
    }

    REPORT_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("FUSION VALIDATION: PASS")
    print("Rows:", len(fusion))
    print("Sensor features:", len(fusion_features))
    print("Total columns:", len(fusion.columns))
    print("Participants:", sorted(wrist_subjects))
    print("Output:", OUT_CSV)
    print("Report:", REPORT_PATH)


if __name__ == "__main__":
    main()
