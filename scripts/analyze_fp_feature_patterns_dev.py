from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

FUSION_PATH = ROOT / "experiments" / "fusion_dev_v1_20261130" / "features_dev_fusion.csv"
OOF_PATH = ROOT / "experiments" / "four_model_dev_fusion_all90_20261130" / "oof_loso_xgboost.csv"

OUT_DIR = ROOT / "experiments" / "feature_error_analysis_s7_s13_20261130"
WINDOWS_OUT = OUT_DIR / "s7_s13_error_and_control_windows.csv"
STATS_OUT = OUT_DIR / "s7_s13_feature_comparison.csv"

DEV_SUBJECTS = {
    "S2", "S3", "S4", "S5", "S6", "S7",
    "S8", "S10", "S11", "S13", "S15", "S17"
}
FOCUS_SUBJECTS = {"S7", "S13"}

if not FUSION_PATH.exists():
    raise FileNotFoundError(FUSION_PATH)
if not OOF_PATH.exists():
    raise FileNotFoundError(OOF_PATH)

# Do not overwrite an earlier diagnostic.
if WINDOWS_OUT.exists() or STATS_OUT.exists():
    raise FileExistsError(
        f"Output already exists in {OUT_DIR}. "
        "Choose a new output folder name rather than overwriting."
    )

features = pd.read_csv(FUSION_PATH)
oof = pd.read_csv(OOF_PATH)

required_features = {
    "subject", "window_start_s", "window_end_s", "label"
}
required_oof = {
    "subject", "window_start_s", "y_true",
    "p_baseline", "p_stress", "p_amusement", "threshold"
}

missing_f = required_features - set(features.columns)
missing_o = required_oof - set(oof.columns)
if missing_f:
    raise ValueError(f"Fusion file missing columns: {sorted(missing_f)}")
if missing_o:
    raise ValueError(f"OOF file missing columns: {sorted(missing_o)}")

features["subject"] = features["subject"].astype(str)
oof["subject"] = oof["subject"].astype(str)

# Strictly restrict to the known development cohort.
if not set(features["subject"]).issubset(DEV_SUBJECTS):
    raise ValueError("Fusion file contains an unexpected/held-out participant.")
if not set(oof["subject"]).issubset(DEV_SUBJECTS):
    raise ValueError("OOF file contains an unexpected/held-out participant.")

# Check key uniqueness before joining.
keys = ["subject", "window_start_s"]
if features.duplicated(keys).any():
    raise ValueError("Duplicate feature-window keys found.")
if oof.duplicated(keys).any():
    raise ValueError("Duplicate OOF-window keys found.")

# Join model predictions to the matching feature window.
merged = oof.merge(
    features,
    on=keys,
    how="left",
    validate="one_to_one",
    suffixes=("", "_feature")
)

if merged["window_end_s"].isna().any():
    raise ValueError("Some OOF windows did not match the fusion features.")

# Official decision rule from src/prediction/decision.py:
# Stress if p_stress >= threshold; otherwise argmax among non-stress classes.
p0 = merged["p_baseline"].to_numpy(float)
p1 = merged["p_stress"].to_numpy(float)
p2 = merged["p_amusement"].to_numpy(float)
thr = merged["threshold"].to_numpy(float)

predicted = np.where(
    p1 >= thr,
    1,
    np.where(p0 >= p2, 0, 2)
).astype(int)

merged["predicted_class_official"] = predicted
merged["true_class"] = merged["y_true"].astype(int)

# Focus on S7 and S13, and define the comparison groups.
merged = merged[merged["subject"].isin(FOCUS_SUBJECTS)].copy()

conditions = [
    (merged["true_class"] == 0) & (merged["predicted_class_official"] == 1),
    (merged["true_class"] == 0) & (merged["predicted_class_official"] == 0),
    (merged["true_class"] == 1) & (merged["predicted_class_official"] == 1),
]
labels = [
    "baseline_false_positive_stress",
    "correct_baseline",
    "correct_stress",
]
merged["analysis_group"] = np.select(conditions, labels, default="other")

selected = merged[merged["analysis_group"].isin(labels)].copy()

# Keep a compact probability/label view with the selected windows.
metadata_cols = [
    "subject", "window_start_s", "window_end_s",
    "true_class", "predicted_class_official",
    "threshold", "p_baseline", "p_stress", "p_amusement",
    "analysis_group",
]
metadata_cols = [c for c in metadata_cols if c in selected.columns]

# Numeric feature columns only; exclude labels, probabilities, and metadata.
exclude = set(metadata_cols) | {
    "label", "label_raw", "purity", "y_true",
    "predicted_class", "argmax_class", "threshold_override"
}
feature_cols = [
    c for c in selected.columns
    if c not in exclude
    and pd.api.types.is_numeric_dtype(selected[c])
]

if not feature_cols:
    raise ValueError("No numeric feature columns found.")

# Output folder is new and contains only these diagnostic artifacts.
OUT_DIR.mkdir(parents=True, exist_ok=False)

selected[metadata_cols + feature_cols].to_csv(WINDOWS_OUT, index=False)

# Feature-level group summaries.
rows = []
for subject in sorted(FOCUS_SUBJECTS):
    sub = selected[selected["subject"] == subject]

    for feature in feature_cols:
        fp = sub.loc[
            sub["analysis_group"] == "baseline_false_positive_stress", feature
        ].dropna().to_numpy(float)

        cb = sub.loc[
            sub["analysis_group"] == "correct_baseline", feature
        ].dropna().to_numpy(float)

        cs = sub.loc[
            sub["analysis_group"] == "correct_stress", feature
        ].dropna().to_numpy(float)

        def pooled_smd(a, b):
            if len(a) < 2 or len(b) < 2:
                return np.nan
            va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
            pooled = np.sqrt(((len(a)-1)*va + (len(b)-1)*vb) /
                             (len(a)+len(b)-2))
            if pooled == 0:
                return np.nan
            return (np.mean(a) - np.mean(b)) / pooled

        rows.append({
            "subject": subject,
            "feature": feature,
            "n_false_positive_stress": len(fp),
            "n_correct_baseline": len(cb),
            "n_correct_stress": len(cs),
            "fp_median": np.median(fp) if len(fp) else np.nan,
            "correct_baseline_median": np.median(cb) if len(cb) else np.nan,
            "correct_stress_median": np.median(cs) if len(cs) else np.nan,
            "fp_vs_correct_baseline_median_diff":
                (np.median(fp) - np.median(cb)) if len(fp) and len(cb) else np.nan,
            "fp_vs_correct_stress_median_diff":
                (np.median(fp) - np.median(cs)) if len(fp) and len(cs) else np.nan,
            "fp_vs_correct_baseline_smd": pooled_smd(fp, cb),
            "fp_vs_correct_stress_smd": pooled_smd(fp, cs),
        })

stats = pd.DataFrame(rows)
stats.to_csv(STATS_OUT, index=False)

print("\n=== Selected windows by participant and group ===")
print(
    selected.groupby(["subject", "analysis_group"])
    .size().rename("count").reset_index().to_string(index=False)
)

print("\n=== Diagnostic files created ===")
print(WINDOWS_OUT)
print(STATS_OUT)
print(f"\nNumeric features analyzed: {len(feature_cols)}")
