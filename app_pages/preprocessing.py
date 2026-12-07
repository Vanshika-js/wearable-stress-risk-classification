"""Read-only overview of the project's fixed preprocessing pipeline."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

import config
from config import PreprocessConfig
from src.ui.components import page_header


def _feature_file(ctx) -> Path | None:
    folder = config.processed_dir(ctx.source)
    expected = folder / f"features_{ctx.sensor}{'__' + ctx.variant if ctx.variant else ''}.csv"
    if expected.is_file():
        return expected
    candidates = sorted(folder.glob(f"features_{ctx.sensor}*.csv")) if folder.exists() else []
    return candidates[0] if candidates else None


def render(ctx) -> None:
    page_header(
        "Preprocessing Overview",
        "A read-only walkthrough of how WESAD signals are prepared for model training and prediction.",
    )

    cfg = PreprocessConfig()
    st.markdown("### Pipeline")
    steps = [
        ("1. Validate and clean", "Check signal shape and duration, convert non-finite values to missing values, interpolate only short gaps, and reject windows with excessive missing data."),
        ("2. Filter signals", "Apply the signal-specific filters defined in the preprocessing pipeline to reduce unwanted noise."),
        ("3. Resample where required", "Only the slower chest signals are resampled, using anti-aliasing. Wrist signals retain their documented sampling rates."),
        ("4. Segment into windows", f"Create {cfg.window_s:g}-second windows with a {cfg.step_s:g}-second step ({cfg.window_s - cfg.step_s:g} seconds overlap)."),
        ("5. Align labels", f"Assign each window its majority WESAD label and retain it only when label purity is at least {cfg.min_label_purity:.0%}."),
        ("6. Extract features", "Calculate the project's physiological features separately for the selected wrist or chest pipeline."),
        ("7. Validate and save", "Check the resulting feature table and save it for the offline training pipeline. The Streamlit interface does not retrain or rerun preprocessing."),
    ]
    for title, detail in steps:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.write(detail)

    st.markdown("### Fixed preprocessing settings")
    c = st.columns(4)
    c[0].metric("Window", f"{cfg.window_s:g} s")
    c[1].metric("Step", f"{cfg.step_s:g} s")
    c[2].metric("Label purity", f"{cfg.min_label_purity:.0%}")
    c[3].metric("Maximum NaN fraction", f"{cfg.max_nan_fraction:.0%}")
    st.caption("These values are defined in config.py and match the saved training pipeline. They are not editable on this page.")

    st.markdown("### Saved processed dataset")
    path = _feature_file(ctx)
    if path is None:
        st.info("No saved processed feature table was found for this source and sensor. It is created by the offline training/preprocessing workflow.")
        return

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        st.error(f"Could not read the saved feature table: {exc}")
        return

    c = st.columns(3)
    c[0].metric("Feature windows", f"{len(df):,}")
    c[1].metric("Participants", f"{df['subject'].nunique():,}" if "subject" in df.columns else "—")
    c[2].metric("Columns", f"{len(df.columns):,}")
    if "label" in df.columns:
        labels = df["label"].map(dict(enumerate(config.CLASS_NAMES))).fillna(df["label"].astype(str))
        st.markdown("**Window distribution by class**")
        counts = labels.value_counts().rename_axis("Class").reset_index(name="Windows")
        st.dataframe(counts, hide_index=True, use_container_width=True)
    st.caption(f"Loaded saved artifact: `{path.name}`")
    st.dataframe(df.head(8), hide_index=True, use_container_width=True)
