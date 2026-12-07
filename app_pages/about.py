"""Page 8 - About."""
from __future__ import annotations

import streamlit as st

import config
from src.ui.components import disclaimer, page_header


def render(ctx) -> None:
    page_header("About", f"{config.PROJECT_TITLE} | {config.SIH_EVENT} | Problem ID {config.SIH_PROBLEM_ID}")
    disclaimer()
    st.markdown("""
### Problem
Identify elevated stress-risk patterns from physiological and wearable-sensor features, with emphasis on not missing high-risk cases.

### Dataset
**WESAD** (Wearable Stress and Affect Detection, Schmidt et al., ICMI 2018): 15 participants (S2-S17, no S1/S12) wearing a chest
RespiBAN (ECG, EDA, EMG, RESP, TEMP, ACC at 700 Hz) and a wrist Empatica E4 (BVP 64 Hz, EDA 4 Hz, TEMP 4 Hz, ACC 32 Hz).
Primary experiment classes: baseline (label 1), stress (2), amusement (3). Transient (0), meditation (4) and ignored (5-7) segments are excluded.
The dataset is **not** distributed with this project; you must obtain it under its own licence.

### Methodology
1. Validate signals; interpolate short gaps; discard windows with long gaps.
2. Filter per signal (BVP 0.5-8 Hz, ECG 0.5-40 Hz, EMG high-pass 20 Hz, EDA low-pass 1 Hz, TEMP low-pass 0.5 Hz, RESP 0.1-0.5 Hz).
3. 60 s windows, 30 s step, 80 % label purity. Only slow chest signals are resampled (with anti-aliasing).
4. Extract physiologically motivated features per window (separately for wrist and chest).
5. Participant-independent evaluation: held-out test participants + nested participant-grouped CV + leave-one-subject-out.
6. Recall-focused selection (stress F2 with a precision floor), threshold chosen on validation predictions only.

### Architecture
`train.py` (offline) -> `models/<source>/<sensor>/` artifacts -> `app.py` (Streamlit) reads artifacts. Both Standard and Advanced views
call the same `StressPredictor`. Code layout: `src/data`, `src/preprocessing`, `src/features`, `src/models`, `src/evaluation`,
`src/prediction`, `src/reporting`, `src/ui`, `app_pages`.

### Limitations
Small dataset (15 people), laboratory stress protocol (TSST), one wrist device, no clinical validation. Probabilities are model scores,
not calibrated clinical probabilities. Risk categories are project-defined. Feature importance is not causation. Chest results are experimental.
""")
    if ctx.predictor is not None:
        with st.expander("Loaded model metadata"):
            m = dict(ctx.predictor.meta)
            m.pop("feature_stats", None); m.pop("feature_definitions", None)
            st.json(m)
