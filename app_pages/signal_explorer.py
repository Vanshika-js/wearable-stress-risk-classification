"""Page 2 - Signal Explorer (reads a participant pickle from your local WESAD folder)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from src.data.wesad_loader import WesadDataError, discover_subjects, load_subject, validate_subject
from src.ui.components import banner, page_header
from src.ui.state import get_features
from src.ui.theme import CLASS_COLORS, style_figure

LABEL_COLORS = {1: CLASS_COLORS["Baseline"], 2: CLASS_COLORS["Stress"], 3: CLASS_COLORS["Amusement"], 4: "#8E7CC3"}


@st.cache_data(show_spinner=False)
def _subjects(path: str) -> dict[str, str]:
    return {k: str(v) for k, v in discover_subjects(path).items()}


@st.cache_resource(show_spinner="Loading participant file (can take a few seconds)...", max_entries=1)
def _record(path: str, sid: str, sensors: tuple[str, ...]):
    return load_subject(_subjects(path)[sid], sensors)


def label_spans(labels: np.ndarray) -> list[tuple[float, float, int]]:
    change = np.flatnonzero(np.diff(labels)) + 1
    bounds = np.concatenate([[0], change, [len(labels)]])
    return [(a / config.LABEL_FS, b / config.LABEL_FS, int(labels[a])) for a, b in zip(bounds[:-1], bounds[1:])]


def downsample(x: np.ndarray, fs: float, t0: float, t1: float, max_points: int = 6000):
    i0, i1 = int(t0 * fs), min(int(t1 * fs), len(x))
    seg = x[i0:i1]
    step = max(1, len(seg) // max_points)
    return (np.arange(i0, i1, step) / fs)[: len(seg[::step])], seg[::step]


def render(ctx) -> None:
    page_header("Signal Explorer", "Inspect raw WESAD signals, label phases and summary statistics.")
    if not ctx.wesad_path:
        banner("Enter the path of your local WESAD folder in the sidebar (Advanced view). Raw files are read locally and never uploaded.")
        return
    try:
        subjects = _subjects(ctx.wesad_path)
    except WesadDataError as exc:
        st.error(str(exc)); return
    c1, c2, c3 = st.columns(3)
    sid = c1.selectbox("Participant", list(subjects))
    sensor = c2.radio("Sensor", list(config.SENSORS), horizontal=True, index=list(config.SENSORS).index(ctx.sensor))
    try:
        rec = _record(ctx.wesad_path, sid, (sensor,))
    except WesadDataError as exc:
        st.error(str(exc)); return
    sigs = rec.signals(sensor)
    name = c3.selectbox("Signal", list(config.RAW_FS[sensor]))
    fs = config.RAW_FS[sensor][name]
    total = len(sigs[name]) / fs
    t0, t1 = st.slider("Time range (s)", 0.0, float(total), (0.0, float(min(total, 600))), step=1.0)

    tab_plot, tab_stats, tab_cmp = st.tabs(["Time series", "Signal statistics", "Participant comparison"])
    with tab_plot:
        x = sigs[name]
        fig = go.Figure()
        if name == "ACC":
            for a, ax in enumerate("XYZ"):
                t, v = downsample(x[:, a], fs, t0, t1); fig.add_scatter(x=t, y=v, name=f"ACC {ax}", mode="lines")
        else:
            t, v = downsample(x, fs, t0, t1); fig.add_scatter(x=t, y=v, name=name, mode="lines")
        for a, b, lab in label_spans(rec.labels):
            if lab in LABEL_COLORS and b > t0 and a < t1:
                fig.add_vrect(x0=max(a, t0), x1=min(b, t1), fillcolor=LABEL_COLORS[lab], opacity=0.15, line_width=0,
                              annotation_text=config.LABEL_DEFINITIONS[lab].split(" ")[0], annotation_position="top left")
        fig.update_layout(title=f"{sid} - {sensor} {name} ({fs:g} Hz)", xaxis_title="time (s)")
        st.plotly_chart(style_figure(fig, ctx.theme, 420))
        st.caption("Shaded areas: WESAD protocol phases from the label channel (baseline, stress, amusement, meditation). Long ranges are down-sampled for display only.")
    with tab_stats:
        rep = validate_subject(rec, (sensor,))
        st.dataframe(pd.DataFrame(rep["signals"]).T.rename_axis("signal").reset_index())
        for w in rep["warnings"]:
            st.warning(w)
        for e in rep["errors"]:
            st.error(e)
        st.write("Label counts (samples at 700 Hz):", {config.LABEL_DEFINITIONS[k]: v for k, v in rep["label_counts"].items()})
    with tab_cmp:
        feats = get_features(ctx.source, sensor, ctx.variant if sensor == ctx.sensor else None)
        if feats is None:
            st.info("Run train.py first: participant comparison uses the processed feature table.")
        else:
            cols = [c for c in feats.columns if c.startswith(sensor + "_")]
            feat = st.selectbox("Feature", cols)
            feats = feats.assign(state=feats["label"].map(dict(enumerate(config.CLASS_NAMES))))
            fig = px.box(feats, x="subject", y=feat, color="state", color_discrete_map=CLASS_COLORS)
            st.plotly_chart(style_figure(fig, ctx.theme, 420))
