"""Page 1 - Overview."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import config
from src.ui.components import banner, disclaimer, metric_card, page_header, synthetic_banner


def _goto(page: str) -> None:
    if page == "Stress Prediction":
        st.session_state["primary_nav"] = "Wearable Analysis"
    elif page == "Risk Reports":
        st.session_state["primary_nav"] = "My Reports"
    elif page == "Personal Check-in":
        st.session_state["primary_nav"] = "My Check-in"
    else:
        st.session_state["primary_nav"] = "Research Lab"
        research_labels = {
            "Model Performance": "Model performance",
            "Signal Explorer": "Signal explorer",
            "Preprocessing Overview": "Preprocessing overview",
            "About": "Project & methods",
        }
        st.session_state["research_nav_v3"] = research_labels.get(page, page)


def render(ctx) -> None:
    page_header(config.PROJECT_TITLE, f"{config.SIH_EVENT} | Problem ID {config.SIH_PROBLEM_ID}")
    disclaimer()
    if ctx.predictor is not None and ctx.predictor.is_synthetic:
        synthetic_banner()

    st.markdown("### Objective")
    st.write("Identify elevated stress-related patterns in wrist- or chest-worn physiological signals, with particular emphasis on "
             "**not missing high-risk cases** (high recall for the stress class), while keeping the model evaluation participant-independent.")

    cols = st.columns(4)
    with cols[0]:
        metric_card("Dataset", "WESAD", "15 participants, lab-induced stress")
    with cols[1]:
        metric_card("Classes", "3", "Baseline / Stress / Amusement")
    with cols[2]:
        metric_card("Window", "60 s", "30 s overlap, 80 % label purity (configurable)")
    with cols[3]:
        metric_card("Validation", "Participant-independent", "no participant in both train and test")

    st.markdown("### Supported signals")
    rows = [{"Sensor": s.title(), "Signal": n, "Sampling rate (Hz)": fs} for s, d in config.RAW_FS.items() for n, fs in d.items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("Wrist (Empatica E4) and chest (RespiBAN) use separate pipelines; their features are never mixed. "
               "The WESAD chest unit has no BVP channel, so chest BVP is not used.")

    st.markdown("### What you can do")
    items = [("Personal Check-in", "Reflect on your own experience and keep an optional local trend."),
             ("Stress Prediction", "Analyse compatible wearable data and view a stress timeline and project-defined risk category."),
             ("Model Performance", "Recall-focused results on participants the models never saw."),
             ("Risk Reports", "Download a PDF report and review your prediction history.")]
    if ctx.advanced:
        items += [("Signal Explorer", "Inspect raw WESAD signals."), ("Preprocessing Overview", "How raw signals become model-ready features."), ("About", "Project objectives, methodology and limitations.")]
    for i, (page, text) in enumerate(items):
        c1, c2 = st.columns([1, 4])
        c1.button(page, key=f"go_{i}", on_click=_goto, args=(page,))
        c2.write(text)
