"""Reusable UI building blocks."""
from __future__ import annotations

import streamlit as st

import config
from src.data.synthetic import SYNTHETIC_NOTICE
from src.ui.theme import RISK_COLORS

TRAIN_COMMANDS = '''pip install -r requirements.txt
python train.py --data-path "PATH_TO_WESAD"          # real training on your local WESAD copy
python train.py --synthetic --fast                   # OPTIONAL: synthetic demo, interface testing only'''


def page_header(title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="page-title">{title}</div><div class="page-sub">{subtitle}</div>', unsafe_allow_html=True)


def banner(text: str, kind: str = "info") -> None:
    st.markdown(f'<div class="banner {kind}">{text}</div>', unsafe_allow_html=True)


def disclaimer() -> None:
    banner("<b>Experimental - not a medical diagnosis.</b> " + config.DISCLAIMER, "warn")


def synthetic_banner() -> None:
    banner(f"<b>{SYNTHETIC_NOTICE}</b> Everything shown on this page comes from a model trained on generated signals, "
           "not from WESAD. Use it only to test the interface.", "danger")


def metric_card(label: str, value: str, hint: str = "") -> None:
    st.markdown(f'<div class="card"><div class="label">{label}</div><div class="value">{value}</div>'
                f'<div class="hint">{hint}</div></div>', unsafe_allow_html=True)


def risk_badge(category: str) -> str:
    return f'<span class="badge" style="background:{RISK_COLORS[category]}">{category}</span>'


def metric_card_html_value(label: str, html_value: str, hint: str = "") -> None:
    st.markdown(f'<div class="card"><div class="label">{label}</div><div class="value">{html_value}</div>'
                f'<div class="hint">{hint}</div></div>', unsafe_allow_html=True)


def not_trained_panel(sensor: str, source: str) -> None:
    st.warning(f"No trained **{sensor}** model found for the *{source}* artifacts yet. The app works only after training is run "
               "separately from the app, on your own machine.")
    st.markdown("**How to train**")
    st.markdown("1. Download WESAD (University of Siegen; follow its licence/access terms) and note the folder that contains `S2`, `S3`, ... `S17`.\n"
                "2. In a terminal, from the project folder, run:")
    st.code(TRAIN_COMMANDS, language="bash")
    st.markdown("3. When training finishes, refresh this page: models, metrics and explanations are loaded automatically.\n\n"
                "Training time depends on your CPU; add `--fast` for a quick smoke run, `--sensors wrist` to skip the chest pipeline, "
                "or `--no-loso` to skip the leave-one-subject-out analysis. See the README for details.")
