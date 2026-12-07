"""Dashboard landing page following the user's five-module layout."""
from __future__ import annotations
import streamlit as st

MODULES = [
    ("01", "Feature Input Prediction", "Enter the trained model's required feature values.", "feature_input"),
    ("02", "CSV Upload Prediction", "Upload a feature CSV and analyse its rows.", "csv_upload"),
    ("03", "Best Model Performance", "View the saved final model's evaluation.", "best_performance"),
    ("04", "Compare Four Models", "Compare the four development models and metrics.", "model_comparison"),
    ("05", "Project & Methods", "Dataset, processing, validation and limitations.", "project_methods"),
]

def render(ctx=None) -> None:
    st.markdown('<div class="dash-page-label">DASHBOARD</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <section class="dashboard-shell">
          <div class="dashboard-shell-title">Wearable Stress Risk Classification</div>
          <div class="dashboard-shell-subtitle">
            Explore physiological features, run research predictions, and review model evaluation.
          </div>
        </section>
        """, unsafe_allow_html=True,
    )
    st.markdown('<div class="module-row-heading">Modules</div>', unsafe_allow_html=True)
    cols = st.columns(5, gap="small")
    for i, (number, title, description, target) in enumerate(MODULES):
        with cols[i]:
            with st.container(border=True):
                st.markdown(
                    f'<div class="module-number">{number}</div>'
                    f'<div class="module-title">{title}</div>'
                    f'<div class="module-description">{description}</div>',
                    unsafe_allow_html=True,
                )
                if st.button("Open module →", key=f"module_open_{i}", use_container_width=True):
                    st.session_state["active_module"] = target
                    st.rerun()

    st.markdown(
        """
        <section class="about-project-panel">
          <div class="about-project-eyebrow">PROJECT OVERVIEW</div>
          <h2>About Project</h2>
          <p class="about-project-lead">Wearable-Signal Stress-Risk Classification · SIH 2026</p>
          <p>
            This research prototype examines patterns in physiological signals recorded
            by wearable sensors and classifies windows as Baseline, Stress, or Amusement.
            The workflow uses WESAD, window-level feature extraction, participant-separated
            model development, and a held-out evaluation protocol.
          </p>
          <div class="about-project-facts">
            <div><span>Dataset</span><strong>WESAD</strong></div>
            <div><span>Labels</span><strong>Baseline · Stress · Amusement</strong></div>
            <div><span>Window length</span><strong>60 seconds</strong></div>
            <div><span>Evaluation</span><strong>Participant-separated</strong></div>
          </div>
          <div class="about-project-note">
            Research prototype only—not a medical device or diagnosis. Predictions
            indicate patterns learned from the research dataset, not a person's clinical
            stress level.
          </div>
        </section>
        """, unsafe_allow_html=True,
    )
