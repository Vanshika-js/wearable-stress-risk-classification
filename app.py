"""Dashboard-first Streamlit app. No global navigation bar or analysis sidebar."""
from __future__ import annotations
import importlib
import streamlit as st

import config
from src.models.artifacts import ArtifactStore
from src.prediction.risk import RiskConfig
from src.ui.state import Context, get_predictor, trained_sources
from src.ui.theme import inject_css
from src.utils.logging_utils import setup_logging

setup_logging(log_file="app.log")
st.set_page_config(
    page_title="Wearable Stress Risk",
    page_icon=":material/monitor_heart:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

MODEL_VARIANT = "wrist_xgb_selected"
EXPECTED_MODEL_KEY = "xgboost"

MODULES = {
    "feature_input": ("Feature Input Prediction", "app_pages.feature_input"),
    "csv_upload": ("CSV Upload Prediction", "app_pages.csv_prediction"),
    "best_performance": ("Best Model Performance", "app_pages.model_performance"),
    "model_comparison": ("Compare Four Models", "app_pages.experiment_comparison"),
    "project_methods": ("Project & Methods", "app_pages.about"),
}


def _context() -> Context:
    # Use the currently frozen, saved final artifact; no model is trained here.
    sources = trained_sources()
    source = "real" if "real" in sources else (sources[0] if sources else "real")
    sensor = "wrist"
    variant = MODEL_VARIANT
    store = ArtifactStore(source, sensor, variant=variant)
    if not store.is_trained():
        st.error(
            "The selected Wrist XGBoost artifact is not installed yet. "
            "Prepare the dedicated artifact and run the XGBoost training command "
            "described in README_WRIST_XGBOOST_SWITCH.txt. The app will not silently "
            "fall back to Logistic Regression."
        )
        predictor = None
    else:
        results = store.results()
        if results.get("best_model") != EXPECTED_MODEL_KEY or EXPECTED_MODEL_KEY not in store.model_keys():
            st.error(
                f"Artifact '{variant}' is present, but it is not a saved XGBoost-best artifact. "
                "No alternative model will be substituted."
            )
            predictor = None
        else:
            predictor = get_predictor(source, sensor, variant)
    return Context(
        mode="Standard",
        theme="light",
        source=source,
        sensor=sensor,
        wesad_path="",
        risk=RiskConfig(config.DEFAULT_RISK_ELEVATED, config.DEFAULT_RISK_HIGH),
        predictor=predictor,
        store=store,
        variant=variant,
    )


def main() -> None:
    inject_css("light")
    active = st.session_state.get("active_module", "dashboard")

    if active == "dashboard":
        importlib.import_module("app_pages.dashboard").render(None)
        return

    module_key = active if active in MODULES else "dashboard"
    title, module_path = MODULES[module_key]
    if st.button("← Dashboard", key="return_to_dashboard"):
        st.session_state["active_module"] = "dashboard"
        st.rerun()

    ctx = _context()
    st.markdown(f'<div class="module-page-heading">{title}</div>', unsafe_allow_html=True)
    importlib.import_module(module_path).render(ctx)


main()
