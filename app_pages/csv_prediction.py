"""Feature-CSV upload prediction module."""
from __future__ import annotations
import pandas as pd
import streamlit as st
from src.prediction.schema import feature_csv_help
from src.ui.components import disclaimer, not_trained_panel

def render(ctx) -> None:
    st.markdown("Upload a CSV containing the model's pre-extracted feature columns.")
    disclaimer()
    pr = ctx.predictor
    if pr is None:
        not_trained_panel(ctx.sensor, ctx.source)
        return
    with st.expander("Required CSV schema", expanded=False):
        st.markdown(feature_csv_help(ctx.sensor, pr.feature_names))
    uploaded = st.file_uploader("Choose feature CSV", type=["csv"], key="module_csv_upload")
    if uploaded is None:
        st.caption("One row per window. Include every required feature column with its exact column name.")
        return
    try:
        frame = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Unable to read this CSV: {exc}")
        return
    st.write(f"Uploaded rows: **{len(frame):,}**")
    st.dataframe(frame.head(8), use_container_width=True)
    if st.button("Run prediction on uploaded CSV", type="primary"):
        try:
            result = pr.predict_features(frame, risk=ctx.risk)
        except Exception as exc:
            st.error(f"CSV validation/prediction failed: {exc}")
            return
        st.subheader("Prediction results")
        c1, c2, c3 = st.columns(3)
        c1.metric("Windows analysed", f"{len(result):,}")
        c2.metric("Stress-class windows", int((result["predicted_class"] == "Stress").sum()))
        c3.metric("Saved model", pr.model_display(result["model"].iloc[0]))
        st.dataframe(result, use_container_width=True, hide_index=True)
        st.download_button(
            "Download predictions CSV",
            result.to_csv(index=False).encode("utf-8"),
            file_name="wearable_feature_csv_predictions.csv",
            mime="text/csv",
        )
