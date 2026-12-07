"""Manual model-feature entry and one-window prediction."""
from __future__ import annotations
import pandas as pd
import streamlit as st
from src.ui.components import disclaimer, not_trained_panel
from src.ui.state import get_features

def render(ctx) -> None:
    st.markdown("Enter the **pre-extracted feature values** required by the saved model.")
    st.caption("These are feature values—not raw wearable readings. Use the same feature extractor and units as the project's training pipeline.")
    disclaimer()
    pr = ctx.predictor
    if pr is None:
        not_trained_panel(ctx.sensor, ctx.source)
        return
    names = list(pr.feature_names)
    if not names:
        st.error("The saved model does not expose a feature schema.")
        return
    reference = get_features(ctx.source, ctx.sensor, ctx.variant)
    defaults = {}
    if reference is not None:
        for name in names:
            if name in reference:
                vals = pd.to_numeric(reference[name], errors="coerce").dropna()
                defaults[name] = float(vals.median()) if not vals.empty else 0.0
    st.info(f"Feature schema for this saved model: **{len(names)} required values**. Fields are initialized to training-data medians when available; replace them with the values for your sample.")
    with st.form("manual_feature_form"):
        cols = st.columns(3)
        values = {}
        for i, name in enumerate(names):
            with cols[i % 3]:
                values[name] = st.number_input(
                    name, value=defaults.get(name, 0.0), format="%.6f",
                    key=f"manual_feature_{name}",
                    help="Enter the feature value calculated for this sample.",
                )
        submitted = st.form_submit_button("Predict with saved best model", type="primary")
    if submitted:
        try:
            output = pr.predict_features(pd.DataFrame([values]), risk=ctx.risk)
        except Exception as exc:
            st.error(f"Prediction could not be generated: {exc}")
            return
        row = output.iloc[0]
        st.subheader("Prediction")
        st.metric("Predicted class", str(row["predicted_class"]))
        if "p_stress" in output:
            st.metric("Stress probability", f'{float(row["p_stress"]):.1%}')
        st.caption(f"Model selected by the saved artifact: {pr.model_display(row['model'])}")
        st.dataframe(output, use_container_width=True, hide_index=True)
