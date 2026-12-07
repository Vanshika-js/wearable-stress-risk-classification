"""Four-model development comparison; reads stored CSV summaries only."""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "Wrist-only": ROOT / "experiments/four_model_dev_A0_20261130/model_summary.csv",
    "Chest-only (temperature corrected)": ROOT / "experiments/four_model_dev_chest_tempclean_20261130/model_summary.csv",
    "Wrist + chest fusion (90 features)": ROOT / "experiments/four_model_dev_fusion_all90_20261130/model_summary.csv",
}
METRICS = {
    "Median participant Stress F2": "median_participant_stress_f2",
    "Pooled Stress F2": "pooled_stress_f2",
    "Stress recall": "pooled_stress_recall",
    "Stress precision": "pooled_stress_precision",
    "Macro F1": "pooled_macro_f1",
    "Accuracy": "pooled_accuracy",
}

def render(ctx=None):
    st.markdown("Compare Logistic Regression, Random Forest, SVM and XGBoost across the saved sensor experiments.")
    st.warning("These are development cross-validation summaries, not final held-out test results. The fusion XGBoost candidate is not automatically the deployed final artifact.")
    frames, missing = [], []
    for label, path in SOURCES.items():
        if not path.exists():
            missing.append(str(path)); continue
        df = pd.read_csv(path)
        df["Sensor configuration"] = label
        frames.append(df)
    if missing:
        st.warning("Missing summary files:")
        for p in missing: st.code(p)
    if not frames:
        st.error("No saved comparison summaries were found.")
        return
    all_df = pd.concat(frames, ignore_index=True)
    metric = st.selectbox("Metric", list(METRICS), index=0)
    key = METRICS[metric]
    fig = px.bar(all_df, x="Sensor configuration", y=key, color="display", barmode="group",
                 labels={key: metric, "display":"Model"})
    fig.update_layout(yaxis_range=[0,1], legend_title="Model")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(all_df, use_container_width=True, hide_index=True)
    st.download_button("Download comparison table", all_df.to_csv(index=False).encode(),
                       "four_model_sensor_comparison.csv", "text/csv")
    st.caption("Selection should consider participant-level Stress F2 alongside pooled precision, recall, Macro F1 and accuracy. No single model leads on every metric.")
