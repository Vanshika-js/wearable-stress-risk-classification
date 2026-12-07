"""Page 4 - Stress Prediction (used by both Standard and Advanced views)."""
from __future__ import annotations
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from src.data.raw_csv import SchemaError, parse_raw_csv, schema_help
from src.prediction.risk import categorize
from src.prediction.schema import feature_csv_help
from src.reporting.builder import summarize_predictions
from src.reporting.identifiers import identifier_warning, sanitize_identifier
from src.ui.components import (disclaimer, metric_card, metric_card_html_value, not_trained_panel, page_header,
                               risk_badge, synthetic_banner)
from src.ui.state import get_features, get_history
from src.ui.theme import CLASS_COLORS, RISK_COLORS, style_figure

SRC_PARTICIPANT = "WESAD sample participant (research/demo)"
SRC_FEATURES = "Upload feature CSV"
SRC_RAW = "Upload raw sensor CSV"


def _run(ctx, pred_fn, sample_id: str, source_label: str) -> None:
    try:
        with st.spinner("Analysing..."):
            pred, extra = pred_fn()
    except SchemaError as exc:
        st.error(f"Input rejected: {exc}"); return
    except ValueError as exc:
        st.error(str(exc)); return
    summ = summarize_predictions(pred, ctx.risk)
    st.session_state["last_prediction"] = {"pred": pred, "sample_id": sample_id, "source": source_label, "extra": extra,
                                           "sensor": ctx.sensor, "data_source": ctx.predictor.meta["data_source"],
                                           "risk": ctx.risk.to_dict(), "summary": summ, "model": pred["model"].iloc[0]}
    get_history().add_prediction(sample_id=sample_id, source=source_label, data_source=ctx.predictor.meta["data_source"],
                                 sensor=ctx.sensor, model=pred["model"].iloc[0], threshold=float(pred["threshold"].iloc[0]),
                                 n_windows=summ["n_windows"], mean_stress_prob=summ["mean_stress_prob"],
                                 max_stress_prob=summ["max_stress_prob"], overall_risk=summ["overall_risk"],
                                 n_stress_windows=summ["n_stress_windows"])


def render(ctx) -> None:
    page_header("Your wearable analysis", "Upload your own compatible wearable recording. The trained WESAD model analyses your signal windows; the 15 research participants are training/evaluation data, not your personal result.")
    disclaimer()
    # In the normal user-facing page, only the user's own recording is offered.
    # WESAD participant rows are research data and must not be presented as a
    # personal analysis. Advanced mode keeps the research/sample and feature
    # upload options available for the lab workflow.
    if ctx.advanced:
        src = st.radio(
            "Research / input source",
            [SRC_PARTICIPANT, SRC_FEATURES, SRC_RAW],
            horizontal=True,
            key="wearable_input_advanced_v1",
        )
    else:
        src = SRC_RAW
        st.markdown("#### Analyse a recording from your own wearable")
        st.write("Upload a CSV containing your own sensor recording in the format below. The model will process it in 60-second windows (with the trained step size) and show a session timeline.")
        st.info("This project currently accepts compatible raw signal CSVs—not every smartwatch export. The file must include the selected sensor's required channels, matching sampling rates, aligned timestamps, and enough recording time. If your device exports a different format, it must be converted first.")
        st.caption("Your uploaded signal is processed for this analysis. The project stores a compact prediction summary in its local report history; it does not add your recording to model training.")
    pr = ctx.predictor
    if pr is None:
        not_trained_panel(ctx.sensor, ctx.source); return
    if pr.is_synthetic:
        synthetic_banner()
    model_key, thr = pr.best_model, pr.default_threshold()
    if ctx.advanced:
        c1, c2 = st.columns(2)
        model_key = c1.selectbox("Model", pr.model_keys(), index=pr.model_keys().index(pr.best_model), format_func=pr.model_display)
        thr = c2.slider("Stress threshold", 0.05, 0.95, float(pr.default_threshold(model_key)), 0.01,
                        help="P(stress) at or above this is predicted as Stress. Default = value chosen on validation participants during training.")
    else:
        st.caption(f"Model: {pr.model_display(model_key)} (selected during training).")

    if src == SRC_PARTICIPANT:
        feats = get_features(ctx.source, ctx.sensor, ctx.variant)
        if feats is None:
            st.info("The processed feature table is missing. It is created by train.py."); return
        split = pr.meta["split"]
        sid = st.selectbox("Participant", sorted(feats["subject"].unique(), key=lambda s: (len(s), s)))
        held_out = sid in split["test_subjects"]
        if held_out:
            st.success(f"{sid} was held out from training and model selection: this is a genuine out-of-sample prediction.")
        else:
            st.warning(f"{sid} was part of the development data used to train this model. Predictions on it are NOT an independent evaluation.")
        if st.button("Run prediction", type="primary"):
            _run(ctx, lambda: (pr.predict_features(feats[feats["subject"] == sid], model_key, thr, ctx.risk), None),
                 f"{sid} ({ctx.source})", "participant")
    elif src == SRC_FEATURES:
        with st.expander("Required CSV format"):
            st.markdown(feature_csv_help(ctx.sensor, pr.feature_names))
        up = st.file_uploader("Feature CSV", type=["csv"], key="feat_up")
        sid = st.text_input("Sample label (not a name or ID number)", "uploaded-features", max_chars=64,
                            help="Stored in the local history and printed in the PDF exactly as entered; it is not anonymised.")
        if identifier_warning(sid):
            st.warning(identifier_warning(sid))
        sid = sanitize_identifier(sid)
        if up is not None and st.button("Run prediction", type="primary"):
            try:
                df = pd.read_csv(up)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not read the CSV: {exc}"); return
            _run(ctx, lambda: (pr.predict_features(df, model_key, thr, ctx.risk), None), sid, "feature_csv")
    else:
        with st.expander("Required CSV format", expanded=True):
            st.markdown(schema_help(ctx.sensor))
        up = st.file_uploader("Raw sensor CSV (long format)", type=["csv"], key="raw_up")
        sid = st.text_input("Sample label (not a name or ID number)", "uploaded-raw", max_chars=64,
                            help="Stored in the local history and printed in the PDF exactly as entered; it is not anonymised.")
        if identifier_warning(sid):
            st.warning(identifier_warning(sid))
        sid = sanitize_identifier(sid)
        if up is not None and st.button("Run prediction", type="primary"):
            try:
                df = pd.read_csv(up)
                signals = parse_raw_csv(df, ctx.sensor, pr.preprocess_config.window_s)
            except SchemaError as exc:
                st.error(f"Input rejected: {exc}"); return
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not read the CSV: {exc}"); return
            _run(ctx, lambda: (pr.predict_signals(signals, sid, model_key=model_key, threshold=thr, risk=ctx.risk)[0], None), sid, "raw_csv")

    last = st.session_state.get("last_prediction")
    if last and last["sensor"] == ctx.sensor:
        _show(ctx, last)

def _show(ctx, last) -> None:
    pr, pred, summ = ctx.predictor, last["pred"], last["summary"]
    risk = categorize(0.0, ctx.risk)  # validates config
    st.divider()
    st.markdown(f"### Result for {last['sample_id']}")
    dominant = max(summ["class_counts"], key=summ["class_counts"].get)
    c = st.columns(4)
    with c[0]:
        metric_card("Predicted physiological state", dominant, f"most frequent of {summ['n_windows']} windows")
    with c[1]:
        metric_card("Estimated stress-related pattern", f"{summ['mean_stress_prob']:.0%} avg", f"peak {summ['max_stress_prob']:.0%} | model score, not clinical")
    with c[2]:
        metric_card_html_value("Project-defined risk", risk_badge(summ["overall_risk"]),
                               f"HIGH if >= {config.OVERALL_RISK_MIN_FRACTION:.0%} of windows are HIGH")
    with c[3]:
        metric_card("Model confidence", str(pred["confidence_level"].mode().iloc[0]), "top-1 vs top-2 margin; not calibrated")
    if int(pred["threshold_override"].sum()):
        st.info(f"{int(pred['threshold_override'].sum())} window(s) were labelled Stress because their stress score reached the threshold "
                f"({pred['threshold'].iloc[0]:.2f}) even though another class had the highest probability.")

    fig = go.Figure()
    for name, lo, hi in (("LOW", 0, ctx.risk.elevated), ("ELEVATED", ctx.risk.elevated, ctx.risk.high), ("HIGH", ctx.risk.high, 1)):
        fig.add_hrect(y0=lo, y1=hi, fillcolor=RISK_COLORS[name], opacity=0.10, line_width=0, annotation_text=name, annotation_position="top left")
    fig.add_scatter(x=pred["window_start_s"], y=pred["p_stress"], mode="lines+markers", name="stress score",
                    marker=dict(color=[CLASS_COLORS[c] for c in pred["predicted_class"]], size=9), line=dict(color="#7A8CA0"),
                    hovertext=pred["predicted_class"])
    fig.update_layout(title="Stress timeline", xaxis_title="window start (s)", yaxis_title="stress score", yaxis_range=[0, 1])
    st.plotly_chart(style_figure(fig, ctx.theme, 380))
    st.caption("Marker colour = predicted state (blue Baseline, red Stress, amber Amusement). Bands are project-defined risk categories, not clinical thresholds.")

    st.markdown("#### Why?")
    feats = pred.attrs.get("feature_frame")
    if feats is None:
        feats = last.get("feats")
    idx = int(pred["p_stress"].to_numpy().argmax())
    if ctx.advanced:
        idx = st.selectbox("Window to explain", list(range(len(pred))), index=idx,
                           format_func=lambda i: f"#{i} start {pred['window_start_s'].iloc[i]:.0f}s - {pred['predicted_class'].iloc[i]} ({pred['p_stress'].iloc[i]:.0%})")
    if feats is not None:
        contrib, lines = pr.explain_window(feats.iloc[idx], last["model"])
        for ln in lines or ["No single feature stands out for this window."]:
            st.write("- " + ln)
        if ctx.advanced:
            top = contrib.head(12).iloc[::-1]
            col = "logit_contribution" if top["effect_unit"].iloc[0] == "log-odds" else "contribution"
            fig = px.bar(top, x=col, y="feature", orientation="h", color=top[col] > 0,
                         color_discrete_map={True: RISK_COLORS["HIGH"], False: RISK_COLORS["LOW"]})
            fig.update_layout(title="Change in stress " + ("log-odds" if col == "logit_contribution" else "probability") + " vs. a typical (median) value", showlegend=False)
            st.plotly_chart(style_figure(fig, ctx.theme, 420))
            st.caption("Perturbation-based local explanation; describes the fitted model, not physiological cause.")
    if ctx.advanced:
        show = pred.drop(columns=["model"]).copy()
        st.dataframe(show)
        st.download_button("Download predictions (CSV)", show.to_csv(index=False).encode(), file_name="predictions.csv")
        if "label" in pred.columns:
            st.caption("Column 'label' is the ground truth (0 Baseline, 1 Stress, 2 Amusement), shown for comparison only.")
    personal = st.session_state.get("personal_checkin_result_v2") or st.session_state.get("personal_checkin_v2")
    if personal:
        st.markdown("#### Your personal context (not used by the sensor model)")
        p1, p2, p3 = st.columns(3)
        p1.metric("Your 7-day reflection", f"{personal['score']:.0f}%")
        p2.metric("Your own stress rating", f"{personal['today']}/10")
        p3.metric("Sleep last night", f"{personal['sleep']:g} h", personal["quality"])
        st.caption("These details help you interpret the sensor result alongside your own experience. They are not model inputs and do not change its prediction.")
    st.info("Next: open **My Reports** to download a PDF of this analysis.")
