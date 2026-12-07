"""Page 6 - Explainability."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import config
from src.explainability.explain import local_shap
from src.features.definitions import feature_description
from src.models.registry import SPECS
from src.ui.components import banner, disclaimer, not_trained_panel, page_header, synthetic_banner
from src.ui.state import get_features
from src.ui.theme import RISK_COLORS, style_figure


def _bar(df, x, y, theme, title, n=15, err=None):
    top = df.head(n).iloc[::-1].copy()
    top["label"] = top[y].map(lambda f: f"{f}")
    fig = px.bar(top, x=x, y="label", orientation="h", error_x=err, hover_data={y: True}, title=title)
    fig.update_layout(yaxis_title="")
    return style_figure(fig, theme, 120 + 26 * len(top))


def render(ctx) -> None:
    page_header("Explainability", "What the model relies on - globally and for a single window.")
    disclaimer()
    pr = ctx.predictor
    if pr is None:
        not_trained_panel(ctx.sensor, ctx.source); return
    if pr.is_synthetic:
        synthetic_banner()
    banner("Importance describes how the fitted model behaves. It is <b>not</b> evidence that a signal causes or indicates stress in a person. Global importance is computed on development participants only (out-of-fold), never on the final held-out participants.")
    rf, perm, shp = ctx.store.csv("importance_rf.csv"), ctx.store.csv("importance_permutation.csv"), ctx.store.csv("importance_shap.csv")

    st.markdown("### Global importance")
    if not ctx.advanced:
        base = perm if perm is not None else rf
        st.write("Signals that most influenced the model's decisions overall:")
        for _, r in base.head(8).iterrows():
            st.write(f"- {feature_description(r['feature'])}")
    else:
        tabs = st.tabs(["Random Forest", "Permutation", "SHAP"])
        with tabs[0]:
            if rf is None:
                st.info("Random Forest was not part of this training run.")
            else:
                st.plotly_chart(_bar(rf, "importance", "feature", ctx.theme, "Random Forest impurity importance"))
                st.caption("Impurity importance can favour high-variance features and correlated features share credit.")
        with tabs[1]:
            st.plotly_chart(_bar(perm, "importance_mean", "feature", ctx.theme, f"Permutation importance ({pr.model_display(pr.best_model)}, held-out participants)", err="importance_std"))
            st.caption("Drop in stress F-beta when a feature is shuffled, measured on participants each fold-model never saw (development data only).")
        with tabs[2]:
            if shp is None:
                st.info("SHAP values were not computed (package `shap` not installed at training time, or the explainer failed). Install it and re-run train.py --reuse-features.")
            else:
                st.plotly_chart(_bar(shp, "mean_abs_shap", "feature", ctx.theme, "Mean |SHAP| for the Stress class"))
                npz = ctx.store.npz("shap_values.npz")
                try:
                    import matplotlib.pyplot as plt
                    import shap
                    plt.figure()
                    shap.summary_plot(npz["values"], npz["X"], feature_names=list(npz["feature_names"]), show=False, max_display=15)
                    st.pyplot(plt.gcf()); plt.close("all")
                except Exception as exc:  # noqa: BLE001
                    st.caption(f"SHAP beeswarm plot unavailable here ({exc}).")

    st.markdown("### Explain one window")
    feats = get_features(ctx.source, ctx.sensor, ctx.variant)
    last = st.session_state.get("last_prediction")
    choices = []
    if last and last["sensor"] == ctx.sensor and last["pred"].attrs.get("feature_frame") is not None:
        choices.append("Last prediction")
    if feats is not None:
        choices.append("Processed WESAD windows")
    if not choices:
        st.info("Run a prediction first, or train to create the processed feature table."); return
    src = st.radio("Window from", choices, horizontal=True)
    if src == "Last prediction":
        ff, pred = last["pred"].attrs["feature_frame"].reset_index(drop=True), last["pred"]
        i = st.selectbox("Window", list(range(len(pred))), index=int(pred["p_stress"].to_numpy().argmax()),
                         format_func=lambda k: f"#{k} - start {pred['window_start_s'].iloc[k]:.0f}s, stress score {pred['p_stress'].iloc[k]:.0%}")
        row = ff.iloc[i]
    else:
        sid = st.selectbox("Participant", sorted(feats["subject"].unique(), key=lambda s: (len(s), s)))
        sub = feats[feats["subject"] == sid].reset_index(drop=True)
        i = st.selectbox("Window", list(range(len(sub))), format_func=lambda k: f"#{k} - start {sub['window_start_s'].iloc[k]:.0f}s, true state {config.CLASS_NAMES[int(sub['label'].iloc[k])]}")
        row = sub.iloc[i]
    target = st.radio("Explain the score for", list(config.CLASS_NAMES), index=config.STRESS_INDEX, horizontal=True)
    tix = config.CLASS_NAMES.index(target)
    contrib, lines = pr.explain_window(row, pr.best_model, tix)
    probs = pr.pipeline().predict_proba(pr.model_vector(row).reshape(1, -1))[0]
    st.write(f"Model scores for this window - " + ", ".join(f"{c}: {p:.0%}" for c, p in zip(config.CLASS_NAMES, probs)))
    for ln in lines or ["No single feature stands out."]:
        st.write("- " + ln)
    top = contrib.head(12).iloc[::-1]
    col = "logit_contribution" if top["effect_unit"].iloc[0] == "log-odds" else "contribution"
    fig = px.bar(top, x=col, y="feature", orientation="h", color=top[col] > 0,
                 color_discrete_map={True: RISK_COLORS["HIGH"], False: RISK_COLORS["LOW"]},
                 title=f"Effect on {target} {'log-odds' if col == 'logit_contribution' else 'score'} (perturbation vs. median)")
    fig.update_layout(showlegend=False)
    st.plotly_chart(style_figure(fig, ctx.theme, 420))
    if ctx.advanced:
        npz = ctx.store.npz("shap_values.npz")
        kind = SPECS[pr.best_model].kind
        ls = local_shap(pr.pipeline(), kind, npz["background"] if npz is not None and "background" in npz.files else None, pr.model_vector(row), pr.model_features, tix)
        if ls is None:
            st.caption("Local SHAP unavailable (install `shap`, and train with SHAP available for non-tree models).")
        else:
            top = ls.head(12).iloc[::-1]
            st.plotly_chart(style_figure(px.bar(top, x="shap_value", y="feature", orientation="h", title=f"Local SHAP values ({target})"), ctx.theme, 420))
