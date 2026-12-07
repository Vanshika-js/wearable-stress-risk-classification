"""Page 5 - Model Performance (recall-focused, participant-independent)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

import config
from src.evaluation.metrics import compute_metrics
from src.models.artifacts import ArtifactStore
from src.prediction.decision import decide
from src.ui.components import disclaimer, metric_card, not_trained_panel, page_header, synthetic_banner
from src.ui.state import trained_sensors
from src.ui.theme import CLASS_COLORS, style_figure

PCOLS = [f"p_{c.lower()}" for c in config.CLASS_NAMES]


def _cm_fig(cm, theme, title):
    fig = px.imshow(np.array(cm), x=list(config.CLASS_NAMES), y=list(config.CLASS_NAMES), text_auto=True, color_continuous_scale="Blues",
                    labels=dict(x="Predicted", y="Actual", color="windows"))
    fig.update_layout(title=title, coloraxis_showscale=False)
    return style_figure(fig, theme, 360)


def _metric_row(m: dict) -> None:
    c = st.columns(5)
    for col, (lab, key, hint) in zip(c, [("Stress recall", "stress_recall", "stress windows found"), ("Stress precision", "stress_precision", "flagged windows that were stress"),
                                         ("Stress F1", "stress_f1", ""), ("Accuracy", "accuracy", "all 3 classes"), ("Macro F1", "macro_f1", "all 3 classes")]):
        with col:
            metric_card(lab, f"{m[key]:.1%}", hint)


def render(ctx) -> None:
    page_header("Model Performance", "Results on participants the models never saw. Stress recall is the priority metric.")
    disclaimer()
    pr = ctx.predictor
    if pr is None:
        not_trained_panel(ctx.sensor, ctx.source); return
    if pr.is_synthetic:
        synthetic_banner()
    res = ctx.store.results()
    best = res["best_model"]
    split = res["split"]
    st.markdown(f"**Selected model:** {pr.model_display(best)} - chosen on development-participant validation only. "
                f"Held-out test participants: {', '.join(split['test_subjects'])} ({split['n_windows_test']} windows).")
    r = res["models"][best]
    _metric_row(r["test_at_threshold"])
    c1, c2 = st.columns([1, 1])
    c1.plotly_chart(_cm_fig(r["test_at_threshold"]["confusion_matrix"], ctx.theme, "Confusion matrix (held-out participants)"))
    t = r["test_at_threshold"]
    c2.markdown(f"**Missed stress windows (false negatives):** {t['stress_fn']}  \n**False alarms (false positives):** {t['stress_fp']}  \n"
                f"**Stress threshold used:** {r['threshold']:.2f}  \n"
                f"Note: only {len(split['test_subjects'])} participants are held out, so these numbers are noisy. See the participant-wise view in Advanced mode.")
    if not ctx.advanced:
        return

    tabs = st.tabs(["Model comparison", "Reports", "ROC / PR", "Threshold", "Participant-wise", "FN / FP", "Class balance", "CV & tuning", "Wrist vs chest"])
    models = res["models"]
    with tabs[0]:
        rows = []
        for k, m in models.items():
            d, t = m["dev_oof_at_threshold"], m["test_at_threshold"]
            rows.append({"model": m["display"], "threshold": m["threshold"], "selection score (dev)": m["selection_score_dev"],
                         "dev stress recall": d["stress_recall"], "dev stress precision": d["stress_precision"], "dev macro F1": d["macro_f1"],
                         "test stress recall": t["stress_recall"], "test stress precision": t["stress_precision"], "test stress F1": t["stress_f1"],
                         "test macro F1": t["macro_f1"], "test accuracy": t["accuracy"], "test FN": t["stress_fn"], "test FP": t["stress_fp"],
                         "selected": k == best})
        df = pd.DataFrame(rows)
        st.dataframe(df, hide_index=True)
        long = df.melt(id_vars="model", value_vars=["dev stress recall", "test stress recall", "dev stress precision", "test stress precision"])
        st.plotly_chart(style_figure(px.bar(long, x="model", y="value", color="variable", barmode="group", title="Stress recall / precision by model"), ctx.theme, 400))
        st.caption("'dev' = out-of-fold nested CV on development participants (used for selection). 'test' = held-out participants (evaluated once).")
    with tabs[1]:
        k = st.selectbox("Model", list(models), index=list(models).index(best), format_func=lambda x: models[x]["display"], key="rep_model")
        which = st.radio("Evaluation set", ["Held-out test participants", "Development out-of-fold", "Leave-one-subject-out (all)"], horizontal=True)
        m = {"Held-out test participants": models[k]["test_at_threshold"], "Development out-of-fold": models[k]["dev_oof_at_threshold"],
             "Leave-one-subject-out (all)": models[k].get("loso_overall") or models[k]["test_at_threshold"]}[which]
        st.dataframe(pd.DataFrame(m["per_class"]).T.rename_axis("class").reset_index(), hide_index=True)
        st.write({x: (None if m[x] is None else round(m[x], 4)) for x in ("accuracy", "macro_f1", "weighted_f1", "stress_precision", "stress_recall", "stress_f1", "stress_fbeta", "stress_fpr")})
        st.plotly_chart(_cm_fig(m["confusion_matrix"], ctx.theme, f"Confusion matrix - {which}"))
    with tabs[2]:
        which = st.radio("Predictions", ["test_predictions.csv", "oof_predictions.csv"], horizontal=True, format_func=lambda s: "Held-out test" if "test" in s else "Development OOF")
        pdf = ctx.store.csv(which)
        fig_r, fig_p = go.Figure(), go.Figure()
        for k in models:
            g = pdf[pdf["model"] == k]
            yb = (g["y_true"] == config.STRESS_INDEX).to_numpy()
            if 0 < yb.sum() < len(yb):
                fpr, tpr, _ = roc_curve(yb, g["p_stress"]); fig_r.add_scatter(x=fpr, y=tpr, name=models[k]["display"], mode="lines")
                pp, rr, _ = precision_recall_curve(yb, g["p_stress"]); fig_p.add_scatter(x=rr, y=pp, name=models[k]["display"], mode="lines")
        fig_r.add_scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color="grey"), name="chance")
        fig_r.update_layout(title="ROC - stress vs rest", xaxis_title="False positive rate", yaxis_title="True positive rate")
        fig_p.update_layout(title="Precision-recall - stress vs rest", xaxis_title="Recall", yaxis_title="Precision")
        a, b = st.columns(2)
        a.plotly_chart(style_figure(fig_r, ctx.theme, 400)); b.plotly_chart(style_figure(fig_p, ctx.theme, 400))
        st.dataframe(pd.DataFrame([{"model": models[k]["display"], "stress ROC-AUC": (models[k]["test_at_threshold"] if "test" in which else models[k]["dev_oof_at_threshold"])["stress_roc_auc"],
                                    "stress PR-AUC": (models[k]["test_at_threshold"] if "test" in which else models[k]["dev_oof_at_threshold"])["stress_pr_auc"]} for k in models]), hide_index=True)
    with tabs[3]:
        st.markdown("Explore the recall/precision trade-off on **validation (development out-of-fold)** predictions. The held-out test set is shown only for reference and must not be used to pick a threshold.")
        k = st.selectbox("Model", list(models), index=list(models).index(best), format_func=lambda x: models[x]["display"], key="thr_model")
        oof = ctx.store.csv("oof_predictions.csv"); oof = oof[oof["model"] == k]
        thr = st.slider("Stress threshold", 0.05, 0.95, float(models[k]["threshold"]), 0.01, key="thr_slider")
        m = compute_metrics(oof["y_true"], oof[PCOLS].to_numpy(), thr, models[k]["dev_oof_at_threshold"]["beta"])
        _metric_row(m)
        st.write(f"False negatives: **{m['stress_fn']}** | false positives: **{m['stress_fp']}** | false-positive rate: {(m['stress_fpr'] if m['stress_fpr'] == m['stress_fpr'] else 0):.1%} | "
                 f"windows labelled Stress by the threshold rule although another class was top: {m['n_threshold_overrides']}")
        if m["stress_precision"] < models[k]["threshold_info"]["min_precision"]:
            st.warning("Precision is below the floor used for selection: recall is being bought with many false alarms.")
        sw = ctx.store.csv("threshold_sweeps.csv"); sw = sw[sw["model"] == k]
        fig = go.Figure()
        for col in ("recall", "precision", "fpr"):
            fig.add_scatter(x=sw["threshold"], y=sw[col], name=col, mode="lines")
        fig.add_vline(x=thr, line_dash="dash"); fig.add_vline(x=models[k]["threshold"], line_color="green", annotation_text="selected")
        fig.update_layout(title="Validation trade-off vs. threshold", xaxis_title="stress threshold")
        st.plotly_chart(style_figure(fig, ctx.theme, 380))
        with st.expander("Held-out test at this threshold (reference only)"):
            tp = ctx.store.csv("test_predictions.csv"); tp = tp[tp["model"] == k]
            mt = compute_metrics(tp["y_true"], tp[PCOLS].to_numpy(), thr)
            st.write({x: round(mt[x], 3) for x in ("stress_recall", "stress_precision", "stress_f1", "stress_fn", "stress_fp")})
    with tabs[4]:
        k = st.selectbox("Model", list(models), index=list(models).index(best), format_func=lambda x: models[x]["display"], key="pw_model")
        rows = models[k].get("loso_per_subject")
        parts = []
        if rows:
            parts.append(pd.DataFrame(rows).assign(evaluation="nested LOSO (development participant)"))
        else:
            st.info("Nested LOSO was skipped for this run (--no-loso).")
        parts.append(pd.DataFrame(models[k]["test_per_subject"]).assign(evaluation="final held-out test"))
        df = pd.concat(parts, ignore_index=True)
        st.dataframe(df, hide_index=True)
        st.plotly_chart(style_figure(px.bar(df, x="subject", y="stress_recall", color="evaluation", title="Stress recall per participant (each predicted by a model that never saw them)"), ctx.theme, 360))
        if "loso_overall" in models[k]:
            lo = models[k]["loso_overall"]
            st.write(f"Pooled nested LOSO (development participants): stress recall {lo['stress_recall']:.3f}, precision {lo['stress_precision']:.3f}, macro F1 {lo['macro_f1']:.3f}.")
            with st.expander("Per-fold hyper-parameters and thresholds"):
                st.dataframe(pd.DataFrame(models[k]["loso_fold_info"]), hide_index=True)
        st.caption("LOSO covers development participants only. In every LOSO fold, hyper-parameters AND the stress threshold are re-selected on the other participants, so nothing about the held-out participant influences them. The final held-out test participants are never used in LOSO.")
    with tabs[5]:
        k = st.selectbox("Model", list(models), index=list(models).index(best), format_func=lambda x: models[x]["display"], key="fn_model")
        which = st.radio("Predictions", ["test_predictions.csv", "oof_predictions.csv", "loso_predictions.csv"], horizontal=True,
                         format_func=lambda s: {"test_predictions.csv": "Held-out test", "oof_predictions.csv": "Development out-of-fold", "loso_predictions.csv": "Nested LOSO (development)"}[s])
        pdf = ctx.store.csv(which)
        if pdf is None:
            st.info("Not available."); return
        pdf = pdf[pdf["model"] == k].copy()
        thr_arr = pdf["threshold"].to_numpy() if "threshold" in pdf.columns else models[k]["threshold"]   # LOSO rows carry their own fold threshold
        dec, _, _ = decide(pdf[PCOLS].to_numpy(), thr_arr)
        pdf["predicted"] = dec
        fn = pdf[(pdf["y_true"] == 1) & (pdf["predicted"] != 1)]; fp = pdf[(pdf["y_true"] != 1) & (pdf["predicted"] == 1)]
        a, b = st.columns(2)
        a.metric("False negatives (missed stress)", len(fn)); b.metric("False positives (false alarms)", len(fp))
        by = pd.concat([fn.groupby("subject").size().rename("false negatives"), fp.groupby("subject").size().rename("false positives")], axis=1).fillna(0).reset_index()
        st.plotly_chart(style_figure(px.bar(by, x="subject", y=["false negatives", "false positives"], barmode="group"), ctx.theme, 340))
        st.markdown("**Missed stress windows** (lowest stress score first)"); st.dataframe(fn.sort_values("p_stress").head(50), hide_index=True)
        st.markdown("**False alarms** (highest stress score first)")
        fp = fp.assign(true_class=fp["y_true"].map(dict(enumerate(config.CLASS_NAMES))))
        st.dataframe(fp.sort_values("p_stress", ascending=False).head(50), hide_index=True)
    with tabs[6]:
        cc = pd.DataFrame({"all": split["class_counts_all"], "development": split["class_counts_development"], "test": split["class_counts_test"]}).rename_axis("class").reset_index()
        st.plotly_chart(style_figure(px.bar(cc.melt(id_vars="class"), x="class", y="value", color="variable", barmode="group", title="Windows per class"), ctx.theme, 340))
        st.write("Windows per participant:", split["windows_per_subject"])
        st.caption("Stress is the minority class. Imbalance is handled with class/sample weights (or SMOTE inside training folds if enabled); evaluation uses the untouched natural distribution.")
    with tabs[7]:
        k = st.selectbox("Model", list(models), index=list(models).index(best), format_func=lambda x: models[x]["display"], key="cv_model")
        st.write("Selected hyper-parameters (all development participants):", models[k]["params"])
        st.write("Hyper-parameters chosen inside each outer fold:", models[k]["outer_fold_params"])
        if models[k]["tuning_table"]:
            st.dataframe(pd.DataFrame([{**r["params"], **{x: r[x] for x in ("score", "stress_recall", "stress_precision", "macro_f1")}} for r in models[k]["tuning_table"]]), hide_index=True)
        st.json({"split": {x: split[x] for x in ("development_subjects", "test_subjects", "outer_folds", "inner_folds")}, "threshold_info": models[k]["threshold_info"]})
        if "calibration" in models[k]:
            st.write("Probability calibration:", models[k]["calibration"])
        st.markdown("**Evaluation protocol**"); st.json(res.get("protocol", {}))
        if res.get("fold_warnings"):
            st.warning("Fold-level class warnings:\n\n" + "\n".join(f"- {w}" for w in res["fold_warnings"]))
    with tabs[8]:
        # Compare sensor pipelines using the correct artifact folder.
        # The selected variant belongs to the currently selected sensor only.
        sens = trained_sensors(ctx.source)
        rows = []
        skipped = []
        for s in sens:
            variant_for_sensor = ctx.variant if s == ctx.sensor else None
            store = ArtifactStore(ctx.source, s, variant=variant_for_sensor)
            if not store.is_trained():
                # If the other sensor has no base artifacts, use its first trained variant.
                from src.models.artifacts import list_variants
                available_variants = list_variants(ctx.source, s)
                if available_variants:
                    store = ArtifactStore(ctx.source, s, variant=available_variants[0])
                else:
                    skipped.append(s)
                    continue
            try:
                rs = store.results()
                b = rs["models"][rs["best_model"]]
                rows.append({
                    "sensor": s,
                    "artifact variant": store.variant or "default",
                    "selected model": b["display"],
                    "test participants": ", ".join(rs["split"]["test_subjects"]),
                    "test stress recall": b["test_at_threshold"]["stress_recall"],
                    "test stress precision": b["test_at_threshold"]["stress_precision"],
                    "test macro F1": b["test_at_threshold"]["macro_f1"],
                    "dev stress recall": b["dev_oof_at_threshold"]["stress_recall"],
                })
            except (FileNotFoundError, KeyError, ValueError) as exc:
                skipped.append(f"{s} ({exc})")
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True)
        else:
            st.info("No complete model evaluation artifacts were found for the available sensor pipelines.")
        if skipped:
            st.caption("Skipped pipelines without complete evaluation artifacts: " + ", ".join(skipped))
        if len(sens) < 2:
            st.info("Train both pipelines (default) to compare wrist and chest.")
        st.caption("Chest is experimental; wrist and chest use different sensors, sampling rates and features and are never combined.")
