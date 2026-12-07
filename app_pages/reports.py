"""Page 7 - Risk Reports and prediction history."""
from __future__ import annotations

import base64
from pathlib import Path

import pandas as pd
import streamlit as st

import config
from src.reporting.builder import build_report_data
from src.reporting.identifiers import identifier_warning, sanitize_identifier
from src.reporting.pdf_report import generate_report, new_report_id
from src.ui.components import disclaimer, not_trained_panel, page_header, synthetic_banner
from src.ui.state import get_features, get_history


def _make(ctx, pred, sample_id: str, risk) -> Path:
    data = build_report_data(ctx.predictor, pred, sample_id, risk)
    path = config.REPORTS_DIR / f"{data['report_id']}.pdf"
    generate_report(path, data)
    get_history().add_report(report_id=data["report_id"], sample_id=sample_id, sensor=ctx.sensor, model=data["model_name"],
                             data_source=data["data_source"], overall_risk=data["summary"]["overall_risk"], path=path)
    return path


def _preview(path: Path) -> None:
    b64 = base64.b64encode(path.read_bytes()).decode()
    st.markdown(f'<iframe src="data:application/pdf;base64,{b64}" width="100%" height="700" type="application/pdf"></iframe>', unsafe_allow_html=True)


def render(ctx) -> None:
    page_header("Your reports", "Download a PDF of a wearable analysis or review reports created in this app session history.")
    disclaimer()
    db = get_history()
    pr = ctx.predictor
    if pr is not None and pr.is_synthetic:
        synthetic_banner()
    tab_new, tab_hist, tab_sample = st.tabs(["New report", "History", "Sample report"])

    with tab_new:
        last = st.session_state.get("last_prediction")
        if pr is None:
            not_trained_panel(ctx.sensor, ctx.source)
        elif not last or last["sensor"] != ctx.sensor:
            st.info("Run a prediction on the **Stress Prediction** page first. The report is built from that actual result.")
        else:
            s = last["summary"]
            st.write(f"Latest analysis: **{last['sample_id']}** - {s['n_windows']} windows, overall risk **{s['overall_risk']}**, "
                     f"model {pr.model_display(last['model'])}.")
            sid = st.text_input("Sample label on the report (not a name or ID number)", last["sample_id"], max_chars=64,
                                help="Printed in the PDF exactly as entered; the application does not anonymise it.")
            if identifier_warning(sid):
                st.warning(identifier_warning(sid))
            sid = sanitize_identifier(sid)
            if st.button("Generate PDF report", type="primary"):
                try:
                    st.session_state["last_report"] = _make(ctx, last["pred"], sid, ctx.risk)
                except ValueError as exc:
                    st.error(f"Report could not be generated: {exc}")
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Report generation failed unexpectedly: {exc}")
            rp = st.session_state.get("last_report")
            if rp and Path(rp).exists():
                st.success(f"Report created: {Path(rp).name}")
                st.download_button("Download PDF", Path(rp).read_bytes(), file_name=Path(rp).name, mime="application/pdf")
                with st.expander("Preview"):
                    _preview(Path(rp))

    with tab_hist:
        st.markdown("#### Prediction history")
        ph = db.predictions()
        if ph.empty:
            st.caption("No predictions yet.")
        else:
            st.dataframe(ph, hide_index=True)
            st.download_button("Download history (CSV)", ph.to_csv(index=False).encode(), file_name="prediction_history.csv")
        st.markdown("#### Generated reports")
        rh = db.reports()
        if rh.empty:
            st.caption("No reports yet.")
        for _, r in rh.iterrows():
            p = Path(r["path"])
            c1, c2 = st.columns([4, 1])
            c1.write(f"**{r['report_id']}** - {r['sample_id']} - {r['overall_risk']} - {r['created_at']}" + (" - SYNTHETIC" if r["data_source"] == "synthetic" else ""))
            if p.exists():
                c2.download_button("PDF", p.read_bytes(), file_name=p.name, mime="application/pdf", key=f"dl_{r['report_id']}")
        with st.expander("Clear history"):
            if st.checkbox("I understand this deletes the history entries (PDF files stay on disk)"):
                if st.button("Clear history"):
                    db.clear(); st.rerun()

    with tab_sample:
        st.write("Builds a real report from the model's predictions on a **held-out test participant**, so you can see the format without uploading anything.")
        if pr is None:
            not_trained_panel(ctx.sensor, ctx.source)
        else:
            feats = get_features(ctx.source, ctx.sensor, ctx.variant)
            held = pr.meta["split"]["test_subjects"]
            sid = st.selectbox("Held-out participant", held)
            if feats is not None and st.button("Generate sample report"):
                pred = pr.predict_features(feats[feats["subject"] == sid], risk=ctx.risk)
                path = _make(ctx, pred, f"{sid} (held-out sample)", ctx.risk)
                st.download_button("Download sample report", path.read_bytes(), file_name=path.name, mime="application/pdf")
                with st.expander("Preview", expanded=True):
                    _preview(path)
