"""Guided, user-facing personal check-in (self-report + context, not WESAD ML)."""
from __future__ import annotations

from datetime import datetime
import streamlit as st
import pandas as pd

from src.prediction.self_report import QUESTIONS, OPTIONS, score_responses
from src.prediction.checkin_guidance import suggest_next_steps
from src.prediction.checkin_history import read_checkins, save_checkin, clear_checkins
from src.ui.theme import style_figure
import plotly.express as px
from src.ui.components import disclaimer, page_header


def render(ctx) -> None:
    page_header("Your personal check-in", "A short reflection on how you feel, what is affecting you, and one practical next step.")
    disclaimer()
    st.markdown("This page combines your own answers with a few context details. **It does not use the WESAD-trained model** and does not diagnose or predict a medical condition. The wearable model is a separate analysis of sensor signals.")

    with st.form("personal_checkin_v2", clear_on_submit=False):
        st.markdown("#### Today’s snapshot")
        c1, c2, c3 = st.columns(3)
        sleep_hours = c1.slider("Sleep last night (hours)", 0.0, 12.0, 7.0, 0.5)
        sleep_quality = c2.select_slider("Sleep quality", options=["Poor", "Fair", "Good", "Very good"], value="Good")
        energy = c3.slider("Energy right now", 1, 5, 3, help="1 = very low, 5 = very good")
        c4, c5, c6 = st.columns(3)
        workload = c4.slider("How demanding does today feel?", 1, 5, 3, help="1 = manageable, 5 = overwhelming")
        caffeine = c5.number_input("Caffeinated drinks today", min_value=0, max_value=12, value=1)
        stress_today = c6.slider("Stress right now (your own rating)", 0, 10, 3, help="0 = none, 10 = highest you can imagine")
        main_pressure = st.selectbox("What is weighing on you most?", [
            "Nothing specific / not sure", "Studies or deadlines", "Work or responsibilities",
            "Relationships or family", "Health or physical discomfort", "Money or practical concerns",
            "Uncertainty / too many things at once", "Something else"])

        st.divider()
        st.markdown("#### How have the past 7 days felt?")
        st.caption("Choose the response that best matches each statement. This is a project-created reflection questionnaire, not a validated psychological scale.")
        answers = []
        for i, question in enumerate(QUESTIONS):
            choice = st.radio(f"{i + 1}. {question}", OPTIONS, index=None, key=f"personal_q_{i}", horizontal=True)
            answers.append(None if choice is None else OPTIONS.index(choice))
        submitted = st.form_submit_button("Show my check-in", type="primary", use_container_width=True)

    if submitted:
        if any(v is None for v in answers):
            st.warning("Please answer all 10 reflection statements to calculate the summary.")
        else:
            scored = score_responses([int(v) for v in answers])
            notes = suggest_next_steps(sleep_hours, sleep_quality, int(workload), int(caffeine), int(energy), int(stress_today), main_pressure)
            # The form owns the key "personal_checkin_v2". Store its result
            # separately to avoid Streamlit's widget-key mutation exception.
            st.session_state["personal_checkin_result_v2"] = {
                "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
                "score": scored.score_percent, "band": scored.band, "interpretation": scored.interpretation,
                "raw": scored.raw_total, "max": scored.max_total, "today": int(stress_today),
                "sleep": float(sleep_hours), "quality": sleep_quality, "energy": int(energy),
                "workload": int(workload), "caffeine": int(caffeine), "pressure": main_pressure,
                "notes": notes, "answers": [int(v) for v in answers],
            }

    result = st.session_state.get("personal_checkin_result_v2")
    if result:
        st.divider()
        st.markdown("### Your check-in summary")
        a, b, c = st.columns(3)
        a.metric("7-day self-reported strain", f"{result['score']:.0f}%")
        b.metric("Today’s stress rating", f"{result['today']}/10")
        c.metric("Sleep snapshot", f"{result['sleep']:g} h", result["quality"])
        st.subheader(result["band"])
        st.write(result["interpretation"])
        st.progress(result["score"] / 100)
        st.markdown("#### A practical next step")
        for note in result["notes"]:
            st.write("• " + note)
        st.caption(f"Transparent questionnaire score: {result['raw']}/{result['max']}. Context suggestions are simple rules based on the details you entered—not a trained prediction.")
        saved_key = "checkin_saved_" + result["timestamp"]
        if not st.session_state.get(saved_key, False):
            st.caption("Optional: save a compact summary locally on this computer to view your own trend. No raw questionnaire answers are saved.")
            if st.button("Save this summary to my local history", key="save_checkin_local", type="secondary"):
                save_checkin(result)
                st.session_state[saved_key] = True
                st.success("Saved locally. You can delete this history below.")
        else:
            st.success("This check-in summary is saved in your local history.")
        def go_to_wearable_analysis():
            st.session_state["primary_nav"] = "Wearable Analysis"

        st.button(
            "Continue to wearable signal analysis",
            type="secondary",
            on_click=go_to_wearable_analysis,
        )
    else:
        st.info("Complete the form to see your personal reflection summary.")

    history = read_checkins()
    if not history.empty:
        st.divider()
        st.markdown("### Your saved check-in trend")
        history["timestamp"] = pd.to_datetime(history["timestamp"], errors="coerce")
        history = history.dropna(subset=["timestamp"]).sort_values("timestamp").tail(30)
        st.caption("Personal reflection only. This trend does not retrain or modify the WESAD model.")
        fig = px.line(history, x="timestamp", y="strain_percent", markers=True,
                      labels={"timestamp": "Date", "strain_percent": "Self-reported strain (%)"},
                      title="Your 7-day self-report score over time")
        st.plotly_chart(style_figure(fig, "light", 300), use_container_width=True)
        fig2 = px.line(history, x="timestamp", y="today_stress", markers=True,
                       labels={"timestamp": "Date", "today_stress": "Your rating (0–10)"},
                       title="Your own stress rating over time")
        st.plotly_chart(style_figure(fig2, "light", 300), use_container_width=True)
        with st.expander("Manage local check-in history"):
            st.download_button("Export my check-in history (CSV)", history.to_csv(index=False).encode(),
                              file_name="my_checkin_history.csv", mime="text/csv")
            confirm_clear = st.checkbox("I understand this permanently deletes the saved check-in CSV")
            if confirm_clear and st.button("Delete local check-in history", type="secondary"):
                clear_checkins()
                st.success("Local check-in history deleted.")
                st.rerun()

    st.markdown("---")
    st.markdown("**Need support?** If stress is persistent, feels unmanageable, or is affecting daily life, consider reaching out to someone you trust or a qualified mental-health professional. If you feel in immediate danger, contact local emergency support.")
