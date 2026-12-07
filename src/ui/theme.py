"""Single, accessible light theme and Plotly styling for the Streamlit UI."""
from __future__ import annotations

from pathlib import Path
import streamlit as st

PALETTES = {
    "light": {
        "bg": "#F7F9F8", "surface": "#FFFFFF", "surface2": "#EEF3F1",
        "text": "#23313A", "muted": "#5D6D75", "border": "#DCE5E2",
        "primary": "#28796F", "primary_soft": "#E5F2EF", "sidebar": "#FFFFFF",
    }
}
CLASS_COLORS = {"Baseline": "#527FA0", "Stress": "#C64D54", "Amusement": "#C28A25"}
RISK_COLORS = {"LOW": "#27805E", "ELEVATED": "#B77916", "HIGH": "#C64D54"}


def inject_css(theme: str = "light") -> None:
    css_path = Path(__file__).resolve().parents[2] / "assets" / "styles" / "app.css"
    try:
        stylesheet = css_path.read_text(encoding="utf-8")
    except OSError:
        stylesheet = ""
    st.markdown(f"<style>{stylesheet}</style>", unsafe_allow_html=True)


def style_figure(fig, theme: str = "light", height: int | None = None):
    p = PALETTES["light"]
    fig.update_layout(
        template="plotly_white", paper_bgcolor=p["bg"], plot_bgcolor=p["surface"],
        font=dict(color=p["text"], family='Inter, "Segoe UI", Arial, sans-serif', size=12),
        margin=dict(l=44, r=24, t=48, b=48),
        legend=dict(orientation="h", y=-0.22, font=dict(color=p["text"])),
        title=dict(font=dict(color=p["text"], size=15)),
    )
    if height:
        fig.update_layout(height=height)
    fig.update_xaxes(gridcolor=p["border"], linecolor=p["border"], tickfont=dict(color=p["muted"]),
                     title_font=dict(color=p["muted"]), zerolinecolor=p["border"])
    fig.update_yaxes(gridcolor=p["border"], linecolor=p["border"], tickfont=dict(color=p["muted"]),
                     title_font=dict(color=p["muted"]), zerolinecolor=p["border"])
    return fig
