"""Professional PDF risk report (ReportLab; charts are drawn with reportlab.graphics, no extra deps).

``generate_report`` renders exactly the data it is given - callers pass real prediction output.
"""
from __future__ import annotations

import math
import uuid
from datetime import datetime
from xml.sax.saxutils import escape
from pathlib import Path
from typing import Any

from reportlab.graphics.charts.barcharts import HorizontalBarChart
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

import config

NAVY, TEAL, GREY = colors.HexColor("#0F2A47"), colors.HexColor("#1F8A8A"), colors.HexColor("#5B6B7B")
RISK_COLORS = {"LOW": colors.HexColor("#2E9E6B"), "ELEVATED": colors.HexColor("#E0A200"), "HIGH": colors.HexColor("#D64545")}
_ss = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=_ss["BodyText"], fontSize=9.5, leading=13)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=8, leading=10.5, textColor=GREY)
H2 = ParagraphStyle("h2", parent=_ss["Heading2"], fontSize=13, textColor=NAVY, spaceBefore=10, spaceAfter=4)
TITLE = ParagraphStyle("title", parent=_ss["Title"], fontSize=19, textColor=colors.white, alignment=0, leading=23)
CENTER = ParagraphStyle("center", parent=BODY, alignment=TA_CENTER)


def _esc(text: Any) -> str:
    """Escape text for ReportLab Paragraph markup (user-controlled strings must never be parsed as markup)."""
    return escape(_t(text))


def _t(text: Any) -> str:
    """Standard PDF fonts lack the Greek mu glyph; use ASCII 'u' for micro."""
    return str(text).replace("\u03bc", "u").replace("\u00b5", "u")


def new_report_id() -> str:
    return "WSR-" + datetime.now().strftime("%Y%m%d") + "-" + uuid.uuid4().hex[:6].upper()


_DATA_SOURCES = ("wesad", "synthetic")


def _num(x: Any, name: str, lo: float | None = None, hi: float | None = None) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise ValueError(f"Report field '{name}' must be a number, got {x!r}.") from None
    if not math.isfinite(v) or (lo is not None and v < lo) or (hi is not None and v > hi):
        raise ValueError(f"Report field '{name}' is out of range: {x!r}.")
    return v


def validate_report_data(data: dict[str, Any]) -> None:
    """Validate every field the PDF uses; raises ``ValueError`` naming the offending field."""
    for k in ("report_id", "sample_id", "sensor", "model_name", "data_source", "threshold", "summary", "windows", "risk_config"):
        if k not in data:
            raise ValueError(f"Report data is missing '{k}'.")
    if data["data_source"] not in _DATA_SOURCES:
        raise ValueError(f"data_source must be one of {_DATA_SOURCES}.")
    if data["sensor"] not in config.SENSORS:
        raise ValueError(f"sensor must be one of {config.SENSORS}.")
    _num(data["threshold"], "threshold", 0, 1)
    rc = data["risk_config"]
    for k in ("elevated", "high"):
        if k not in rc:
            raise ValueError(f"risk_config is missing '{k}'.")
    if not 0 < _num(rc["elevated"], "risk_config.elevated", 0, 1) < _num(rc["high"], "risk_config.high", 0, 1) < 1:
        raise ValueError("risk_config must satisfy 0 < elevated < high < 1.")
    s = data["summary"]
    for k in ("n_windows", "mean_stress_prob", "max_stress_prob", "overall_risk", "class_counts"):
        if k not in s:
            raise ValueError(f"summary is missing '{k}'.")
    if s["overall_risk"] not in config.RISK_LABELS:
        raise ValueError(f"summary.overall_risk must be one of {config.RISK_LABELS}, got {s['overall_risk']!r}.")
    _num(s["mean_stress_prob"], "summary.mean_stress_prob", 0, 1)
    _num(s["max_stress_prob"], "summary.max_stress_prob", 0, 1)
    if not isinstance(s["class_counts"], dict) or not set(s["class_counts"]) <= set(config.CLASS_NAMES):
        raise ValueError("summary.class_counts must map class names to counts.")
    wins = data["windows"]
    if not isinstance(wins, list) or not wins:
        raise ValueError("windows must be a non-empty list: a report needs at least one analysed window.")
    if int(s["n_windows"]) != len(wins):
        raise ValueError(f"summary.n_windows ({s['n_windows']}) does not match the number of windows ({len(wins)}).")
    for i, w in enumerate(wins):
        for k in ("window_start_s", "p_stress", "predicted_class", "risk_category"):
            if k not in w:
                raise ValueError(f"windows[{i}] is missing '{k}'.")
        _num(w["window_start_s"], f"windows[{i}].window_start_s", 0)
        _num(w["p_stress"], f"windows[{i}].p_stress", 0, 1)
        if w["risk_category"] not in config.RISK_LABELS:
            raise ValueError(f"windows[{i}].risk_category must be one of {config.RISK_LABELS}.")
        if w["predicted_class"] not in config.CLASS_NAMES:
            raise ValueError(f"windows[{i}].predicted_class must be one of {config.CLASS_NAMES}.")
    if data.get("effect_unit", "pp") not in ("pp", "log-odds"):
        raise ValueError("effect_unit must be 'pp' or 'log-odds'.")
    for i, t in enumerate(data.get("top_features") or []):
        if data.get("effect_unit") == "log-odds" and "effect" not in t:
            raise ValueError(f"top_features[{i}] needs 'effect' when effect_unit is 'log-odds'.")
        for k in ("label", "value", "typical_value", "contribution", *(("effect",) if "effect" in t else ())):
            if k not in t:
                raise ValueError(f"top_features[{i}] is missing '{k}'.")
            if k != "label":
                _num(t[k], f"top_features[{i}].{k}")
    for name in ("signal_summary", "model_info"):
        for i, item in enumerate(data.get(name) or []):
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError(f"{name}[{i}] must be a (label, value) pair.")


def _kv_table(rows: list[tuple[str, str]], col_widths=(55 * mm, 115 * mm)) -> Table:
    t = Table([[Paragraph(f"<b>{_esc(k)}</b>", BODY), Paragraph(_esc(v), BODY)] for k, v in rows], colWidths=col_widths)
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#D5DCE3")),
                           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    return t


def _timeline_chart(starts: list[float], probs: list[float], elevated: float, high: float) -> Drawing:
    d = Drawing(170 * mm, 62 * mm)
    lp = LinePlot()
    lp.x, lp.y, lp.width, lp.height = 28, 22, 440, 130
    x0, x1 = (min(starts), max(starts)) if len(starts) > 1 else (0, 1)
    if x1 == x0:
        x1 = x0 + 1
    lp.data = [list(zip(starts, probs)), [(x0, elevated), (x1, elevated)], [(x0, high), (x1, high)]]
    lp.lines[0].strokeColor, lp.lines[0].strokeWidth = NAVY, 1.6
    lp.lines[1].strokeColor, lp.lines[1].strokeDashArray = RISK_COLORS["ELEVATED"], (3, 2)
    lp.lines[2].strokeColor, lp.lines[2].strokeDashArray = RISK_COLORS["HIGH"], (3, 2)
    lp.yValueAxis.valueMin, lp.yValueAxis.valueMax, lp.yValueAxis.valueStep = 0, 1, 0.25
    lp.xValueAxis.valueMin, lp.xValueAxis.valueMax = x0, x1
    lp.xValueAxis.labels.fontSize = lp.yValueAxis.labels.fontSize = 7
    d.add(lp)
    d.add(String(28, 160, "Model stress score per window (dashed: ELEVATED / HIGH boundaries)", fontSize=8, fillColor=GREY))
    d.add(String(250, 4, "window start (s)", fontSize=7, fillColor=GREY))
    return d


def _effect(t: dict[str, Any], unit: str) -> float:
    """Displayed effect of one feature: percentage points of the stress score, or log-odds when the score is saturated."""
    return float(t["effect"]) if unit == "log-odds" else float(t["contribution"]) * 100.0


def _contrib_chart(items: list[dict[str, Any]], unit: str = "pp") -> Drawing:
    items = items[:8][::-1]  # bottom-to-top
    d = Drawing(170 * mm, 62 * mm)
    bc = HorizontalBarChart()
    bc.x, bc.y, bc.width, bc.height = 175, 18, 280, 130
    vals = [_effect(i, unit) for i in items]
    bc.data = [vals]
    lim = max(5.0, max(abs(v) for v in vals) * 1.15) if vals else 5.0
    bc.valueAxis.valueMin, bc.valueAxis.valueMax = -lim, lim
    bc.valueAxis.labels.fontSize = 7
    bc.categoryAxis.categoryNames = [(_t(i["label"])[:34] + "...") if len(i["label"]) > 36 else _t(i["label"]) for i in items]
    bc.categoryAxis.labels.fontSize = 6.5
    bc.categoryAxis.labels.boxAnchor, bc.categoryAxis.labels.dx = "e", -4
    bc.categoryAxis.joinAxisMode, bc.categoryAxis.joinAxisPos = "value", 0
    for k, v in enumerate(vals):
        bc.bars[(0, k)].fillColor = RISK_COLORS["HIGH"] if v > 0 else RISK_COLORS["LOW"]
    d.add(bc)
    d.add(String(175, 154, "Effect on stress " + ("log-odds" if unit == "log-odds" else "score (percentage points)") + ": red raises, green lowers", fontSize=8, fillColor=GREY))
    return d


def _on_page(canvas, doc) -> None:  # footer
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(GREY)
    canvas.drawString(18 * mm, 10 * mm, f"{config.PROJECT_TITLE} | {config.SIH_PROBLEM_ID} | Experimental - not a medical diagnosis")
    canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
    canvas.restoreState()


def generate_report(path: str | Path, data: dict[str, Any]) -> Path:
    """Write the PDF to ``path``.

    Required ``data`` keys: report_id, sample_id, sensor, model_name, data_source ("wesad"|"synthetic"),
    threshold, summary{n_windows, mean_stress_prob, max_stress_prob, overall_risk, class_counts},
    windows[list of {window_start_s, p_stress, predicted_class, risk_category}], risk_config{elevated, high}.
    Optional: top_features[list of {feature, label, value, typical_value, contribution}], explanation[list[str]],
    signal_summary[list[(label, value)]], model_info[list[(label, value)]], confidence_text.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    validate_report_data(data)
    s = data["summary"]
    risk = s["overall_risk"]
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=14 * mm, bottomMargin=18 * mm,
                            title=f"{config.PROJECT_TITLE} - {data['report_id']}", author=config.PROJECT_TITLE)
    story: list[Any] = []
    head = Table([[Paragraph(config.PROJECT_TITLE, TITLE)],
                  [Paragraph(f"<font color='white'>Stress-Pattern Risk Report | {config.SIH_EVENT} | Problem ID {config.SIH_PROBLEM_ID}</font>", BODY)]],
                 colWidths=[174 * mm])
    head.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), NAVY), ("LEFTPADDING", (0, 0), (-1, -1), 10),
                              ("TOPPADDING", (0, 0), (0, 0), 10), ("BOTTOMPADDING", (0, -1), (-1, -1), 10)]))
    story += [head, Spacer(1, 6)]
    if data["data_source"] == "synthetic":
        warn = Table([[Paragraph("<b>SYNTHETIC DEMO MODEL.</b> This report was produced with a model trained on synthetic data. "
                                 "It is NOT based on WESAD and has no scientific or health meaning.", BODY)]], colWidths=[174 * mm])
        warn.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FDE8E8")), ("BOX", (0, 0), (-1, -1), 1, RISK_COLORS["HIGH"]),
                                  ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
        story += [warn, Spacer(1, 6)]
    story.append(_kv_table([
        ("Report ID", data["report_id"]), ("Generated", data.get("generated_at") or datetime.now().strftime("%Y-%m-%d %H:%M")),
        ("Sample label (as entered by the user)", data["sample_id"]), ("Sensor configuration", f"{data['sensor']}-worn sensor pipeline"),
        ("Model", f"{data['model_name']} (stress threshold {data['threshold']:.2f})"),
    ]))
    # ---- headline
    badge = Table([[Paragraph("<b>Project-defined risk category</b>", CENTER), Paragraph("<b>Mean stress score</b>", CENTER),
                    Paragraph("<b>Peak stress score</b>", CENTER)],
                   [Paragraph(f"<font size=16 color='white'><b>{risk}</b></font>", CENTER),
                    Paragraph(f"<font size=16><b>{s['mean_stress_prob']:.0%}</b></font>", CENTER),
                    Paragraph(f"<font size=16><b>{s['max_stress_prob']:.0%}</b></font>", CENTER)]], colWidths=[58 * mm] * 3)
    badge.setStyle(TableStyle([("BACKGROUND", (0, 1), (0, 1), RISK_COLORS[risk]), ("BOX", (0, 0), (-1, -1), 0.5, GREY),
                               ("INNERGRID", (0, 0), (-1, -1), 0.25, GREY), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                               ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    counts = ", ".join(f"{_esc(k)}: {v}" for k, v in s["class_counts"].items())
    story += [Spacer(1, 8), badge, Spacer(1, 4),
              Paragraph(f"<b>Windows analysed:</b> {s['n_windows']} &nbsp; | &nbsp; <b>Predicted physiological state per window:</b> {counts}. "
                        f"{_esc(data.get('confidence_text', ''))}", BODY)]
    # ---- timeline
    wins = data["windows"]
    if wins:
        story += [Paragraph("Risk timeline", H2),
                  _timeline_chart([w["window_start_s"] for w in wins], [w["p_stress"] for w in wins],
                                  data["risk_config"]["elevated"], data["risk_config"]["high"])]
    # ---- explanation
    top = data.get("top_features") or []
    if top:
        block = [Paragraph("What drove this result", H2)]
        for line in data.get("explanation") or []:
            block.append(Paragraph("&bull; " + _esc(line), BODY))
        unit = data.get("effect_unit", "pp")
        block += [Spacer(1, 4), _contrib_chart(top, unit)]
        rows = [["Feature", "Value", "Typical", "Effect (log-odds)" if unit == "log-odds" else "Effect (pp)"]] + [
            [Paragraph(_esc(t["label"]), SMALL), f"{t['value']:.3g}", f"{t['typical_value']:.3g}", f"{_effect(t, unit):+.2f}" if unit == "log-odds" else f"{_effect(t, unit):+.1f}"] for t in top[:8]]
        tt = Table(rows, colWidths=[95 * mm, 24 * mm, 24 * mm, 27 * mm])
        tt.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                                ("FONTSIZE", (0, 0), (-1, -1), 8), ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#C5CED8")),
                                ("ALIGN", (1, 0), (-1, -1), "RIGHT")]))
        story.append(KeepTogether(block))   # heading, bullets and chart stay on one page
        story += [Spacer(1, 4), tt, Paragraph("Explanation of the fitted model's behaviour for the highest-scoring window; "
                                              "feature influence is not evidence of physiological cause.", SMALL)]
    # ---- signal summary & model info
    if data.get("signal_summary"):
        story += [Paragraph("Physiological signal summary", H2), _kv_table([(_t(k), v) for k, v in data["signal_summary"]])]
    if data.get("model_info"):
        story += [Paragraph("Model information", H2), _kv_table([(k, v) for k, v in data["model_info"]])]
    # ---- interpretation & limitations
    story += [Paragraph("Interpretation", H2),
              Paragraph("The model compares physiological features of each analysis window with patterns it learned from the training "
                        "participants and outputs a score for the 'stress' class. The risk category maps that score to LOW / ELEVATED / HIGH using "
                        f"project-defined cut-offs ({data['risk_config']['elevated']:.2f} / {data['risk_config']['high']:.2f}); these are not clinical thresholds. "
                        "The score is a model output, not a calibrated probability that a person is stressed.", BODY),
              Paragraph("Limitations", H2),
              Paragraph(f"Trained on a small laboratory dataset ({data.get('n_training_participants', 'few')} participants in this training run) with induced stress; "
                        "results may not transfer to everyday settings, other devices or other people. Motion and sensor artefacts can distort features. "
                        "Participant-independent evaluation reduces, but does not remove, optimistic bias.", BODY),
              Paragraph("The sample label above is exactly what the user typed; this application does not anonymise it. Do not enter names or ID numbers.", SMALL),
              Spacer(1, 6)]
    box = Table([[Paragraph("<b>Disclaimer.</b> " + config.DISCLAIMER, SMALL)]], colWidths=[174 * mm])
    box.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.75, NAVY), ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F3F6F9")),
                             ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story.append(box)
    doc.build(story, onFirstPage=_on_page, onLaterPages=_on_page)
    return path
