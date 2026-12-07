"""Standalone, project-created self-report check-in.

This is not a validated psychometric instrument and is not trained on WESAD.
It is deliberately kept separate from the physiological ML predictor.
"""
from __future__ import annotations

from dataclasses import dataclass

# Past 7 days; response options are coded 0-3 (higher = more frequent).
QUESTIONS: tuple[str, ...] = (
    "I felt overwhelmed by the things I had to handle.",
    "I found it difficult to relax after a demanding day.",
    "I felt tense or on edge.",
    "Small problems felt harder to manage than usual.",
    "I had difficulty switching off worrying thoughts.",
    "I felt that I had enough control over my daily tasks.",
    "I felt mentally exhausted by the end of the day.",
    "I had trouble concentrating because of pressure or worry.",
    "I felt able to cope with the demands placed on me.",
    "I felt calm during at least some part of most days.",
)

# Positive coping/calm items are reverse-scored.
REVERSE_SCORED = frozenset({5, 8, 9})
OPTIONS = (
    "Never (0)",
    "Rarely (1)",
    "Sometimes (2)",
    "Often / almost always (3)",
)


@dataclass(frozen=True)
class SelfReportResult:
    raw_total: int
    max_total: int
    score_percent: float
    band: str
    interpretation: str


def score_responses(responses: list[int] | tuple[int, ...]) -> SelfReportResult:
    """Score 10 response values in [0, 3]; returns transparent descriptive bands."""
    if len(responses) != len(QUESTIONS):
        raise ValueError(f"Please answer all {len(QUESTIONS)} questions.")
    if any(type(v) is not int or v not in range(4) for v in responses):
        raise ValueError("Each answer must be an integer from 0 to 3.")

    adjusted = [3 - value if i in REVERSE_SCORED else value
                for i, value in enumerate(responses)]
    total = sum(adjusted)
    maximum = 3 * len(QUESTIONS)
    percent = 100.0 * total / maximum
    if percent < 33.333333:
        band = "Lower self-reported strain"
        interpretation = (
            "Your answers indicate relatively fewer stress-related experiences "
            "during the past 7 days."
        )
    elif percent < 66.666667:
        band = "Moderate self-reported strain"
        interpretation = (
            "Your answers indicate a noticeable amount of stress-related "
            "experiences during the past 7 days."
        )
    else:
        band = "Higher self-reported strain"
        interpretation = (
            "Your answers indicate frequent stress-related experiences during "
            "the past 7 days. Consider support, rest, and practical coping steps."
        )
    return SelfReportResult(total, maximum, round(percent, 1), band, interpretation)
