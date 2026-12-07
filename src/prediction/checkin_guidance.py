"""Transparent rule-based next-step suggestions for personal check-ins."""
from __future__ import annotations


def suggest_next_steps(sleep_hours: float, sleep_quality: str, workload: int, caffeine: int,
                      energy: int, stress_today: int, main_pressure: str) -> list[str]:
    """Generate practical prompts from self-reported context; not a trained prediction."""
    notes: list[str] = []
    if sleep_hours < 6 or sleep_quality == "Poor":
        notes.append("Your sleep snapshot suggests recovery may need attention. If possible, protect a consistent wind-down and sleep opportunity tonight.")
    if workload >= 4:
        notes.append("Your workload feels high. Choose one important next action, make it small, and take a short break after it.")
    if caffeine >= 3:
        notes.append("You reported several caffeinated drinks. Consider spacing them out and avoiding caffeine close to bedtime.")
    if energy <= 2:
        notes.append("Your energy is low. Reduce the size of the next task and include food, water, and a brief movement or rest break.")
    if stress_today >= 7:
        notes.append("You rated today's stress as high. Pause for a few slow breaths and consider contacting someone supportive if you feel overwhelmed.")
    if not notes:
        notes.append("Your snapshot does not flag one obvious pressure point. Keep a manageable pace and notice what helps you feel steady.")
    if main_pressure and main_pressure != "Nothing specific / not sure":
        notes.append(f"You selected **{main_pressure.lower()}** as the main pressure. Try writing down the part you can influence today.")
    return notes
