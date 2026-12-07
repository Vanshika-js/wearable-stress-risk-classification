from src.prediction.checkin_guidance import suggest_next_steps


def test_high_workload_and_low_sleep_are_reflected():
    notes = suggest_next_steps(4.5, "Poor", 5, 1, 2, 8, "Studies or deadlines")
    joined = " ".join(notes).lower()
    assert "sleep" in joined
    assert "workload" in joined
    assert "energy" in joined
    assert "stress" in joined
    assert "studies or deadlines" in joined


def test_neutral_context_gives_non_alarmist_suggestion():
    notes = suggest_next_steps(8, "Good", 2, 1, 4, 2, "Nothing specific / not sure")
    assert len(notes) == 1
    assert "manageable pace" in notes[0]
