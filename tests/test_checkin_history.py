from src.prediction import checkin_history as history


def test_opt_in_checkin_history_round_trip_and_clear(tmp_path, monkeypatch):
    monkeypatch.setattr(history.config, "DATA_DIR", tmp_path)
    entry = {
        "timestamp": "2026-11-30T10:20:30+05:30", "score": 52.5, "today": 6,
        "sleep": 5.5, "quality": "Fair", "energy": 2, "workload": 4,
        "caffeine": 2, "pressure": "Studies or deadlines",
        "answers": [3] * 10, "notes": ["private note"],
    }
    path = history.save_checkin(entry)
    assert path.exists()
    df = history.read_checkins()
    assert len(df) == 1
    assert float(df.iloc[0]["strain_percent"]) == 52.5
    assert "answers" not in df.columns
    assert "notes" not in df.columns
    history.clear_checkins()
    assert history.read_checkins().empty
