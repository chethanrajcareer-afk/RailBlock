"""Verify Patha's saved-data answers and Streamlit session behavior."""

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.components import patha


@pytest.fixture
def sample_data(monkeypatch: pytest.MonkeyPatch) -> pd.DataFrame:
    tasks = pd.DataFrame([
        {"task_id": "MT0001", "section_id": "SEC001", "department": "Engineering", "task_type": "repair"},
        {"task_id": "MT0002", "section_id": "SEC002", "department": "Traction", "task_type": "inspection"},
    ])
    schedule = pd.DataFrame([{
        "task_id": "MT0001", "section_id": "SEC001", "department": "Engineering",
        "block_window_id": "BW1", "scheduled_start": "2026-01-08T10:00:00",
        "scheduled_end": "2026-01-08T11:00:00",
    }])
    monkeypatch.setattr(patha, "load_planning_outputs", lambda: {"schedule": schedule})
    return tasks


def test_saved_schedule_and_unscheduled_lookups(sample_data: pd.DataFrame) -> None:
    result = patha.answer_question("scheduled on 2026-01-08", sample_data)
    assert "1 task starts" in result["text"]
    assert result["rows"][0]["task_id"] == "MT0001"
    assert "Source" not in result["text"] and "schedule" in result["source"].lower()
    missing = patha.answer_question("show unscheduled work", sample_data)
    assert missing["rows"][0]["task_id"] == "MT0002"
    assert "does not establish why" in missing["text"]
    assert "not included" in patha.answer_question("status of MT0002", sample_data)["text"]
    assert "not found" in patha.answer_question("status of MT9999", sample_data)["text"]


def test_patha_does_not_invent_or_ignore_important_qualifiers(sample_data: pd.DataFrame) -> None:
    assert "don't have live" in patha.answer_question("what is scheduled now?", sample_data)["text"]
    assert "can't determine why" in patha.answer_question("why was MT0002 not scheduled?", sample_data)["text"]
    assert "invalid" in patha.answer_question("scheduled on 2026-02-30", sample_data)["text"]
    assert "isn't supported" in patha.answer_question("show unscheduled Engineering work", sample_data)["text"]
    assert "isn't supported" in patha.answer_question("scheduled on 2026-01-08 before 10:00", sample_data)["text"]
    assert "does not run the solver" in patha.answer_question("what-if analysis", sample_data)["text"]
    assert "does not use an LLM" in patha.answer_question("hello", sample_data)["text"]


def test_patha_handles_missing_schedule(sample_data: pd.DataFrame, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail():
        raise FileNotFoundError("missing")
    monkeypatch.setattr(patha, "load_planning_outputs", fail)
    assert "unavailable" in patha.answer_question("status of MT0001", sample_data)["text"]


def test_chat_is_available_across_views_and_can_be_cleared() -> None:
    app_path = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=30).run()
    assert not app.exception
    app.chat_input(key="patha_input").set_value("What-if analysis").run()
    assert not app.exception
    assert "does not run the solver" in app.session_state["patha_messages"][-1]["text"]
    app.radio[0].set_value("🧪 What-If Analysis").run()
    assert not app.exception
    assert len(app.session_state["patha_messages"]) == 2
    app.button(key="patha_clear").click().run()
    assert not app.exception
    assert app.session_state["patha_messages"] == []
