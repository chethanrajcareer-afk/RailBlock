"""Test Patha's read-only tool boundary and Responses API integration offline."""

import json
from pathlib import Path

import pandas as pd
import pytest
import requests
from streamlit.testing.v1 import AppTest

from dashboard.components import patha, patha_llm
import dashboard.utils.output_sources as sources


def args(dataset, **filters):
    return {"dataset": dataset, **{name: filters.get(name) for name in patha_llm.FILTERS}}


@pytest.fixture
def data(monkeypatch):
    tasks = pd.DataFrame([
        {"task_id": "MT0001", "section_id": "SEC001", "department": "Engineering", "task_type": "repair", "criticality": "high"},
        {"task_id": "MT0002", "section_id": "SEC002", "department": "Traction", "task_type": "inspection", "criticality": "medium"},
    ])
    schedule = pd.DataFrame([{
        "task_id": "MT0001", "section_id": "SEC001", "department": "Engineering", "block_window_id": "BW1",
        "scheduled_start": "2026-01-08T10:00:00", "scheduled_end": "2026-01-08T11:00:00",
    }])
    monkeypatch.setattr(patha_llm, "load_planning_outputs", lambda: {"schedule": schedule})
    return tasks


def test_tool_filters_and_rejects_unsupported_arguments(data):
    result = patha_llm.query_saved_data(args("schedule", date="2026-01-08", department="engineering"), data)
    assert result["total_matching"] == 1
    assert result["rows"][0]["task_id"] == "MT0001"
    assert "schedule" in result["source"].lower()
    missing = patha_llm.query_saved_data(args("unscheduled", department="traction"), data)
    assert missing["rows"][0]["task_id"] == "MT0002"
    assert "error" in patha_llm.query_saved_data(args("unscheduled", date="2026-01-08"), data)
    assert "error" in patha_llm.query_saved_data(args("schedule", date="2026-02-30"), data)
    assert "error" in patha_llm.query_saved_data({**args("schedule"), "path": "other.csv"}, data)
    assert "error" in patha_llm.query_saved_data(args("swr_routes", division="other"), data)
    assert "error" in patha_llm.query_saved_data(args("execute_code"), data)


def test_tool_result_is_bounded_and_labels_source(data, monkeypatch):
    large = pd.concat([data.iloc[[1]]] * 25, ignore_index=True)
    large["task_id"] = [f"MT{n:04}" for n in range(100, 125)]
    tasks = pd.concat([data.iloc[[0]], large], ignore_index=True)
    result = patha_llm.query_saved_data(args("unscheduled"), tasks)
    assert result["total_matching"] == 25
    assert len(result["rows"]) == patha_llm.ROW_LIMIT
    assert result["truncated"] is True
    assert "synthetic" in result["source"].lower()


def test_real_bundled_data_sources(monkeypatch, tmp_path):
    monkeypatch.setattr(sources, "LOCAL_OUTPUT_DIR", tmp_path / "no_local_outputs")
    monkeypatch.setattr(patha_llm.what_if, "SUMMARY_FILE", tmp_path / "no_scenarios.csv")
    tasks = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "synthetic" / "maintenance_tasks.csv")
    for name in ("schedule", "unscheduled", "asset_risk", "scenarios", "swr_stations", "swr_routes"):
        result = patha_llm.query_saved_data(args(name), tasks)
        assert "error" not in result, f"{name}: {result}"
        assert result["total_matching"] > 0
        assert result["source"]
    assert "separate" in patha_llm.query_saved_data(args("swr_stations"), tasks)["source"]


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


def test_model_tool_round_trip_uses_read_only_evidence_and_no_storage(data):
    requests_seen = []
    call = {"type": "function_call", "name": "query_saved_data", "call_id": "call_1", "arguments": json.dumps(args("schedule", task_id="MT0001"))}
    replies = iter([
        {"output": [call]},
        {"output": [{"type": "message", "content": [{"type": "output_text", "text": "MT0001 is scheduled in the saved plan."}]}]},
    ])
    def post(url, **kwargs):
        requests_seen.append(kwargs)
        return FakeResponse(next(replies))
    result = patha_llm.ask_openai("When is MT0001?", data, "test-key", http_post=post)
    assert result["evidence"][0]["rows"][0]["task_id"] == "MT0001"
    assert "schedule" in result["source"].lower()
    assert all(request["json"]["store"] is False for request in requests_seen)
    assert "test-key" not in json.dumps(result)
    assert "test-key" not in json.dumps(requests_seen[-1]["json"])
    assert requests_seen[-1]["json"]["input"][-1]["type"] == "function_call_output"


def test_model_cannot_run_unknown_tools_or_leak_errors(data):
    bad_call = {"type": "function_call", "name": "run_shell", "call_id": "1", "arguments": "{}"}
    with pytest.raises(patha_llm.PathaLLMError, match="unsupported action"):
        patha_llm.ask_openai("hello", data, "test-key", http_post=lambda *a, **k: FakeResponse({"output": [bad_call]}))
    def failed(*args, **kwargs):
        raise requests.ConnectionError("test-key")
    with pytest.raises(patha_llm.PathaLLMError) as error:
        patha_llm.ask_openai("hello", data, "test-key", http_post=failed)
    assert "test-key" not in str(error.value)


def test_model_cannot_answer_without_saved_data_evidence(data):
    reply = {"output": [{"type": "message", "content": [{"type": "output_text", "text": "A fabricated claim."}]}]}
    result = patha_llm.ask_openai("What happened?", data, "test-key", http_post=lambda *a, **k: FakeResponse(reply))
    assert "couldn't retrieve" in result["text"]
    assert "fabricated claim" not in result["text"]


def test_streamlit_opt_in_and_session_key_not_in_chat(monkeypatch):
    calls = []
    def fake_ask(question, tasks, key, history):
        calls.append((question, key))
        return {"text": "A grounded answer.", "source": "Test synthetic schedule"}
    monkeypatch.setattr(patha, "ask_openai", fake_ask)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py"), default_timeout=30).run()
    assert not app.exception
    app.selectbox(key="patha_mode").set_value("OpenAI (your API key)").run()
    app.chat_input(key="patha_input").set_value("What is scheduled?").run()
    assert not calls
    assert "API key" in app.session_state["patha_messages"][-1]["text"]
    app.text_input(key="patha_api_key").set_value("test-key").run()
    app.chat_input(key="patha_input").set_value("What is scheduled?").run()
    assert not app.exception
    assert calls == [("What is scheduled?", "test-key")]
    assert "test-key" not in str(app.session_state["patha_messages"])
