"""Exercise Patha's local model tool boundary without downloading a model."""

import json
from pathlib import Path

import pandas as pd
import pytest
import requests
from streamlit.testing.v1 import AppTest

from dashboard.components import patha, patha_ollama
from dashboard.components.patha_llm import PathaLLMError


@pytest.fixture
def sample_tasks(monkeypatch):
    monkeypatch.setenv("PATHA_ENABLE_OLLAMA", "1")
    return pd.DataFrame([{"task_id": "MT0001"}])


def test_local_tool_call_returns_evidence(sample_tasks, monkeypatch):
    requests_seen = []
    monkeypatch.setattr(patha_ollama, "query_saved_data", lambda args, tasks: {
        "source": "Synthetic schedule", "total_matching": 1, "returned": 1,
        "rows": [{"task_id": args["task_id"], "section_id": "SEC001", "scheduled_start": "2026-01-08T10:00", "scheduled_end": "2026-01-08T11:00"}],
    })
    def post(payload):
        requests_seen.append(json.loads(json.dumps(payload)))
        return {"message": {"role": "assistant", "content": json.dumps({"dataset": "schedule"})}}
    result = patha_ollama.ask_ollama("When is MT0001?", sample_tasks, post=post)
    assert result["evidence"][0]["rows"][0]["task_id"] == "MT0001"
    assert "10:00" in result["text"] and "11:00" in result["text"]
    assert result["source"] == "Synthetic schedule"
    assert not requests_seen  # Exact task IDs bypass model generation for accuracy.


def test_model_call_reads_the_real_scenario_summary(sample_tasks, monkeypatch, tmp_path):
    from dashboard.components import what_if
    monkeypatch.setattr(what_if, "SUMMARY_FILE", tmp_path / "missing.csv")
    replies = iter([
        {"message": {"role": "assistant", "content": json.dumps({"answer": "These are saved scenarios."})}},
    ])
    response = patha_ollama.ask_ollama("Compare saved scenarios", sample_tasks, post=lambda _: next(replies))
    assert response["evidence"][0]["total_matching"] > 0
    assert "historical synthetic" in response["source"]


def test_model_routes_question_and_uses_explicit_date(sample_tasks, monkeypatch):
    requests_seen = []
    arguments_seen = []
    def query(args, tasks):
        arguments_seen.append(args)
        return {"source": "Synthetic schedule", "total_matching": 2, "returned": 2, "rows": []}
    def post(payload):
        requests_seen.append(payload)
        return {"message": {"role": "assistant", "content": json.dumps({"dataset": "schedule"})}}
    monkeypatch.setattr(patha_ollama, "query_saved_data", query)
    answer = patha_ollama.ask_ollama("What tasks start on 8 January 2026?", sample_tasks, post=post)
    assert arguments_seen[0]["date"] == "2026-01-08"
    assert "2 scheduled tasks" in answer["text"]
    assert requests_seen[0]["format"] == patha_ollama.ROUTE_SCHEMA
    assert requests_seen[0]["model"] == "qwen3:4b" and requests_seen[0]["stream"] is False


def test_rejects_unknown_tools_and_untrusted_output(sample_tasks):
    unsafe = {"message": {"role": "assistant", "content": json.dumps({"dataset": "run_shell"})}}
    with pytest.raises(PathaLLMError, match="invalid data source"):
        patha_ollama.ask_ollama("test", sample_tasks, post=lambda _: unsafe)
    invalid = {"message": {"role": "assistant", "content": json.dumps({"dataset": "schedule", "path": "secret.txt"})}}
    with pytest.raises(PathaLLMError, match="invalid data source"):
        patha_ollama.ask_ollama("test", sample_tasks, post=lambda _: invalid)
    no_data = {"message": {"role": "assistant", "content": json.dumps({"dataset": "unsupported"})}}
    response = patha_ollama.ask_ollama("test", sample_tasks, post=lambda _: no_data)
    assert "saved schedule" in response["text"]


def test_explicit_filters_do_not_invent_data(sample_tasks):
    filters = patha_ollama._explicit_filters("Engineering tasks scheduled on 8 January 2026 in SEC015", "schedule")
    assert filters["date"] == "2026-01-08"
    assert filters["department"] == "Engineering"
    assert filters["section_id"] == "SEC015"
    assert filters["task_id"] is None
    with pytest.raises(PathaLLMError, match="one task"):
        patha_ollama._explicit_filters("compare MT0001 and MT0002", "schedule")
    with pytest.raises(PathaLLMError, match="unambiguous date"):
        patha_ollama._explicit_filters("scheduled on 08/01/2026", "schedule")


def test_relative_or_followup_questions_do_not_silently_use_all_data(sample_tasks):
    never_post = lambda _: pytest.fail("should not call model")
    assert "live railway data" in patha_ollama.ask_ollama("what is scheduled now?", sample_tasks, post=never_post)["text"]
    assert "follow-up references" in patha_ollama.ask_ollama("what about that task?", sample_tasks, post=never_post)["text"]
    assert "Time ranges" in patha_ollama.ask_ollama("show the first 5 tasks", sample_tasks, post=never_post)["text"]


def test_local_provider_requires_operator_opt_in(sample_tasks, monkeypatch):
    monkeypatch.delenv("PATHA_ENABLE_OLLAMA")
    with pytest.raises(PathaLLMError, match="not enabled"):
        patha_ollama.ask_ollama("test", sample_tasks, post=lambda _: pytest.fail("must not connect"))


def test_local_request_avoids_proxies_redirects_and_reports_failure(monkeypatch):
    calls = []
    class Session:
        trust_env = True
        def __enter__(self):
            return self
        def __exit__(self, *_):
            pass
        def post(self, url, **kwargs):
            calls.append((url, self.trust_env, kwargs["allow_redirects"]))
            raise requests.ConnectionError("internal details")
    monkeypatch.setattr(patha_ollama.requests, "Session", Session)
    with pytest.raises(PathaLLMError, match="Ollama could not complete") as error:
        patha_ollama._local_post({})
    assert calls == [("http://127.0.0.1:11434/api/chat", False, False)]
    assert "internal details" not in str(error.value)


def test_local_option_in_dashboard_only_when_enabled(monkeypatch):
    monkeypatch.setenv("PATHA_ENABLE_OLLAMA", "1")
    monkeypatch.setattr(patha, "ask_ollama", lambda prompt, tasks, history: {"text": "A local answer.", "source": "Synthetic schedule"})
    app_path = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=30).run()
    assert "Ollama (local model)" in app.selectbox(key="patha_mode").options
    app.selectbox(key="patha_mode").set_value("Ollama (local model)").run()
    app.chat_input(key="patha_input").set_value("What is scheduled?").run()
    assert not app.exception
    assert app.session_state["patha_messages"][-1]["text"] == "A local answer."
    monkeypatch.delenv("PATHA_ENABLE_OLLAMA")
    clean_app = AppTest.from_file(str(app_path), default_timeout=30).run()
    assert "Ollama (local model)" not in clean_app.selectbox(key="patha_mode").options
