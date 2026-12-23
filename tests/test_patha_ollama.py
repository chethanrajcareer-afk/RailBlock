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
        "rows": [{"task_id": args["task_id"]}],
    })
    calls = [{"function": {"name": "query_saved_data", "arguments": {"dataset": "schedule", "task_id": "MT0001"}}}]
    replies = iter([
        {"message": {"role": "assistant", "content": "", "tool_calls": calls}},
        {"message": {"role": "assistant", "content": "MT0001 is scheduled."}},
    ])
    def post(payload):
        requests_seen.append(json.loads(json.dumps(payload)))
        return next(replies)
    result = patha_ollama.ask_ollama("When is MT0001?", sample_tasks, post=post)
    assert result["evidence"][0]["rows"] == [{"task_id": "MT0001"}]
    assert result["source"] == "Synthetic schedule"
    assert requests_seen[0]["model"] == "qwen3:4b"
    assert requests_seen[0]["stream"] is False
    assert requests_seen[1]["messages"][-1]["role"] == "tool"
    assert "Authorization" not in str(requests_seen)


def test_model_call_reads_the_real_scenario_summary(sample_tasks, monkeypatch, tmp_path):
    from dashboard.components import what_if
    monkeypatch.setattr(what_if, "SUMMARY_FILE", tmp_path / "missing.csv")
    calls = [{"function": {"name": "query_saved_data", "arguments": json.dumps({"dataset": "scenarios"})}}]
    replies = iter([
        {"message": {"role": "assistant", "content": "", "tool_calls": calls}},
        {"message": {"role": "assistant", "content": "These are saved scenarios."}},
    ])
    response = patha_ollama.ask_ollama("Compare saved scenarios", sample_tasks, post=lambda _: next(replies))
    assert response["evidence"][0]["total_matching"] > 0
    assert "historical synthetic" in response["source"]


def test_rejects_unknown_tools_and_untrusted_output(sample_tasks):
    unsafe = {"message": {"role": "assistant", "tool_calls": [{"function": {"name": "run_shell", "arguments": {}}}]}}
    with pytest.raises(PathaLLMError, match="unsupported action"):
        patha_ollama.ask_ollama("test", sample_tasks, post=lambda _: unsafe)
    invalid = {"message": {"role": "assistant", "tool_calls": [{"function": {"name": "query_saved_data", "arguments": {"dataset": "schedule", "path": "secret.txt"}}}]}}
    with pytest.raises(PathaLLMError, match="invalid data request"):
        patha_ollama.ask_ollama("test", sample_tasks, post=lambda _: invalid)
    no_tool = {"message": {"role": "assistant", "content": "An unsupported claim."}}
    response = patha_ollama.ask_ollama("test", sample_tasks, post=lambda _: no_tool)
    assert "couldn't retrieve" in response["text"]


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
