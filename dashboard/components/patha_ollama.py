"""Local Ollama provider for Patha's bounded, read-only data tool."""

from __future__ import annotations

import json
import os

import pandas as pd
import requests

from dashboard.components.patha_llm import FILTERS, INSTRUCTIONS, TOOL, PathaLLMError, query_saved_data

# A fixed loopback address and local model keep the provider scoped to the
# machine running Streamlit; the browser cannot choose a server or model.
OLLAMA_ENDPOINT = "http://127.0.0.1:11434/api/chat"
OLLAMA_MODEL = "qwen3:4b"
OLLAMA_TOOL = {
    "type": "function",
    "function": {
        "name": TOOL["name"],
        "description": TOOL["description"],
        "parameters": {
            "type": "object",
            "properties": {
                name: {**spec, "type": "string"} if isinstance(spec.get("type"), list) else spec
                for name, spec in TOOL["parameters"]["properties"].items()
            },
            "required": ["dataset"],
            "additionalProperties": False,
        },
    },
}


def ollama_enabled() -> bool:
    """Require the dashboard operator to enable the local provider explicitly."""
    return os.environ.get("PATHA_ENABLE_OLLAMA") == "1"


def _local_post(payload: dict) -> dict:
    """Send only to loopback, without environment proxies or redirects."""
    try:
        with requests.Session() as session:
            session.trust_env = False
            response = session.post(OLLAMA_ENDPOINT, json=payload, timeout=(5, 180), allow_redirects=False)
            if not 200 <= response.status_code < 300:
                raise ValueError
            result = response.json()
        if not isinstance(result, dict) or not isinstance(result.get("message"), dict):
            raise ValueError
        if result.get("done") is not True or result.get("done_reason") == "length":
            raise ValueError
        return result
    except (requests.RequestException, ValueError, TypeError):
        raise PathaLLMError(
            "Local Ollama could not complete the request. Check that Ollama is running and "
            "that `qwen3:4b` is installed. Large models may need more memory or time."
        ) from None


def ask_ollama(question: str, tasks: pd.DataFrame, history: list | None = None, *, post=None) -> dict:
    """Answer through local tool calling; allow only validated saved-data reads."""
    if not ollama_enabled():
        raise PathaLLMError("Local Ollama is not enabled for this dashboard. Start RailBlock with PATHA_ENABLE_OLLAMA=1.")
    if not isinstance(question, str) or not question.strip() or len(question) > 300:
        raise PathaLLMError("Please enter a question of at most 300 characters.")
    post = post or _local_post
    messages = [{"role": "system", "content": INSTRUCTIONS}]
    for item in (history or [])[-4:]:
        if item.get("role") in {"user", "assistant"} and isinstance(item.get("text"), str):
            messages.append({"role": item["role"], "content": item["text"][:1200]})
    messages.append({"role": "user", "content": question.strip()})
    evidence = []
    for _ in range(3):
        payload = {"model": OLLAMA_MODEL, "messages": messages, "tools": [OLLAMA_TOOL],
                   "stream": False, "think": False, "options": {"num_predict": 700, "num_ctx": 8192}}
        result = post(payload)
        message = result.get("message") if isinstance(result, dict) else None
        if not isinstance(message, dict) or message.get("role") != "assistant":
            raise PathaLLMError("Ollama returned an invalid response. Please try again.")
        calls = message.get("tool_calls") or []
        if not isinstance(calls, list):
            raise PathaLLMError("Ollama returned an invalid data request.")
        if not calls:
            answer = message.get("content")
            if not isinstance(answer, str) or not answer.strip():
                raise PathaLLMError("Ollama returned no usable answer. Please try again.")
            if not any("source" in item for item in evidence):
                return {"text": "I couldn't retrieve saved-data evidence for that question. Please ask about a saved schedule, task, risk, scenario, or SWR reference.", "evidence": evidence}
            return {"text": answer.strip(), "evidence": evidence,
                    "source": "; ".join(dict.fromkeys(item["source"] for item in evidence if "source" in item))}
        if len(calls) != 1 or not isinstance(calls[0], dict):
            raise PathaLLMError("Ollama requested an unsupported number of data lookups. Please ask a simpler question.")
        function = calls[0].get("function")
        if not isinstance(function, dict) or function.get("name") != "query_saved_data":
            raise PathaLLMError("Ollama requested an unsupported action.")
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                raise PathaLLMError("Ollama returned an invalid data request. Please try again.") from None
        if not isinstance(arguments, dict) or "dataset" not in arguments or set(arguments) - {"dataset", *FILTERS}:
            raise PathaLLMError("Ollama returned an invalid data request. Please try again.")
        normalized = {"dataset": arguments["dataset"], **{field: arguments.get(field) for field in FILTERS}}
        data = query_saved_data(normalized, tasks)
        evidence.append(data)
        messages.append(message)
        messages.append({"role": "tool", "tool_name": "query_saved_data", "content": json.dumps(data)})
    raise PathaLLMError("The question needed too many lookups. Please ask a more specific question.")
