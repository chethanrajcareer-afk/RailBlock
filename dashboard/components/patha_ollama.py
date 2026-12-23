"""Local Ollama provider for Patha's bounded, read-only data tool."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime

import pandas as pd
import requests

from dashboard.components.patha_llm import FILTERS, DATASETS, PathaLLMError, query_saved_data

# A fixed loopback address and local model keep the provider scoped to the
# machine running Streamlit; the browser cannot choose a server or model.
OLLAMA_ENDPOINT = "http://127.0.0.1:11434/api/chat"
OLLAMA_MODEL = "qwen3:4b"
ROUTE_SCHEMA = {
    "type": "object", "properties": {"dataset": {"type": "string", "enum": [*DATASETS, "unsupported"]}},
    "required": ["dataset"], "additionalProperties": False,
}
ANSWER_SCHEMA = {
    "type": "object", "properties": {"answer": {"type": "string"}},
    "required": ["answer"], "additionalProperties": False,
}
ROUTE_INSTRUCTIONS = (
    "Select the saved dataset needed to answer the user. "
    "schedule = scheduled task times; unscheduled = tasks not scheduled; "
    "asset_risk = asset risk scores; scenarios = what-if experiments; "
    "swr_stations and swr_routes = geographic map reference; unsupported = no matching dataset. "
    "Return only the dataset."
)
ANSWER_INSTRUCTIONS = (
    "Answer the question using only the supplied saved data. It is historical data; "
    "the planning network is synthetic and separate from the SWR map reference. "
    "The schedule date filter means task start date. If data is missing or truncated, say so. "
    "Do not invent times, causes, current conditions, or other details. "
    "A task's absence does not explain why it was unscheduled. "
    "What-if results are historical and do not run the solver. Be concise."
)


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


def _explicit_filters(question: str, dataset: str) -> dict:
    """Extract simple filters from the question without asking the model to invent them."""
    values = {key: None for key in FILTERS}
    task_ids = re.findall(r"\bMT\d{4,}\b", question, flags=re.IGNORECASE)
    sections = re.findall(r"\bSEC\d+\b", question, flags=re.IGNORECASE)
    asset_ids = re.findall(r"\b(?:ENG|SNT|TRC)-SEC\d+-\d+\b", question, flags=re.IGNORECASE)
    dates = re.findall(r"\b\d{4}-\d{2}-\d{2}\b", question)
    named_dates = re.findall(r"\b\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{4}\b", question, flags=re.IGNORECASE)
    if re.search(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", question):
        raise PathaLLMError("Please use an unambiguous date such as 2026-01-08.")
    if len(task_ids) > 1 or len(sections) > 1 or len(asset_ids) > 1 or len(dates) + len(named_dates) > 1:
        raise PathaLLMError("Please ask about one task, section, asset, and date at a time.")
    values["task_id"] = task_ids[0].upper() if task_ids else None
    values["section_id"] = sections[0].upper() if sections else None
    values["asset_id"] = asset_ids[0].upper() if asset_ids else None
    if dates:
        values["date"] = dates[0]
    elif named_dates:
        try:
            day, month, year = named_dates[0].split()
            values["date"] = datetime.strptime(f"{day} {month[:3]} {year}", "%d %b %Y").date().isoformat()
        except ValueError:
            raise PathaLLMError("Please provide a valid date, such as 2026-01-08.") from None
    departments = re.findall(r"\b(?:Engineering|Traction)\b|\bS&T\b", question, flags=re.IGNORECASE)
    if len(set(x.casefold() for x in departments)) > 1:
        raise PathaLLMError("Please ask about one department at a time.")
    values["department"] = departments[0] if departments else None
    if dataset == "asset_risk":
        levels = re.findall(r"\b(?:Critical|High|Medium|Low)\b", question, flags=re.IGNORECASE)
        if len(set(x.casefold() for x in levels)) > 1:
            raise PathaLLMError("Please ask about one risk level at a time.")
        values["risk_level"] = levels[0] if levels else None
    divisions = re.findall(r"\b(?:Hubballi|Hubli|Mysuru|Mysore)\b", question, flags=re.IGNORECASE)
    if len(set(x.casefold() for x in divisions)) > 1:
        raise PathaLLMError("Please ask about one map division at a time.")
    if divisions:
        values["division"] = {"hubli": "Hubballi", "hubballi": "Hubballi", "mysore": "Mysuru", "mysuru": "Mysuru"}[divisions[0].casefold()]
    return values


def _structured_response(post, messages: list, schema: dict, limit: int) -> dict:
    payload = {"model": OLLAMA_MODEL, "messages": messages, "format": schema,
               "stream": False, "think": False, "options": {"num_predict": limit, "num_ctx": 4096, "temperature": 0}}
    result = post(payload)
    message = result.get("message") if isinstance(result, dict) else None
    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise PathaLLMError("Ollama returned an invalid response. Please try again.")
    try:
        parsed = json.loads(message.get("content", ""))
    except (TypeError, json.JSONDecodeError):
        raise PathaLLMError("Ollama returned an invalid structured response. Please try again.") from None
    if not isinstance(parsed, dict):
        raise PathaLLMError("Ollama returned an invalid structured response. Please try again.")
    return parsed


def _schedule_answer(data: dict, arguments: dict) -> str:
    """Format saved schedule facts directly instead of letting the model rewrite times."""
    total = data["total_matching"]
    task_id = arguments["task_id"]
    if arguments["dataset"] == "unscheduled":
        if task_id:
            return (f"{task_id} is listed as unscheduled in the saved plan." if total
                    else f"{task_id} is not in the saved unscheduled-task list.")
        return f"{total} tasks match the unscheduled-work lookup. The evidence shows up to {data['returned']} records; it does not establish why tasks were not selected."
    if task_id:
        if not total:
            return f"{task_id} is not present in the saved schedule."
        row = data["rows"][0]
        start = pd.Timestamp(row["scheduled_start"])
        end = pd.Timestamp(row["scheduled_end"])
        return (f"{task_id} is scheduled in the saved plan from {start:%d %b %Y, %H:%M} "
                f"to {end:%d %b %Y, %H:%M} in {row['section_id']}.")
    date_text = f" starting on {arguments['date']}" if arguments["date"] else ""
    return f"{total} scheduled tasks{date_text} match the saved-plan lookup. The evidence shows up to {data['returned']} records."


def ask_ollama(question: str, tasks: pd.DataFrame, history: list | None = None, *, post=None) -> dict:
    """Route a question locally, query read-only data, and explain the evidence."""
    if not ollama_enabled():
        raise PathaLLMError("Local Ollama is not enabled for this dashboard. Start RailBlock with PATHA_ENABLE_OLLAMA=1.")
    if not isinstance(question, str) or not question.strip() or len(question) > 300:
        raise PathaLLMError("Please enter a question of at most 300 characters.")
    post = post or _local_post
    if re.search(r"\b(now|today|tonight|tomorrow|yesterday|currently|current|live)\b", question, flags=re.IGNORECASE):
        return {"text": "I don't have live railway data. Ask about a specific date in the saved synthetic plan."}
    if re.search(r"\b(before|after|between|earliest|latest)\b|\b(?:top|first|last)\s+\d+\b|\b\d{1,2}:\d{2}\b", question, flags=re.IGNORECASE):
        return {"text": "Time ranges and ranked limits are not supported yet. Please ask about one saved date or task."}
    if re.search(r"\b(that task|these tasks|those tasks)\b", question, flags=re.IGNORECASE):
        return {"text": "Please include the task ID in your question; local mode does not resolve follow-up references yet."}
    if re.search(r"\bwhy\b", question, flags=re.IGNORECASE):
        return {"text": "The saved schedule alone cannot establish why a task was or was not selected. Ask for its saved status instead."}
    if re.search(r"\brisk[\s-]*weight\b|\bwhat[\s-]*if\b|\bscenarios?\b|\bsolver\b", question, flags=re.IGNORECASE):
        route = {"dataset": "scenarios"}
    elif re.search(r"\bMT\d{4,}\b", question, flags=re.IGNORECASE):
        route = {"dataset": "unscheduled" if re.search(r"\bunscheduled\b|\bnot\s+scheduled\b", question, flags=re.IGNORECASE) else "schedule"}
    else:
        route = _structured_response(post, [{"role": "system", "content": ROUTE_INSTRUCTIONS},
                                            {"role": "user", "content": question.strip()}], ROUTE_SCHEMA, 100)
    dataset = route.get("dataset")
    if set(route) != {"dataset"} or not isinstance(dataset, str) or dataset not in {*DATASETS, "unsupported"}:
        raise PathaLLMError("Ollama selected an invalid data source. Please try a simpler question.")
    if dataset == "unsupported":
        return {"text": "I can answer questions about the saved schedule, unscheduled work, asset risk, scenarios, and the separate SWR reference."}
    if dataset in {"schedule", "unscheduled"} and re.search(r"\b(critical|high|medium|low|urgent|priority)\b", question, flags=re.IGNORECASE):
        return {"text": "Filtering scheduled or unscheduled tasks by priority is not supported yet. Please ask without that filter."}
    arguments = {"dataset": dataset, **_explicit_filters(question, dataset)}
    data = query_saved_data(arguments, tasks)
    if "source" not in data:
        return {"text": "I couldn't retrieve evidence for that question. Check the supported filters or ask more specifically.", "evidence": [data]}
    if dataset in {"schedule", "unscheduled"}:
        return {"text": _schedule_answer(data, arguments), "evidence": [data], "source": data["source"]}
    messages = [{"role": "system", "content": ANSWER_INSTRUCTIONS},
                {"role": "user", "content": "Question: " + question.strip() + "\nSaved data: " + json.dumps(data)}]
    response = _structured_response(post, messages, ANSWER_SCHEMA, 400)
    answer = response.get("answer")
    if set(response) != {"answer"} or not isinstance(answer, str) or not answer.strip():
        raise PathaLLMError("Ollama returned no usable answer. Please try again.")
    return {"text": answer.strip(), "evidence": [data], "source": data["source"]}
