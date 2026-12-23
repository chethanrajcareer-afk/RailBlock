"""Patha: a small, read-only assistant for saved synthetic planning data.

The default mode uses explicit rules. An optional OpenAI mode uses bounded,
read-only data queries; neither mode runs the optimizer.
"""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from dashboard.components.overview import prepare_overview_schedule
from dashboard.components.planning import load_planning_outputs
from dashboard.components.patha_llm import PathaLLMError, ask_openai
from dashboard.components.patha_ollama import ask_ollama, ollama_enabled
from dashboard.utils.output_sources import DEMO_OUTPUT_DIR, planning_output_dir

AVATAR = Path(__file__).resolve().parents[1] / "assets" / "patha.svg"
HELP = (
    "Try 'scheduled on 2026-01-08', 'show unscheduled work', "
    "'status of MT0001', or 'what-if analysis'. "
    "Local mode supports these specific lookups and does not use an LLM."
)
SCHEDULE_COLUMNS = ["task_id", "section_id", "department", "scheduled_start", "scheduled_end"]


def answer_question(question: str, tasks: pd.DataFrame) -> dict:
    """Answer supported queries from current saved files, without writing files."""
    query = question.strip().lower()
    query = re.sub(r"\bnot\s+scheduled\b", "unscheduled", query)
    dates = re.findall(r"\b\d{4}-\d{2}-\d{2}\b", query)
    ids = re.findall(r"\bmt\d{4,}\b", query, flags=re.IGNORECASE)

    if not query:
        return {"text": HELP}
    if re.search(r"\b(now|today|tonight|tomorrow|yesterday|currently|current|live)\b", query):
        return {"text": "I don't have live railway data. Ask about a date in the saved synthetic plan using YYYY-MM-DD."}
    if "what-if" in query or "what if" in query or "risk weight" in query or "solver" in query:
        return {"text": "What-If Analysis compares previously saved synthetic scenarios. Changing a selection does not run the solver or change a schedule.", "source": "Dashboard: What-If Analysis"}
    if re.search(r"\b(engineering|traction|section|sec\d+|critical|urgent|before|after|between)\b|s&t", query):
        return {"text": "Filtering by department, section, priority, or time range isn't supported yet. " + HELP}
    if not ids and not dates and not re.search(r"\b(scheduled|unscheduled)\b", query):
        return {"text": HELP}
    if len(dates) > 1 or len(ids) > 1 or (dates and ids):
        return {"text": "Please ask about one date or one task at a time. " + HELP}
    if dates:
        try:
            selected_date = date.fromisoformat(dates[0])
        except ValueError:
            return {"text": "That date is invalid. Please use a valid date in YYYY-MM-DD format."}
    if re.search(r"\bwhy\b", query):
        return {"text": "I can't determine why a task was or wasn't selected from the saved schedule alone. Detailed diagnostics may be unavailable. You can ask for its saved status instead."}

    try:
        schedule = prepare_overview_schedule(load_planning_outputs()["schedule"], tasks)
    except (OSError, ValueError, KeyError, pd.errors.ParserError):
        return {"text": "The saved schedule is unavailable or invalid, so I can't answer this lookup."}

    source = ("Bundled synthetic demo schedule" if planning_output_dir() == DEMO_OUTPUT_DIR
              else "Local saved schedule")
    if ids:
        task_id = ids[0].upper()
        task = tasks.loc[tasks["task_id"].astype(str).str.upper() == task_id]
        if task.empty:
            return {"text": f"{task_id} was not found in the synthetic maintenance tasks.", "source": source + " and synthetic tasks"}
        matched = schedule.loc[schedule["task_id"].astype(str).str.upper() == task_id]
        if matched.empty:
            return {"text": f"{task_id} is not included in the saved schedule. This alone does not explain why.", "source": source + " and synthetic tasks"}
        return {"text": f"{task_id} is included in the saved schedule.", "source": source, "rows": matched[SCHEDULE_COLUMNS].astype(str).to_dict("records")}

    if "unscheduled" in query:
        if dates:
            return {"text": "I can't determine unscheduled work for a specific day from this saved plan. Ask for all unscheduled work instead."}
        missing = tasks.loc[~tasks["task_id"].isin(schedule["task_id"]), ["task_id", "section_id", "department", "task_type"]]
        return {"text": f"{len(missing)} tasks are not included in the saved schedule. Showing up to 10; this does not establish why they were not selected.", "source": source + " and synthetic tasks", "rows": missing.head(10).astype(str).to_dict("records")}

    if dates and "scheduled" in query:
        selected = schedule.loc[schedule["scheduled_start"].dt.date == selected_date, SCHEDULE_COLUMNS]
        noun = "task starts" if len(selected) == 1 else "tasks start"
        return {"text": f"{len(selected)} {noun} on {selected_date.isoformat()} in the saved schedule. Showing up to 10.", "source": source, "rows": selected.head(10).astype(str).to_dict("records")}
    if "scheduled" in query:
        return {"text": "Please include a start date in YYYY-MM-DD format, for example: scheduled on 2026-01-08."}
    return {"text": HELP}


def render_patha(tasks: pd.DataFrame) -> None:
    """Render Patha with a session-local history shared across dashboard views."""
    st.session_state.setdefault("patha_messages", [])
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.image(str(AVATAR), width=48)
            st.subheader("Patha")
        st.caption("Your guide to the saved plan")
        modes = ["Local lookups", "OpenAI (your API key)"]
        if ollama_enabled():
            modes.append("Ollama (local model)")
        mode = st.selectbox("Answer mode", modes, key="patha_mode")
        api_key = ""
        if mode == "OpenAI (your API key)":
            st.caption("Your key is sent to this app server and OpenAI. Use only an app deployment you trust. API usage may be billed to your account.")
            api_key = st.text_input("OpenAI API key", type="password", key="patha_api_key", help="Used for this browser session only; never put your key in chat.")
            st.caption("Questions, recent chat, and selected saved data are sent to OpenAI. Answers can be wrong; check the evidence.")
        elif mode == "Ollama (local model)":
            st.caption("Uses `qwen3:4b` on the same computer as the dashboard. Ask complete questions and check the saved-data evidence.")
        else:
            st.caption("Read-only, rule-based preview · no live data or LLM")
        if not st.session_state.patha_messages:
            st.write("Ask about saved schedules, task status, or What-If Analysis.")
        if st.session_state.patha_messages:
            with st.container(height=300, border=False):
                for message in st.session_state.patha_messages:
                    with st.chat_message(message["role"], avatar=str(AVATAR) if message["role"] == "assistant" else None):
                        st.write(message["text"])
                        if message.get("rows"):
                            st.dataframe(pd.DataFrame(message["rows"]), hide_index=True, width="stretch")
                        if message.get("source"):
                            st.caption("Source: " + message["source"])
                        if message.get("evidence"):
                            with st.expander("View saved-data evidence"):
                                for result in message["evidence"]:
                                    if result.get("error"):
                                        st.caption(result["error"])
                                    else:
                                        st.caption(f"{result['source']} · {result['total_matching']} matching · {result['returned']} shown")
                                        if result.get("rows"):
                                            st.dataframe(pd.DataFrame(result["rows"]), hide_index=True, width="stretch")
                                        if result.get("truncated"):
                                            st.caption("Results are truncated; ask for a narrower filter.")
        with st.container(horizontal=True):
            unscheduled = st.button("Unscheduled work", key="patha_unscheduled")
            what_if = st.button("What-if analysis", key="patha_what_if")
        prompt = st.chat_input("Ask Patha about the saved plan", key="patha_input", max_chars=300)
        if unscheduled:
            prompt = "Show unscheduled work"
        elif what_if:
            prompt = "What-if analysis"
        if prompt:
            if mode == "OpenAI (your API key)":
                if not api_key.strip():
                    response = {"text": "Enter your OpenAI API key in Patha's settings before using OpenAI mode."}
                else:
                    try:
                        with st.spinner("Patha is checking the saved data..."):
                            response = ask_openai(prompt, tasks, api_key, st.session_state.patha_messages)
                    except PathaLLMError as error:
                        response = {"text": str(error)}
            elif mode == "Ollama (local model)":
                try:
                    with st.spinner("Patha is checking the saved data with local Ollama..."):
                        response = ask_ollama(prompt, tasks, st.session_state.patha_messages)
                except PathaLLMError as error:
                    response = {"text": str(error)}
            else:
                response = answer_question(prompt, tasks)
            st.session_state.patha_messages.extend([
                {"role": "user", "text": prompt},
                {"role": "assistant", **response},
            ])
            st.session_state.patha_messages = st.session_state.patha_messages[-20:]
            st.rerun()
        if st.session_state.patha_messages and st.button("Clear conversation", key="patha_clear"):
            st.session_state.patha_messages = []
            st.rerun()
