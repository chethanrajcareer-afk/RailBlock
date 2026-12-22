"""A compact overview of the existing baseline schedule artifact."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components.planning import load_planning_outputs


REQUIRED_COLUMNS = {
    "task_id", "section_id", "department", "block_window_id",
    "scheduled_start", "scheduled_end",
}


def prepare_overview_schedule(schedule: pd.DataFrame, tasks: pd.DataFrame) -> pd.DataFrame:
    """Check that an output can be compared to these tasks; do not validate its feasibility."""
    missing = REQUIRED_COLUMNS - set(schedule.columns)
    if missing:
        raise ValueError(f"Schedule is missing columns: {', '.join(sorted(missing))}.")
    result = schedule.copy()
    if result["task_id"].isna().any() or result["task_id"].duplicated().any():
        raise ValueError("Schedule has missing or duplicated task IDs.")
    if not set(result["task_id"]).issubset(set(tasks["task_id"])):
        raise ValueError("Schedule refers to tasks absent from the current synthetic input.")
    for column in ("scheduled_start", "scheduled_end"):
        result[column] = pd.to_datetime(result[column], errors="coerce")
    if result[["scheduled_start", "scheduled_end"]].isna().any().any():
        raise ValueError("Schedule contains missing or invalid timestamps.")
    if (result["scheduled_end"] <= result["scheduled_start"]).any():
        raise ValueError("Schedule contains non-positive intervals.")
    return result.sort_values(["scheduled_start", "task_id"]).reset_index(drop=True)


def render_schedule_overview(tasks: pd.DataFrame) -> None:
    """Display saved baseline output without implying it is current or validated."""
    st.subheader("Baseline maintenance plan")
    st.caption("Saved synthetic baseline output · not a live or newly validated schedule")
    try:
        schedule = prepare_overview_schedule(load_planning_outputs()["schedule"], tasks)
    except (OSError, ValueError, KeyError) as error:
        st.info(f"The saved baseline plan is unavailable: {error}")
        return

    total = len(tasks)
    scheduled = len(schedule)
    coverage = scheduled / total * 100 if total else 0
    cards = st.columns(4)
    cards[0].metric("Tasks scheduled", f"{scheduled:,}", border=True)
    cards[1].metric("Schedule coverage", f"{coverage:.1f}%", border=True)
    cards[2].metric("Tasks not scheduled", f"{total - scheduled:,}", border=True)
    cards[3].metric("Blocks used", f"{schedule['block_window_id'].nunique():,}", border=True)

    if schedule.empty:
        st.info("The saved baseline schedule contains no tasks.")
        return

    first_day = schedule["scheduled_start"].dt.date.min()
    day_schedule = schedule.loc[schedule["scheduled_start"].dt.date == first_day]
    with st.container(border=True):
        st.subheader("Maintenance timeline")
        st.caption(f"Scheduled work on {first_day:%d %b %Y}; hover for task details.")
        figure = px.timeline(
            day_schedule, x_start="scheduled_start", x_end="scheduled_end",
            y="section_id", color="department", hover_name="task_id",
            color_discrete_sequence=["#007A61", "#418BB6", "#D09332"],
        )
        figure.update_yaxes(title="Section", autorange="reversed")
        figure.update_xaxes(title=None, tickformat="%H:%M")
        figure.update_layout(height=290, margin={"l": 0, "r": 0, "t": 10, "b": 0}, legend_title_text="Department")
        st.plotly_chart(figure, width="stretch")

    with st.container(border=True):
        st.subheader("Maintenance schedule")
        st.caption("First 10 tasks in the saved baseline output. Open Optimized Plan for the full schedule.")
        display_columns = ["task_id", "section_id", "department", "scheduled_start", "scheduled_end", "block_window_id"]
        display = schedule[display_columns].head(10).rename(columns={
            "task_id": "Task", "section_id": "Section", "department": "Department",
            "scheduled_start": "Start", "scheduled_end": "End", "block_window_id": "Block",
        })
        st.dataframe(display, hide_index=True, width="stretch")
