"""Behavior checks for the saved-schedule overview."""

import pandas as pd
import pytest

from dashboard.components.overview import prepare_overview_schedule


def test_overview_rejects_unrelated_and_duplicate_tasks():
    tasks = pd.DataFrame({"task_id": ["T1"]})
    schedule = pd.DataFrame([{
        "task_id": "T2", "section_id": "S1", "department": "Engineering",
        "block_window_id": "B1", "scheduled_start": "2026-01-01 08:00",
        "scheduled_end": "2026-01-01 09:00",
    }])
    with pytest.raises(ValueError, match="absent"):
        prepare_overview_schedule(schedule, tasks)
    schedule["task_id"] = "T1"
    with pytest.raises(ValueError, match="duplicated"):
        prepare_overview_schedule(pd.concat([schedule, schedule]), tasks)


def test_overview_orders_intervals_and_rejects_invalid_end():
    tasks = pd.DataFrame({"task_id": ["T1", "T2"]})
    schedule = pd.DataFrame([
        {"task_id": "T2", "section_id": "S1", "department": "S&T", "block_window_id": "B1", "scheduled_start": "2026-01-01 10:00", "scheduled_end": "2026-01-01 11:00"},
        {"task_id": "T1", "section_id": "S1", "department": "S&T", "block_window_id": "B1", "scheduled_start": "2026-01-01 08:00", "scheduled_end": "2026-01-01 09:00"},
    ])
    assert prepare_overview_schedule(schedule, tasks)["task_id"].tolist() == ["T1", "T2"]
    schedule.loc[0, "scheduled_end"] = "2026-01-01 09:00"
    with pytest.raises(ValueError, match="non-positive"):
        prepare_overview_schedule(schedule, tasks)
