"""Check that the what-if page compares saved results without solving."""

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import dashboard.components.what_if as what_if


def sample_scenarios() -> pd.DataFrame:
    return pd.DataFrame([
        {"risk_weight": 0, "status": "OPTIMAL", "tasks_scheduled": 2, "tasks_total": 4, "schedule_coverage_pct": 50, "blocks_used": 1, "average_scheduled_risk": .2, "validation_status": "VALID", "total_violations": 0},
        {"risk_weight": 100, "status": "FEASIBLE", "tasks_scheduled": 3, "tasks_total": 4, "schedule_coverage_pct": 75, "blocks_used": 2, "average_scheduled_risk": .3, "validation_status": "VALID", "total_violations": 0},
    ])


def test_scenario_loader_rejects_duplicates_and_invalid_numbers(tmp_path: Path) -> None:
    path = tmp_path / "summary.csv"
    sample_scenarios().to_csv(path, index=False)
    assert what_if.load_saved_scenarios(path)["risk_weight"].tolist() == [0, 100]
    duplicate = pd.concat([sample_scenarios(), sample_scenarios().iloc[[0]]])
    duplicate.to_csv(path, index=False)
    with pytest.raises(ValueError, match="duplicate"):
        what_if.load_saved_scenarios(path)
    invalid = sample_scenarios()
    invalid.loc[0, "tasks_scheduled"] = 5
    invalid.to_csv(path, index=False)
    with pytest.raises(ValueError, match="more tasks"):
        what_if.load_saved_scenarios(path)


def test_dashboard_compares_saved_scenarios_and_handles_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "summary.csv"
    sample_scenarios().to_csv(path, index=False)
    monkeypatch.setattr(what_if, "SUMMARY_FILE", path)
    app_path = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=30).run()
    app.radio[0].set_value("🧪 What-If Analysis").run()
    assert not app.exception
    comparison = app.dataframe[0].value
    assert comparison.loc[comparison["Measure"] == "Tasks scheduled", "First: weight 0"].iloc[0] == "2"
    assert comparison.loc[comparison["Measure"] == "Tasks scheduled", "Second: weight 100"].iloc[0] == "3"
    app.selectbox(key="what_if_second").select(0).run()
    assert not app.exception
    assert "Second: weight 0" in app.dataframe[0].value.columns
    monkeypatch.setattr(what_if, "SUMMARY_FILE", tmp_path / "missing.csv")
    monkeypatch.setattr(what_if, "DEMO_SUMMARY_FILE", tmp_path / "missing_demo.csv")
    app.run()
    assert not app.exception
    assert any("No saved risk-weight" in item.value for item in app.warning)
