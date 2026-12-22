"""Exercise the saved-output selection used by a fresh deployment."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import dashboard.components.what_if as what_if
import dashboard.utils.output_sources as sources


def test_local_schedule_takes_precedence_without_mixing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    local = tmp_path / "outputs"
    demo = tmp_path / "demo"
    local.mkdir()
    demo.mkdir()
    monkeypatch.setattr(sources, "LOCAL_OUTPUT_DIR", local)
    monkeypatch.setattr(sources, "DEMO_OUTPUT_DIR", demo)
    assert sources.planning_output_dir() == demo
    (local / "optimized_schedule.csv").write_text("task_id\n", encoding="utf-8")
    assert sources.planning_output_dir() == local


def test_fresh_deployment_can_display_demo_pages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sources, "LOCAL_OUTPUT_DIR", tmp_path / "no_outputs")
    monkeypatch.setattr(what_if, "SUMMARY_FILE", tmp_path / "no_sensitivity.csv")
    app_path = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=30).run()
    for page in ("🏠 Overview", "🗓️ Optimized Plan", "⚠️ Asset Risk", "🧪 What-If Analysis", "🗺️ SWR Reference"):
        app.radio[0].set_value(page).run()
        assert not app.exception, f"{page}: {app.exception}"
        assert not app.error, f"{page}: {app.error}"
    app.radio[0].set_value("🧪 What-If Analysis").run()
    assert any("bundled synthetic demo" in caption.value for caption in app.caption)
