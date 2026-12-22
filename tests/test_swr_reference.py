"""Tests for the separate, non-operational railway map reference."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from dashboard.components.swr_reference import load_swr_reference


def test_curated_map_data_and_route_lengths() -> None:
    stations, sections = load_swr_reference()
    assert set(stations["division"]) == {"Hubballi", "Mysuru"}
    assert not stations.duplicated(["division", "station_code"]).any()
    assert (sections["route_km"] > 0).all()
    hubballi = sections.loc[(sections["from_station"] == "Hubballi Junction") & (sections["to_station"] == "Londa")]
    mysuru = sections.loc[(sections["from_station"] == "Mysuru Junction") & (sections["to_station"] == "Hassan")]
    assert hubballi.iloc[0]["route_km"] == 90.450
    assert mysuru.iloc[0]["route_km"] == 119.200


def test_dashboard_reference_switches_divisions() -> None:
    app_path = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=30).run()
    app.radio[0].set_value("🗺️ SWR Reference").run()
    assert not app.exception
    assert "Hubballi" in app.dataframe[0].value["Station"].str.cat(sep=" ")
    app.selectbox(key="swr_reference_division").select("Mysuru").run()
    assert not app.exception
    assert "Mysuru Junction" in app.dataframe[0].value["Station"].tolist()
    assert 119.2 in app.dataframe[1].value["Route km"].tolist()
