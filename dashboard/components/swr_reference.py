"""A curated reference to the supplied 2025 South Western Railway map.

This reference is intentionally separate from the fictional scheduling data.
"""

from pathlib import Path

import pandas as pd
import streamlit as st


REFERENCE_DIR = Path(__file__).resolve().parents[2] / "data" / "reference"


def load_swr_reference(reference_dir: Path = REFERENCE_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the curated map transcriptions without modifying them."""
    stations = pd.read_csv(reference_dir / "swr_stations.csv")
    sections = pd.read_csv(reference_dir / "swr_route_sections.csv")
    return stations, sections


def render_swr_reference() -> None:
    """Show selected map stations and explicitly tabled route distances."""
    st.title("South Western Railway reference")
    st.caption("Selected Hubballi and Mysuru entries from the supplied system map, as on 1 April 2025.")
    st.info(
        "Geographic reference only. RailBlock's planning data and solver remain fictional; "
        "the reference stations are not connected to its tasks, trains, or schedules."
    )
    st.caption(
        "This is a curated subset, not a complete station list. Division labels follow the "
        "map's route grouping or displayed network; they do not establish current station ownership."
    )
    try:
        stations, sections = load_swr_reference()
    except (OSError, ValueError) as error:
        st.error(f"Railway reference data could not be loaded: {error}")
        return

    division = st.selectbox("Division", ["Hubballi", "Mysuru"], key="swr_reference_division")
    selected_stations = stations.loc[stations["division"] == division]
    selected_sections = sections.loc[sections["division"] == division]

    station_column, section_column = st.columns(2)
    with station_column:
        st.subheader("Selected stations")
        st.caption(f"{len(selected_stations)} selected stations")
        st.dataframe(
            selected_stations[["station_name", "station_code"]].rename(
                columns={"station_name": "Station", "station_code": "Code"}
            ),
            hide_index=True,
        )
    with section_column:
        st.subheader("Selected route sections")
        st.caption(f"{len(selected_sections)} selected route sections · route kilometres")
        st.dataframe(
            selected_sections[["from_station", "to_station", "route_km"]].rename(
                columns={"from_station": "From", "to_station": "To", "route_km": "Route km"}
            ),
            hide_index=True,
        )
    st.caption(
        "Route kilometres are transcribed from the map's Group Wise Track and Electrification "
        "Details table. Endpoints may have intermediate stations; exclusive boundaries are retained. "
        "Route km is not running-track km."
    )
    st.caption("Source: South Western Railway System Map, as on 01-04-2025; supplied PDF, page 1. See docs/swr_reference.md.")
