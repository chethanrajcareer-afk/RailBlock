"""RailBlock Streamlit decision-support dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st


# ---------------------------------------------------------------------------
# Project path
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BRAND_DIR = PROJECT_ROOT / "dashboard" / "assets"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Dashboard components
# ---------------------------------------------------------------------------

from dashboard.components.asset_risk import render_asset_risk_dashboard
from dashboard.components.blocks import (
    render_block_explorer,
    with_block_duration,
)
from dashboard.components.corridor import render_corridor
from dashboard.components.maintenance import render_maintenance_explorer
from dashboard.components.overview import render_schedule_overview
from dashboard.components.patha import render_patha
from dashboard.components.planning import render_planning_dashboard
from dashboard.components.section_detail import render_section_detail
from dashboard.components.swr_reference import render_swr_reference
from dashboard.components.timeline import render_timeline
from dashboard.components.trains import render_train_explorer
from dashboard.components.what_if import render_what_if
from dashboard.utils.data_loader import (
    DashboardDataError,
    default_data_dir,
    load_dashboard_data,
)
from dashboard.utils.output_sources import DEMO_OUTPUT_DIR, planning_output_dir


# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="RailBlock — Maintenance Planning",
    page_icon=str(BRAND_DIR / "railblock-icon.png"),
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner="Loading validated synthetic data...")
def _load_cached_data(data_directory: str):
    """Cache validated dashboard datasets between Streamlit reruns."""

    return load_dashboard_data(data_directory)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def _render_sidebar() -> str:
    """Render dashboard navigation and return the selected page."""

    with st.sidebar:
        st.image(BRAND_DIR / "railblock-wordmark-inverse.png", width="stretch")
        st.caption("Railway maintenance planning")

        page = st.radio(
            "Navigation",
            [
                "🏠 Overview",
                "🗓️ Optimized Plan",
                "⚠️ Asset Risk",
                "🚆 Timeline",
                "🔍 Decision Explorer",
                "📋 Unscheduled Work",
                "🗺️ SWR Reference",
                "🧪 What-If Analysis",
                "🗂️ Data Explorer",
            ],
            label_visibility="collapsed",
        )

        st.caption(
            "Prototype · Planning uses fictional data. The SWR reference is "
            "historical and separate from the optimizer."
        )
        if planning_output_dir() == DEMO_OUTPUT_DIR:
            st.caption(
                "Plan and risk: bundled synthetic demo snapshot, not a live run. "
                "Results may be stale and do not have full provenance."
            )
        st.toggle("Show Patha assistant", value=True, key="patha_visible")

    return page


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

def _render_header(title: str, subtitle: str) -> None:
    """Render a consistent page header."""

    st.title(title)
    st.caption(subtitle)


# ---------------------------------------------------------------------------
# Overview KPIs
# ---------------------------------------------------------------------------

def _render_overview_kpis(data: dict) -> None:
    """Render high-level synthetic planning metrics."""

    stations = data["stations"]
    sections = data["sections"]
    tasks = data["maintenance_tasks"]
    movements = data["train_movements"]

    blocks = with_block_duration(data["block_availability"])

    available_blocks = blocks.loc[
        blocks["availability_status"] == "available"
    ]

    st.subheader("Planning overview")
    st.caption("Synthetic planning data")

    primary_cards = st.columns(5)

    primary_cards[0].metric(
        "Stations",
        len(stations),
        border=True,
    )

    primary_cards[1].metric(
        "Sections",
        len(sections),
        border=True,
    )

    primary_cards[2].metric(
        "Maintenance tasks",
        len(tasks),
        border=True,
    )

    primary_cards[3].metric(
        "Train movements",
        len(movements),
        border=True,
    )

    primary_cards[4].metric(
        "Available block windows",
        len(available_blocks),
        border=True,
    )

    department_cards = st.columns(3)

    for position, department in enumerate(
        ("Engineering", "S&T", "Traction")
    ):
        department_cards[position].metric(
            f"{department} tasks",
            int((tasks["department"] == department).sum()),
        )

    operational_cards = st.columns(3)

    operational_cards[0].metric(
        "Critical tasks",
        int((tasks["criticality"] == "critical").sum()),
    )

    operational_cards[1].metric(
        "Average maintenance duration",
        f"{tasks['estimated_duration_min'].mean():.0f} min",
    )

    operational_cards[2].metric(
        "Available block minutes",
        f"{available_blocks['duration_min'].sum():,.0f} min",
    )


# ---------------------------------------------------------------------------
# Page: Overview
# ---------------------------------------------------------------------------

def _render_overview(data: dict) -> None:
    """Render the dashboard overview."""

    _render_header(
        "Maintenance planning dashboard",
        "Explore a synthetic maintenance plan, its railway corridor and the competing access windows.",
    )
    render_schedule_overview(data["maintenance_tasks"])

    with st.expander("Synthetic planning inputs and corridor"):
        _render_overview_kpis(data)
        render_corridor(data["stations"])
        selected_section = render_section_detail(
            data["stations"], data["sections"], data["maintenance_tasks"],
            data["train_movements"], data["block_availability"],
        )
        render_timeline(
            selected_section, data["maintenance_tasks"],
            data["train_movements"], data["block_availability"],
        )


# ---------------------------------------------------------------------------
# Page: Optimized Plan
# ---------------------------------------------------------------------------

def _render_optimized_plan(data: dict) -> None:
    """Render the existing optimization dashboard."""

    _render_header(
        "Optimized Maintenance Plan",
        "Explore the maintenance schedule generated by the RailBlock "
        "optimization engine.",
    )

    render_planning_dashboard(
        data["maintenance_tasks"],
        data["train_movements"],
    )


# ---------------------------------------------------------------------------
# Page: Asset Risk
# ---------------------------------------------------------------------------

def _render_asset_risk() -> None:
    """Render the Phase 2.5 asset-risk decision-support dashboard."""

    _render_header(
        "Asset Risk",
        "Predicted asset failure risk and maintenance-priority analysis.",
    )

    render_asset_risk_dashboard()


# ---------------------------------------------------------------------------
# Page: Timeline
# ---------------------------------------------------------------------------
def _render_timeline_page(data: dict) -> None:
    """Render the corridor timeline as a dedicated page."""

    _render_header(
        "Train & Block Timeline",
        "Visualize synthetic train movements, available block windows, "
        "and maintenance request windows.",
    )

    selected_section = st.selectbox(
        "Select section",
        data["sections"]["section_id"].tolist(),
        key="timeline_page_section",
    )

    render_timeline(
        selected_section,
        data["maintenance_tasks"],
        data["train_movements"],
        data["block_availability"],
    )


# ---------------------------------------------------------------------------
# Page: Decision Explorer
# ---------------------------------------------------------------------------

def _render_decision_explorer(data: dict) -> None:
    """Expose the existing planning/explainability interface."""

    _render_header(
        "Decision Explorer",
        "Inspect why maintenance tasks were selected, scheduled, "
        "or left unscheduled.",
    )

    render_planning_dashboard(
        data["maintenance_tasks"],
        data["train_movements"],
    )


# ---------------------------------------------------------------------------
# Page: Unscheduled Work
# ---------------------------------------------------------------------------

def _render_unscheduled_work(data: dict) -> None:
    """Expose the planning dashboard for unscheduled-task analysis."""

    _render_header(
        "Unscheduled Maintenance",
        "Explore maintenance work that was not included in the "
        "optimized schedule.",
    )

    render_planning_dashboard(
        data["maintenance_tasks"],
        data["train_movements"],
    )


# ---------------------------------------------------------------------------
# Page: What-if Analysis
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Page: Data Explorer
# ---------------------------------------------------------------------------

def _render_data_explorer(data: dict) -> None:
    """Render the original exploratory data views."""

    _render_header(
        "Data Explorer",
        "Inspect the validated synthetic railway planning datasets.",
    )

    st.subheader("Maintenance requests")

    render_maintenance_explorer(
        data["maintenance_tasks"]
    )

    st.divider()

    st.subheader("Train movements")

    render_train_explorer(
        data["train_movements"]
    )

    st.divider()

    st.subheader("Block availability")

    render_block_explorer(
        data["block_availability"]
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _render_selected_page(page: str, data: dict) -> None:
    """Render the selected dashboard view."""
    if page == "🏠 Overview":

        _render_overview(data)

    elif page == "🗓️ Optimized Plan":

        _render_optimized_plan(data)

    elif page == "⚠️ Asset Risk":

        _render_asset_risk()

    elif page == "🚆 Timeline":

        _render_timeline_page(data)

    elif page == "🔍 Decision Explorer":

        _render_decision_explorer(data)

    elif page == "📋 Unscheduled Work":

        _render_unscheduled_work(data)

    elif page == "🗺️ SWR Reference":

        render_swr_reference()

    elif page == "🧪 What-If Analysis":

        render_what_if()

    elif page == "🗂️ Data Explorer":

        _render_data_explorer(data)


def main() -> None:
    """Run the RailBlock Streamlit dashboard."""
    page = _render_sidebar()
    try:
        data = _load_cached_data(str(default_data_dir()))
    except DashboardDataError as error:
        st.error("The RailBlock datasets could not be loaded.")
        st.code(str(error))
        st.stop()

    if st.session_state.patha_visible:
        dashboard, assistant = st.columns([7, 3], gap="medium")
        with dashboard:
            _render_selected_page(page, data)
        with assistant:
            render_patha(data["maintenance_tasks"])
    else:
        _render_selected_page(page, data)


if __name__ == "__main__":
    main()
