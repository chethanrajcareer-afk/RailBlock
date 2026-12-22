"""Compare previously saved risk-weight experiments, without running the solver."""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.utils.output_sources import DEMO_OUTPUT_DIR

SUMMARY_FILE = Path(__file__).resolve().parents[2] / "outputs" / "risk_weight_sensitivity.csv"
DEMO_SUMMARY_FILE = DEMO_OUTPUT_DIR / "risk_weight_sensitivity.csv"
REQUIRED_COLUMNS = {
    "risk_weight", "status", "tasks_scheduled", "tasks_total", "schedule_coverage_pct",
    "blocks_used", "average_scheduled_risk", "validation_status", "total_violations",
}
NUMERIC_COLUMNS = {
    "risk_weight", "tasks_scheduled", "tasks_total", "schedule_coverage_pct",
    "blocks_used", "average_scheduled_risk", "total_violations",
}


def load_saved_scenarios(path: Path = SUMMARY_FILE) -> pd.DataFrame:
    """Read and check the summary needed for a truthful side-by-side comparison."""
    frame = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    if frame.empty:
        raise ValueError("The saved comparison has no scenarios.")
    frame = frame.copy()
    for column in NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame[list(NUMERIC_COLUMNS)].isna().any().any():
        raise ValueError("The saved comparison has missing or invalid numeric values.")
    if not np.isfinite(frame[list(NUMERIC_COLUMNS)].to_numpy(dtype=float)).all():
        raise ValueError("The saved comparison contains non-finite values.")
    counts = ["risk_weight", "tasks_scheduled", "tasks_total", "blocks_used", "total_violations"]
    if (frame[counts] < 0).any().any() or (frame[counts] % 1 != 0).any().any():
        raise ValueError("The saved comparison contains invalid counts or risk weights.")
    if (frame["tasks_scheduled"] > frame["tasks_total"]).any():
        raise ValueError("A saved scenario schedules more tasks than its total.")
    if (~frame["schedule_coverage_pct"].between(0, 100)).any() or (~frame["average_scheduled_risk"].between(0, 1)).any():
        raise ValueError("The saved comparison contains an out-of-range coverage or risk value.")
    if frame["risk_weight"].duplicated().any():
        raise ValueError("The saved comparison contains duplicate risk weights.")
    if not frame["status"].isin(["OPTIMAL", "FEASIBLE"]).all():
        raise ValueError("Some saved scenarios do not contain a feasible solver result.")
    return frame.sort_values("risk_weight").reset_index(drop=True)


def render_what_if() -> None:
    """Compare saved risk-weight scenarios; never modify files or invoke optimization."""
    st.title("What-if analysis")
    st.caption("Compare previously saved synthetic risk-weight experiments.")
    st.info(
        "Selecting weights displays saved results; it does not run the solver or change a schedule. "
        "These older experiment files do not record full input and code provenance, so they may be stale."
    )
    summary_file = SUMMARY_FILE if SUMMARY_FILE.is_file() else DEMO_SUMMARY_FILE
    if summary_file == DEMO_SUMMARY_FILE and summary_file.is_file():
        st.caption("Source: bundled synthetic demo snapshot; this is a separate historical experiment.")
    try:
        scenarios = load_saved_scenarios(summary_file)
    except FileNotFoundError:
        st.warning("No saved risk-weight experiment was found. Generate it from the project directory:")
        st.code("python -m src.optimization.risk_weight_sensitivity", language="bash")
        st.caption("Running the command writes or replaces sensitivity output files in outputs/.")
        return
    except (OSError, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        st.warning(f"The saved experiment could not be displayed: {error}")
        return

    weights = scenarios["risk_weight"].tolist()
    comparison_default = weights.index(100) if 100 in weights else min(1, len(weights) - 1)
    left, right = st.columns(2)
    baseline_weight = left.selectbox("First risk weight", weights, key="what_if_first")
    compared_weight = right.selectbox("Second risk weight", weights, index=comparison_default, key="what_if_second")
    first = scenarios.loc[scenarios["risk_weight"] == baseline_weight].iloc[0]
    second = scenarios.loc[scenarios["risk_weight"] == compared_weight].iloc[0]

    st.subheader("Saved scenario comparison")
    comparison = pd.DataFrame({
        "Measure": ["Tasks scheduled", "Tasks total", "Coverage (%)", "Blocks used", "Average scheduled risk (%)", "Solver status", "Recorded validation", "Recorded violations"],
        f"First: weight {baseline_weight:g}": [str(int(first.tasks_scheduled)), str(int(first.tasks_total)), f"{first.schedule_coverage_pct:.2f}", str(int(first.blocks_used)), f"{first.average_scheduled_risk * 100:.2f}", str(first.status), str(first.validation_status), str(int(first.total_violations))],
        f"Second: weight {compared_weight:g}": [str(int(second.tasks_scheduled)), str(int(second.tasks_total)), f"{second.schedule_coverage_pct:.2f}", str(int(second.blocks_used)), f"{second.average_scheduled_risk * 100:.2f}", str(second.status), str(second.validation_status), str(int(second.total_violations))],
    })
    st.dataframe(comparison, hide_index=True, width="stretch")
    st.caption(
        "Coverage and risk are from the saved synthetic experiment. Risk weight changes an objective "
        "coefficient, not a probability; higher weight does not guarantee more scheduled work. "
        "Validation and solver status describe the recorded runs, not a fresh check."
    )
    with st.expander("View all saved scenarios"):
        st.dataframe(scenarios[["risk_weight", "status", "tasks_scheduled", "tasks_total", "schedule_coverage_pct", "blocks_used", "validation_status", "total_violations"]], hide_index=True, width="stretch")
