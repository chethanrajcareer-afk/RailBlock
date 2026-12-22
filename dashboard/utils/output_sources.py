"""Choose a complete source for saved dashboard outputs."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOCAL_OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEMO_OUTPUT_DIR = PROJECT_ROOT / "data" / "demo_outputs"


def planning_output_dir() -> Path:
    """Use local results if a schedule exists; otherwise use the bundled demo.

    Keeping related files in the same directory avoids mixing local diagnostics
    with an unrelated bundled schedule.
    """
    if (LOCAL_OUTPUT_DIR / "optimized_schedule.csv").is_file():
        return LOCAL_OUTPUT_DIR
    return DEMO_OUTPUT_DIR
