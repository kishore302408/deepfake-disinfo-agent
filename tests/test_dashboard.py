"""Headless Streamlit UI tests using st.testing.v1.AppTest."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "dashboard" / "app.py"


def test_dashboard_loads_and_renders_queue() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
    assert not at.exception
    assert len(at.metric) == 5
    assert len(at.dataframe) >= 1


def test_dashboard_view_switching_and_step_controls() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
    assert not at.exception

    # Switch to Upload & analyze view
    at.segmented_control[0].set_value("Upload & analyze").run()
    assert not at.exception

    # Switch to Spread timeline view
    at.segmented_control[0].set_value("Spread timeline").run()
    assert not at.exception

    # Switch to Evaluation & calibration view
    at.segmented_control[0].set_value("Evaluation & calibration").run()
    assert not at.exception

    # Switch to Reviewer feedback log view
    at.segmented_control[0].set_value("Reviewer feedback log").run()
    assert not at.exception
