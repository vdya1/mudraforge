"""
Tests for Phase 4 UI helpers, process command builder, and Streamlit dashboard pages.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ui.components import action_chip_html, status_chip_html
from ui.process_manager import build_app_command


def test_build_app_command_safety_defaults() -> None:
    """Default command must include --dry-run and camera index."""
    cmd = build_app_command(live=False, presentation=False, camera_index=0)
    assert "--dry-run" in cmd
    assert "--live" not in cmd
    assert "--presentation" not in cmd
    assert "--camera" in cmd and "0" in cmd


def test_build_app_command_presentation_live() -> None:
    """Presentation live command uses --live and --presentation flags."""
    cmd = build_app_command(live=True, presentation=True, camera_index=1)
    assert "--live" in cmd
    assert "--presentation" in cmd
    assert "1" in cmd
    assert "--user" not in cmd

    cmd_user = build_app_command(live=False, username="alice")
    assert "--user" in cmd_user and "alice" in cmd_user

    cmd_default = build_app_command(live=False, username="default")
    assert "--user" not in cmd_default


def test_ui_chip_helpers_escape_and_format() -> None:
    """Status and action chips format friendly labels and escape HTML."""
    chip = status_chip_html("ARMED <test>", tone="success", symbol="✓")
    assert "mf-chip-success" in chip
    assert "&lt;test&gt;" in chip

    act_chip = action_chip_html("next_slide")
    assert "Next slide" in act_chip
    assert "Unmapped" in action_chip_html(None)


def test_streamlit_dashboard_renders_home_via_app_test() -> None:
    """Verify dashboard.py boots cleanly and renders Home without exceptions."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT_DIR / "dashboard.py"), default_timeout=15)
    at.run()
    assert not at.exception


def test_all_dashboard_pages_render_without_exception() -> None:
    """Verify all 8 dashboard pages render cleanly with an empty dataset."""
    from streamlit.testing.v1 import AppTest

    for page_rel in (
        "ui/pages/home.py",
        "ui/pages/live_control.py",
        "ui/pages/gestures.py",
        "ui/pages/settings_page.py",
        "ui/pages/add_gesture.py",
        "ui/pages/train.py",
        "ui/pages/evaluation.py",
        "ui/pages/help_page.py",
    ):
        at = AppTest.from_file(str(ROOT_DIR / page_rel), default_timeout=15)
        at.run()
        assert not at.exception, f"{page_rel} raised exception: {at.exception}"


def test_add_gesture_wizard_step2_renders_progress_fragment() -> None:
    """Verify Step 2 of Add Gesture renders the live progress fragment without NameError."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT_DIR / "ui/pages/add_gesture.py"), default_timeout=15)
    at.session_state["wizard_step"] = 1
    at.session_state["wizard_gesture_name"] = "point"
    at.run()
    assert not at.exception, f"Step 2 raised exception: {at.exception}"
