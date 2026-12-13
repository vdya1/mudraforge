"""
Home page for MudraForge dashboard.
Shows real system status tiles, onboarding checklist, and quick-launch actions.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import streamlit as st

from src.actions import get_profile_mapping, load_mapping_config
from src.profiles import get_user_paths
from src.recorder import load_dataset_if_exists
from src.settings import load_settings
from ui.components import card, page_header, stat_tile, status_chip
from ui.process_manager import get_running_process, start_live_process


def _load_model_info(model_path: Path) -> Optional[Dict[str, Any]]:
    if not model_path.exists():
        return None
    try:
        data = joblib.load(model_path)
        if isinstance(data, dict) and "model_name" in data:
            return data
    except Exception:
        return None
    return None


def render() -> None:
    user_paths = get_user_paths()
    page_header(
        "Welcome to MudraForge",
        f"Forge your own gestures — offline CPU hand control (user: {user_paths.username}).",
    )

    df = load_dataset_if_exists(user_paths.dataset_path)
    model_info = _load_model_info(user_paths.model_path)
    mapping_cfg = load_mapping_config(user_paths.mapping_path)
    active_profile, _, active_map = get_profile_mapping(mapping_cfg)
    settings = load_settings(user_paths.settings_path)

    # Real values only (Rule 3)
    model_val = model_info["model_name"] if model_info else "Not trained"
    model_hint = (
        f"Trained {model_info.get('trained_at', '')}"
        if model_info
        else "Record & train a model"
    )

    gesture_count = int(df["label"].nunique()) if df is not None else 0
    sample_total = int(len(df)) if df is not None else 0
    gesture_hint = (
        f"{sample_total} total samples"
        if df is not None
        else "No gestures recorded yet"
    )

    metrics = (model_info or {}).get("metrics", {})
    acc = metrics.get("holdout_accuracy")
    acc_val = f"{acc * 100:.1f}%" if isinstance(acc, (int, float)) else "Not measured yet"
    acc_hint = (
        f"Split: {metrics.get('split_strategy', 'n/a')}"
        if isinstance(acc, (int, float))
        else "Run training or evaluation"
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        stat_tile("Model status", model_val, model_hint)
    with c2:
        stat_tile("Gestures recorded", str(gesture_count), gesture_hint)
    with c3:
        stat_tile("Active profile", active_profile, f"{len(active_map)} mapped actions")
    with c4:
        stat_tile("Last evaluation", acc_val, acc_hint)

    st.write("")
    left_col, right_col = st.columns([1.2, 1])

    has_data = df is not None and gesture_count >= 2
    has_model = model_info is not None
    has_mapping = len(active_map) > 0
    has_live_run = user_paths.events_path.exists() or get_running_process() is not None

    with left_col:
        with card("Get started", "Your progress based on real project files"):
            checks = [
                (has_data, "Record gesture samples (at least 2 classes including 'neutral')"),
                (has_model, "Train & compare gesture classifiers"),
                (has_mapping, "Map gestures to computer actions"),
                (has_live_run, "Test live control (starts DISARMED in dry-run)"),
            ]
            for done, text in checks:
                icon = "✅" if done else "⬜"
                st.markdown(f"{icon} **{text}**" if done else f"{icon} {text}")

            st.write("")
            btn_a, btn_b = st.columns(2)
            with btn_a:
                if st.button(
                    "Start live control",
                    type="primary",
                    icon=":material/play_arrow:",
                    use_container_width=True,
                ):
                    st.switch_page("ui/pages/live_control.py")
            with btn_b:
                if st.button(
                    "Add a gesture",
                    icon=":material/add_circle:",
                    use_container_width=True,
                ):
                    st.switch_page("ui/pages/add_gesture.py")

    with right_col:
        with card(
            "Presentation mode",
            "Control PowerPoint, Google Slides, or PDF slides with Right/Left gestures.",
        ):
            status_chip("Headline feature", tone="neutral", symbol="★")
            st.markdown(
                """
                - Uses the **presentation** profile (`open_palm` arm, `next_slide`, `prev_slide` only).
                - Opens a compact `320×240` corner preview so your slides stay clear.
                - **Reminder:** Press **F5** in PowerPoint to start your slideshow and keep the slide window focused.
                """
            )
            pres_live = st.toggle(
                "Enable live key presses (otherwise safe dry-run)",
                value=False,
                key="home_pres_live",
            )
            btn_disabled = not has_model
            help_tip = (
                "Train a model first before starting presentation mode."
                if btn_disabled
                else "Launch compact presentation preview in top-right corner."
            )
            if st.button(
                "Start presentation mode",
                type="primary",
                icon=":material/slideshow:",
                disabled=btn_disabled,
                help=help_tip,
                use_container_width=True,
            ):
                start_live_process(
                    live=pres_live,
                    presentation=True,
                    camera_index=settings.camera_index,
                    username=user_paths.username,
                )
                st.toast(
                    "Presentation preview launched! Press F5 in PowerPoint.",
                    icon="📽️",
                )
                st.switch_page("ui/pages/live_control.py")


render()
