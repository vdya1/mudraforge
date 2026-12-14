"""
Live Control page for MudraForge dashboard.
Starts/stops app.py as a subprocess and displays real activity from results/events.csv.
"""
from __future__ import annotations

import joblib
import pandas as pd
import streamlit as st

from src.actions import ACTION_LABELS, get_profile_mapping, load_mapping_config
from src.events import read_recent_events
from src.profiles import get_user_paths
from src.settings import load_settings
from ui.components import card, empty_state, page_header, status_chip
from ui.process_manager import (
    get_process_meta,
    get_running_process,
    start_live_process,
    stop_live_process,
)


def render() -> None:
    user_paths = get_user_paths()
    page_header(
        "Live control",
        f"Start the webcam gesture controller in safe dry-run or live mode (user: {user_paths.username}).",
    )

    settings = load_settings(user_paths.settings_path)
    model_ready = user_paths.model_path.exists()
    proc = get_running_process()
    is_running = proc is not None
    meta = get_process_meta()

    with card("Controller"):
        top_left, top_right = st.columns([2, 1])
        with top_left:
            mode = st.segmented_control(
                "Execution mode",
                options=["Dry-run", "Live"],
                default="Dry-run",
                help="Dry-run logs intended actions without pressing real keys.",
            )
            if mode is None:
                mode = "Dry-run"
        with top_right:
            st.write("")
            if is_running:
                mode_lbl = "LIVE" if meta.get("live") else "DRY-RUN"
                status_chip(f"Running ({mode_lbl})", tone="success", symbol="●")
            else:
                status_chip("Stopped", tone="muted", symbol="■")

        opt_col1, opt_col2 = st.columns(2)
        with opt_col1:
            presentation = st.toggle(
                "Presentation mode (compact corner preview, slides only)",
                value=False,
            )
        with opt_col2:
            camera_idx = st.selectbox(
                "Camera index",
                options=[0, 1, 2, 3],
                index=min(3, max(0, settings.camera_index)),
            )

        if presentation:
            st.info(
                "Presentation mode reminder: start your slideshow (F5) and keep the slideshow window focused."
            )
        if mode == "Dry-run":
            st.caption(
                "Dry-run mode is active (no keys or volume changes will be sent). Switch to 'Live' above to control VLC, PowerPoint, or system volume."
            )

        b1, b2, _ = st.columns([1, 1, 1.5])
        with b1:
            start_disabled = is_running or not model_ready
            tooltip = (
                "Train a model first before starting live control."
                if not model_ready
                else ("Controller is already running." if is_running else "Launch app.py")
            )
            if st.button(
                "Start",
                type="primary",
                icon=":material/play_arrow:",
                disabled=start_disabled,
                help=tooltip,
                use_container_width=True,
            ):
                start_live_process(
                    live=(mode == "Live"),
                    presentation=presentation,
                    camera_index=int(camera_idx),
                    username=user_paths.username,
                )
                st.toast(f"Started controller in {mode} mode.", icon="🚀")
                st.rerun()

        with b2:
            if st.button(
                "Stop",
                icon=":material/stop:",
                disabled=not is_running,
                help="Terminate the running controller window.",
                use_container_width=True,
            ):
                stop_live_process()
                st.toast("Controller stopped.", icon="🛑")
                st.rerun()

    if not model_ready:
        if empty_state(
            "No trained model found",
            "Record gesture samples and train a classifier first so MudraForge can recognize your gestures.",
            button_label="Go to Add gesture",
            key="live_empty_add",
        ):
            st.switch_page("ui/pages/add_gesture.py")
    else:
        mapping_cfg = load_mapping_config(user_paths.mapping_path)
        prof_name = "presentation" if presentation else None
        resolved_prof, arm_g, prof_map = get_profile_mapping(mapping_cfg, prof_name)
        trained_labels: set[str] = set()
        try:
            art = joblib.load(user_paths.model_path)
            if isinstance(art, dict):
                trained_labels = {str(lbl) for lbl in art.get("labels", [])}
        except Exception:
            trained_labels = set()

        with card(
            "Active gestures & model readiness",
            f"Profile: '{resolved_prof}' • Arming gesture: '{arm_g}' (hold {settings.arm_hold_seconds:.1f}s or press 'a')",
        ):
            if arm_g not in trained_labels:
                st.warning(
                    f"'{arm_g}' is not in your trained model, so hands-free arming cannot trigger. "
                    f"Click the camera preview window and press 'a' to ARM, or record '{arm_g}' in Add gesture."
                )
            arm_status = "Ready in model" if arm_g in trained_labels else "Not recorded/trained yet (use 'a' key)"
            readiness_rows = [
                {
                    "Gesture": arm_g,
                    "Action": "Arm / Disarm toggle",
                    "Status": arm_status,
                }
            ]
            for g_name, act_key in prof_map.items():
                readiness_rows.append({
                    "Gesture": g_name,
                    "Action": ACTION_LABELS.get(act_key, act_key),
                    "Status": "Ready in model" if g_name in trained_labels else "Not recorded/trained yet",
                })
            st.dataframe(pd.DataFrame(readiness_rows), use_container_width=True, hide_index=True)

    col_events, col_keys = st.columns([1.4, 1])

    with col_events:
        with card("Recent activity", "Latest events recorded in results/events.csv"):
            if st.button("Refresh activity", icon=":material/refresh:"):
                st.rerun()
            events = read_recent_events(limit=20, events_path=user_paths.events_path)
            if not events:
                empty_state(
                    "No activity logged yet",
                    "Start the controller and hold your arm gesture for 1.5 seconds to see recognized gestures and actions here.",
                )
            else:
                table_df = pd.DataFrame([
                    {
                        "Time": e.timestamp.split("T")[-1],
                        "Gesture": e.gesture,
                        "Confidence": f"{e.confidence * 100:.0f}%",
                        "Action": e.action,
                        "State": "ARMED" if e.armed else "DISARMED",
                        "Mode": "Dry-run" if e.dry_run else "Live",
                    }
                    for e in events
                ])
                st.dataframe(table_df, use_container_width=True, hide_index=True)

    with col_keys:
        with card("Keyboard shortcut cheat sheet", "Active inside the OpenCV preview window"):
            st.markdown(
                """
                | Key | Action |
                | :--- | :--- |
                | **`a`** | Toggle **ARMED** / **DISARMED** |
                | **`r`** | Hot-reload `config/mapping.json` |
                | **`h`** | Toggle on-screen help overlay |
                | **`q`** / **`ESC`** | Quit controller cleanly |
                """
            )
            st.caption("Safety tip: Moving your mouse to a screen corner triggers PyAutoGUI FAILSAFE.")


render()
