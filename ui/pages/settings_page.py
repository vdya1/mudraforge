"""
Settings page for MudraForge dashboard.
Configures smoothing, safety timing, camera parameters, and accessibility toggles.
"""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.actions import load_mapping_config, save_mapping_config
from src.profiles import get_user_paths, set_active_user
from src.settings import Settings, load_settings, reset_settings, save_settings
from ui.components import card, page_header

RESOLUTION_OPTIONS = {
    "640 × 480 (Recommended CPU default)": (640, 480),
    "1280 × 720 (HD)": (1280, 720),
    "320 × 240 (Fastest low-CPU)": (320, 240),
}


@st.dialog("Reset settings to defaults")
def _confirm_reset_dialog(settings_path: Path) -> None:
    st.warning("Reset all tracking, smoothing, safety, and camera settings to factory defaults?")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Cancel", use_container_width=True):
            st.rerun()
    with c2:
        if st.button("Reset defaults", type="primary", use_container_width=True):
            reset_settings(settings_path)
            st.toast("Settings restored to defaults.", icon="🔄")
            st.rerun()


def render() -> None:
    user_paths = get_user_paths()
    page_header(
        "Settings",
        f"Tune prediction stability, safety timers, camera, and user profiles (user: {user_paths.username}).",
    )

    current = load_settings(user_paths.settings_path)

    with card("User profiles", "Isolate datasets, trained models, mappings, and results per user"):
        st.caption(f"Active user: **{user_paths.username}** (`{user_paths.root}`)")
        u_col, btn_col = st.columns([2, 1])
        with u_col:
            new_user = st.text_input(
                "New user profile name",
                placeholder="e.g. demo_user",
                label_visibility="collapsed",
                key="settings_new_user_input",
            )
        with btn_col:
            if st.button("Create & switch user", use_container_width=True):
                try:
                    created = set_active_user(new_user)
                    st.toast(f"Switched to user '{created.username}'.", icon="👤")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

    st.write("")

    with card("Smoothing & Recognition"):
        smoothing_window = st.slider(
            "Smoothing window (frames)",
            min_value=3,
            max_value=15,
            value=current.smoothing_window,
            help="Number of recent frames inspected by PredictionSmoother.",
        )
        st.caption("Number of recent frames evaluated together to eliminate single-frame flicker.")

        min_votes = st.slider(
            "Minimum matching votes",
            min_value=1,
            max_value=smoothing_window,
            value=min(current.min_votes, smoothing_window),
            help="How many frames inside the window must agree on the same gesture.",
        )
        st.caption("Higher votes prevent false triggers; lower votes feel slightly snappier.")

        min_confidence = st.slider(
            "Minimum average confidence",
            min_value=0.30,
            max_value=0.99,
            value=float(current.min_confidence),
            step=0.05,
            help="Average classifier probability required across matching votes.",
        )
        st.caption("Rejects uncertain or in-between hand poses below this confidence score.")

    st.write("")
    with card("Safety & Timing"):
        c1, c2 = st.columns(2)
        with c1:
            cooldown_seconds = st.slider(
                "Discrete action cooldown (seconds)",
                min_value=0.2,
                max_value=3.0,
                value=float(current.cooldown_seconds),
                step=0.1,
            )
            st.caption("Minimum wait time after firing a single-shot action like Next slide.")

            arm_hold_seconds = st.slider(
                "Arming hold duration (seconds)",
                min_value=0.5,
                max_value=4.0,
                value=float(current.arm_hold_seconds),
                step=0.1,
            )
            st.caption("How long to hold the arm gesture before toggling ARMED/DISARMED.")

        with c2:
            auto_disarm_seconds = st.slider(
                "Auto-disarm timeout (seconds)",
                min_value=1.0,
                max_value=15.0,
                value=float(current.auto_disarm_seconds),
                step=0.5,
            )
            st.caption("Automatically disarms control if no hand is visible for this duration.")

            no_hand_clear = st.slider(
                "No-hand buffer clear (frames)",
                min_value=3,
                max_value=30,
                value=int(current.no_hand_clear_frames),
            )
            st.caption("Clears the smoothing history after this many consecutive empty frames.")

    st.write("")
    with card("Camera & Accessibility"):
        cam_col, res_col = st.columns(2)
        with cam_col:
            camera_index = st.number_input(
                "Default camera index",
                min_value=0,
                max_value=10,
                value=int(current.camera_index),
                step=1,
            )
            st.caption("0 is usually the built-in laptop webcam; 1+ for external USB cameras.")

        with res_col:
            current_res = (current.frame_width, current.frame_height)
            res_keys = list(RESOLUTION_OPTIONS.keys())
            res_vals = list(RESOLUTION_OPTIONS.values())
            res_idx = res_vals.index(current_res) if current_res in res_vals else 0
            chosen_res_label = st.selectbox("Camera resolution", options=res_keys, index=res_idx)
            frame_w, frame_h = RESOLUTION_OPTIONS[chosen_res_label]
            st.caption("640×480 gives fast CPU inference while keeping landmarks crisp.")

        t1, t2 = st.columns(2)
        with t1:
            sound_feedback = st.toggle(
                "Sound feedback",
                value=bool(current.sound_feedback),
            )
            st.caption("Plays non-blocking audio chimes on arm, disarm, and triggered actions (Windows).")
        with t2:
            accessibility_mode = st.toggle(
                "Accessibility mode",
                value=bool(current.accessibility_mode),
            )
            st.caption("Extends arming hold (>=2.5s), discrete cooldown (>=1.5s), and enlarges the OpenCV HUD.")

    st.write("")
    save_col, reset_col, _ = st.columns([1, 1, 2])
    with save_col:
        if st.button("Save settings", type="primary", icon=":material/save:", use_container_width=True):
            try:
                updated = Settings(
                    camera_index=int(camera_index),
                    frame_width=int(frame_w),
                    frame_height=int(frame_h),
                    detection_confidence=current.detection_confidence,
                    tracking_confidence=current.tracking_confidence,
                    smoothing_window=int(smoothing_window),
                    min_votes=int(min_votes),
                    min_confidence=float(min_confidence),
                    no_hand_clear_frames=int(no_hand_clear),
                    cooldown_seconds=float(cooldown_seconds),
                    continuous_interval_seconds=current.continuous_interval_seconds,
                    arm_hold_seconds=float(arm_hold_seconds),
                    auto_disarm_seconds=float(auto_disarm_seconds),
                    samples_per_session=current.samples_per_session,
                    countdown_seconds=current.countdown_seconds,
                    sound_feedback=bool(sound_feedback),
                    accessibility_mode=bool(accessibility_mode),
                )
                save_settings(updated, user_paths.settings_path)
                mapping_cfg = load_mapping_config(user_paths.mapping_path)
                mapping_cfg["arm_hold_seconds"] = float(arm_hold_seconds)
                save_mapping_config(mapping_cfg, user_paths.mapping_path)
                st.toast("Settings saved successfully!", icon="✅")
            except ValueError as exc:
                st.error(f"Could not save settings: {exc}")

    with reset_col:
        if st.button("Reset to defaults", icon=":material/restart_alt:", use_container_width=True):
            _confirm_reset_dialog(user_paths.settings_path)


render()
