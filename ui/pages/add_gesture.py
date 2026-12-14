"""
Add Gesture 5-step wizard page for MudraForge dashboard.
Guides the user through: Name & action -> Record -> Quality check -> Train -> Test & save.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import streamlit as st

from src.actions import (
    ACTION_LABELS,
    AVAILABLE_ACTIONS,
    get_assigned_actions,
    get_available_actions_for_gesture,
    load_mapping_config,
    save_mapping_config,
)
from src.gesture_quality import evaluate_gesture_quality
from src.profiles import get_user_paths
from src.recorder import (
    RECORDING_TIPS,
    load_dataset_if_exists,
    summarize_dataset,
    validate_label,
)
from src.settings import PROJECT_ROOT, load_settings
from src.trainer import list_archived_models, rollback_model, train_and_compare
from ui.components import (
    action_chip_html,
    card,
    page_header,
    status_chip_html,
    stepper,
    traffic_light_card,
)
from ui.process_manager import get_running_process, start_live_process, stop_live_process

WIZARD_STEPS = [
    "Name & action",
    "Record",
    "Quality check",
    "Train",
    "Test & save",
]
_REC_PROC_KEY = "wizard_recorder_process"


def _get_recorder_proc() -> Optional[subprocess.Popen]:
    proc = st.session_state.get(_REC_PROC_KEY)
    if proc is not None and proc.poll() is not None:
        st.session_state[_REC_PROC_KEY] = None
        return None
    return proc


def _start_recorder_subprocess(
    gesture: str,
    samples: int,
    countdown: int,
    camera: int,
    tip: str,
    csv_path: Path,
) -> None:
    existing = _get_recorder_proc()
    if existing is not None:
        existing.terminate()
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "record_gestures.py"),
        "--gesture",
        gesture,
        "--sessions",
        "1",
        "--samples",
        str(samples),
        "--countdown",
        str(countdown),
        "--camera",
        str(camera),
        "--tip",
        tip,
        "--csv",
        str(csv_path),
    ]
    st.session_state[_REC_PROC_KEY] = subprocess.Popen(cmd, cwd=str(PROJECT_ROOT))


def _read_gesture_counts(gesture: str, dataset_path: Path) -> tuple[int, int]:
    df = load_dataset_if_exists(dataset_path)
    if df is None:
        return 0, 0
    for item in summarize_dataset(df):
        if item.label == gesture:
            return item.sample_count, item.session_count
    return 0, 0


def _read_best_model_summary(model_path: Path) -> Optional[Dict[str, Any]]:
    if not model_path.exists():
        return None
    try:
        data = joblib.load(model_path)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


@st.fragment(run_every=1.5)
def _live_recording_progress(gesture: str, dataset_path_str: str) -> None:
    samples, sessions = _read_gesture_counts(gesture, Path(dataset_path_str))
    proc = _get_recorder_proc()
    if proc is not None:
        st.info(f"Camera recorder is active for **{gesture}**... Hold your pose after the 3s countdown.")
    st.progress(min(1.0, samples / 600.0), text=f"Recorded for '{gesture}': {samples} samples across {sessions} session(s) (goal: ≥100 samples, 3 sessions)")


def render() -> None:
    user_paths = get_user_paths()
    page_header(
        "Add gesture",
        f"Create or re-record a custom gesture in 5 guided steps without writing code (user: {user_paths.username}).",
    )

    if "wizard_step" not in st.session_state:
        st.session_state["wizard_step"] = 0
    if "wizard_prefill_gesture" in st.session_state:
        st.session_state["wizard_gesture_name"] = st.session_state.pop("wizard_prefill_gesture")
        st.session_state["wizard_step"] = 0

    step = int(st.session_state["wizard_step"])
    stepper(WIZARD_STEPS, step)

    settings = load_settings(user_paths.settings_path)
    mapping_cfg = load_mapping_config(user_paths.mapping_path)

    # ------------------------------------------------------------------
    # STEP 1: Name and action
    # ------------------------------------------------------------------
    if step == 0:
        with card("Step 1 — Name your gesture & pick an action"):
            default_name = st.session_state.get("wizard_gesture_name", "")
            raw_name = st.text_input(
                "Gesture name (lowercase, letters/numbers/underscores, no spaces)",
                value=default_name,
                placeholder="e.g., swipe_right or thumbs_down",
            )

            valid_name: Optional[str] = None
            name_error: Optional[str] = None
            if raw_name.strip():
                try:
                    valid_name = validate_label(raw_name)
                except ValueError as exc:
                    name_error = str(exc)

            if name_error:
                st.error(name_error)

            existing_df = load_dataset_if_exists(user_paths.dataset_path)
            existing_labels = set(existing_df["label"].unique()) if existing_df is not None else set()
            if valid_name and valid_name in existing_labels:
                st.info(f"'{valid_name}' already exists in your dataset — continuing will add more sessions to it.")

            arm_gesture = str(mapping_cfg.get("arm_gesture", "open_palm"))
            is_reserved = valid_name in (arm_gesture, "neutral")
            if valid_name == arm_gesture:
                st.info(
                    f"'{arm_gesture}' is reserved as the arming/disarming toggle gesture and cannot trigger another action."
                )
            elif valid_name == "neutral":
                st.info("'neutral' is reserved as the idle pose and never triggers an action.")

            assigned = get_assigned_actions(
                mapping_cfg,
                profile_name="default",
                exclude_gesture=valid_name,
            )
            free_actions = get_available_actions_for_gesture(
                mapping_cfg,
                profile_name="default",
                current_gesture=valid_name,
            )

            action_choices = [*free_actions, "(None — arming / neutral only)"]
            saved_action = st.session_state.get("wizard_action")
            if is_reserved:
                default_action = "(None — arming / neutral only)"
            elif saved_action in free_actions:
                default_action = saved_action
            else:
                default_action = action_choices[0]
            action_idx = action_choices.index(default_action)
            chosen_action = st.selectbox(
                "Action to trigger when armed",
                options=action_choices,
                index=action_idx,
                disabled=is_reserved,
                format_func=lambda k: ACTION_LABELS.get(k, k),
            )

            if not is_reserved and not free_actions:
                st.warning(
                    "All actions are currently assigned to existing gestures. "
                    "Free or edit an action on the Gestures page, or record this gesture as unmapped."
                )

            if assigned:
                blocked_lines = "  •  ".join(
                    f"🔒 **{ACTION_LABELS.get(act, act)}** → `{owner}`"
                    for act, owner in assigned.items()
                )
                st.caption(f"Blocked (already assigned): {blocked_lines}")

            preview_label = valid_name or "gesture_name"
            preview_act = None if (is_reserved or chosen_action.startswith("(")) else chosen_action
            st.markdown(
                f"Live preview: {status_chip_html(preview_label, tone='neutral')} {action_chip_html(preview_act)}",
                unsafe_allow_html=True,
            )

            st.write("")
            if st.button(
                "Next: Record samples",
                type="primary",
                disabled=valid_name is None,
                help="Enter a valid gesture name without spaces to continue." if valid_name is None else None,
            ):
                st.session_state["wizard_gesture_name"] = valid_name
                st.session_state["wizard_action"] = preview_act
                st.session_state["wizard_step"] = 1
                st.rerun()

    # ------------------------------------------------------------------
    # STEP 2: Record 3 rounds
    # ------------------------------------------------------------------
    elif step == 1:
        gesture = st.session_state.get("wizard_gesture_name", "")
        if not gesture:
            st.session_state["wizard_step"] = 0
            st.rerun()

        with card(f"Step 2 — Record '{gesture}' (recommended: 3 rounds)"):
            st.markdown(
                """
                Varying distance, tilt, and lighting across 3 sessions helps your model generalize:
                1. **Round 1:** Hold steady at normal distance from the webcam.
                2. **Round 2:** Move slightly closer and farther from the lens.
                3. **Round 3:** Slightly tilt your hand angle under varied lighting.
                """
            )
            round_choice = st.radio(
                "Select recording round tip",
                options=[0, 1, 2],
                format_func=lambda idx: RECORDING_TIPS[idx],
                horizontal=False,
            )
            samples_target = st.slider(
                "Samples per round",
                min_value=50,
                max_value=300,
                value=settings.samples_per_session,
                step=25,
            )

            rec_proc = _get_recorder_proc()
            c1, c2 = st.columns(2)
            with c1:
                if st.button(
                    "Open camera and record",
                    type="primary",
                    icon=":material/videocam:",
                    disabled=rec_proc is not None,
                    use_container_width=True,
                ):
                    _start_recorder_subprocess(
                        gesture=gesture,
                        samples=int(samples_target),
                        countdown=settings.countdown_seconds,
                        camera=settings.camera_index,
                        tip=RECORDING_TIPS[round_choice],
                        csv_path=user_paths.dataset_path,
                    )
                    st.rerun()
            with c2:
                if st.button(
                    "Stop camera recorder",
                    icon=":material/stop:",
                    disabled=rec_proc is None,
                    use_container_width=True,
                ):
                    if rec_proc is not None:
                        rec_proc.terminate()
                        st.session_state[_REC_PROC_KEY] = None
                    st.rerun()

            _live_recording_progress(gesture, str(user_paths.dataset_path))

            samples, _ = _read_gesture_counts(gesture, user_paths.dataset_path)
            nav_prev, nav_next = st.columns(2)
            with nav_prev:
                if st.button("Back: Name & action", use_container_width=True):
                    st.session_state["wizard_step"] = 0
                    st.rerun()
            with nav_next:
                if st.button(
                    "Next: Quality check",
                    type="primary",
                    disabled=samples == 0,
                    help="Record at least 1 sample first." if samples == 0 else None,
                    use_container_width=True,
                ):
                    st.session_state["wizard_step"] = 2
                    st.rerun()

    # ------------------------------------------------------------------
    # STEP 3: Quality check
    # ------------------------------------------------------------------
    elif step == 2:
        gesture = st.session_state.get("wizard_gesture_name", "")
        with card(f"Step 3 — Quality check for '{gesture}'"):
            report = evaluate_gesture_quality(
                gesture,
                csv_path=user_paths.dataset_path,
                results_dir=user_paths.results_dir,
                model_path=user_paths.model_path,
            )
            traffic_light_card(
                report.samples_check.name,
                report.samples_check.status,
                report.samples_check.summary,
                report.samples_check.advice,
            )
            traffic_light_card(
                report.similarity_check.name,
                report.similarity_check.status,
                report.similarity_check.summary,
                report.similarity_check.advice,
            )
            traffic_light_card(
                report.confusion_check.name,
                report.confusion_check.status,
                report.confusion_check.summary,
                report.confusion_check.advice,
            )

            nav_prev, nav_next = st.columns(2)
            with nav_prev:
                if st.button("Back: Record more", use_container_width=True):
                    st.session_state["wizard_step"] = 1
                    st.rerun()
            with nav_next:
                if st.button("Next: Train model", type="primary", use_container_width=True):
                    st.session_state["wizard_step"] = 3
                    st.rerun()

    # ------------------------------------------------------------------
    # STEP 4: Train
    # ------------------------------------------------------------------
    elif step == 3:
        gesture = st.session_state.get("wizard_gesture_name", "")
        df = load_dataset_if_exists(user_paths.dataset_path)
        n_classes = int(df["label"].nunique()) if df is not None else 0

        with card(f"Step 4 — Retrain classifier with '{gesture}'"):
            if n_classes < 2:
                st.warning(
                    f"Only {n_classes} gesture class found in dataset. Record at least 2 classes "
                    "(for example, 'open_palm', 'neutral', and your gesture) before training."
                )

            if st.button(
                "Train models now",
                type="primary",
                icon=":material/model_training:",
                disabled=n_classes < 2,
            ):
                prev_info = _read_best_model_summary(user_paths.model_path)
                prev_acc = (prev_info or {}).get("metrics", {}).get("holdout_accuracy")
                with st.spinner("Training KNN, RandomForest, SVM, and LogisticRegression on CPU..."):
                    summary = train_and_compare(
                        csv_path=user_paths.dataset_path,
                        models_dir=user_paths.models_dir,
                        results_dir=user_paths.results_dir,
                    )
                new_acc = next(
                    r.holdout_accuracy for r in summary.results if r.is_best
                )
                st.session_state["wizard_train_result"] = {
                    "best_model": summary.best_model_name,
                    "new_acc": new_acc,
                    "prev_acc": prev_acc,
                    "warning": summary.warning,
                }
                st.toast(f"Trained! Winner: {summary.best_model_name}", icon="🎉")
                st.rerun()

            train_res = st.session_state.get("wizard_train_result")
            if train_res:
                new_acc = float(train_res["new_acc"])
                prev_acc = train_res.get("prev_acc")
                delta_str = ""
                if isinstance(prev_acc, (int, float)):
                    delta = (new_acc - float(prev_acc)) * 100.0
                    delta_str = f" ({delta:+.1f}% vs previous model)"

                st.success(
                    f"Winning model: **{train_res['best_model']}** — Hold-out accuracy: "
                    f"**{new_acc * 100:.1f}%**{delta_str}"
                )
                if train_res.get("warning"):
                    st.warning(train_res["warning"])

                post_report = evaluate_gesture_quality(
                    gesture,
                    csv_path=user_paths.dataset_path,
                    results_dir=user_paths.results_dir,
                    model_path=user_paths.model_path,
                )
                traffic_light_card(
                    post_report.confusion_check.name,
                    post_report.confusion_check.status,
                    post_report.confusion_check.summary,
                    post_report.confusion_check.advice,
                )

                if list_archived_models(user_paths.archive_dir):
                    if st.button("Rollback to previous model", icon=":material/undo:"):
                        rollback_model(
                            model_path=user_paths.model_path,
                            archive_dir=user_paths.archive_dir,
                        )
                        st.session_state.pop("wizard_train_result", None)
                        st.toast("Rolled back to previous model.", icon="↩️")
                        st.rerun()

            nav_prev, nav_next = st.columns(2)
            with nav_prev:
                if st.button("Back: Quality check", use_container_width=True):
                    st.session_state["wizard_step"] = 2
                    st.rerun()
            with nav_next:
                model_exists = user_paths.model_path.exists()
                if st.button(
                    "Next: Test & save",
                    type="primary",
                    disabled=not model_exists,
                    use_container_width=True,
                ):
                    st.session_state["wizard_step"] = 4
                    st.rerun()

    # ------------------------------------------------------------------
    # STEP 5: Test and save
    # ------------------------------------------------------------------
    else:
        gesture = st.session_state.get("wizard_gesture_name", "")
        chosen_action = st.session_state.get("wizard_action")

        with card(f"Step 5 — Dry-run test & save mapping for '{gesture}'"):
            st.markdown(
                f"""
                1. Click **Test in dry-run** below (safe mode — no keys will actually be pressed).
                2. Hold **`{mapping_cfg.get('arm_gesture', 'open_palm')}`** for 1.5s to ARM, then perform **`{gesture}`**.
                3. Confirm the bottom toast shows **{ACTION_LABELS.get(chosen_action, 'your gesture')}**, press **`q`** to close, and save below.
                """
            )
            running = get_running_process() is not None
            t1, t2 = st.columns(2)
            with t1:
                if st.button(
                    "Test in dry-run",
                    type="primary",
                    icon=":material/science:",
                    disabled=running or not user_paths.model_path.exists(),
                    use_container_width=True,
                ):
                    start_live_process(
                        live=False,
                        presentation=False,
                        camera_index=settings.camera_index,
                        username=user_paths.username,
                    )
                    st.toast("Dry-run window launched! Press 'q' when done testing.", icon="🧪")
                    st.rerun()
            with t2:
                if st.button(
                    "Stop dry-run window",
                    icon=":material/stop:",
                    disabled=not running,
                    use_container_width=True,
                ):
                    stop_live_process()
                    st.rerun()

            st.write("")
            allow_pres = chosen_action in ("next_slide", "prev_slide")
            use_in_pres = st.checkbox(
                "Use in presentation mode",
                value=allow_pres,
                disabled=not allow_pres,
                help=(
                    "Presentation mode only allows next_slide or prev_slide actions."
                    if not allow_pres
                    else "Add this gesture to the 'presentation' profile."
                ),
            )

            s1, s2 = st.columns(2)
            with s1:
                if st.button("Back: Train", use_container_width=True):
                    st.session_state["wizard_step"] = 3
                    st.rerun()
            with s2:
                if st.button("Save mapping", type="primary", icon=":material/save:", use_container_width=True):
                    cfg = load_mapping_config(user_paths.mapping_path)
                    arm_gesture = str(cfg.get("arm_gesture", "open_palm"))
                    assigned_now = get_assigned_actions(
                        cfg,
                        profile_name="default",
                        exclude_gesture=gesture,
                    )
                    if gesture in (arm_gesture, "neutral"):
                        st.info(f"'{gesture}' is reserved ({'arming toggle' if gesture == arm_gesture else 'idle/neutral'}) and was not mapped to an action.")
                    elif chosen_action and chosen_action in assigned_now:
                        st.error(
                            f"Action '{ACTION_LABELS.get(chosen_action, chosen_action)}' is already assigned to "
                            f"'{assigned_now[chosen_action]}'. Choose another action or update it on the Gestures page."
                        )
                        st.stop()
                    elif chosen_action:
                        cfg["profiles"]["default"]["mapping"][gesture] = chosen_action
                        if allow_pres and use_in_pres:
                            cfg["profiles"]["presentation"]["mapping"][gesture] = chosen_action
                        else:
                            cfg["profiles"]["presentation"]["mapping"].pop(gesture, None)
                    save_mapping_config(cfg, user_paths.mapping_path)
                    st.toast(f"Saved '{gesture}'!", icon="✅")
                    st.session_state["wizard_step"] = 0
                    st.session_state.pop("wizard_train_result", None)
                    st.switch_page("ui/pages/gestures.py")


render()
