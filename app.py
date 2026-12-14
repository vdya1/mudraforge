"""
MudraForge Live Application.
Captures webcam stream, classifies smoothed gestures, and dispatches safe OS actions.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Optional

from src.actions import ActionController
from src.env_checks import analyze_frame_environment
from src.features import normalize_landmarks
from src.hand_tracker import HandTracker, draw_hand_landmarks, open_camera
from src.hud import HudState, render_hud
from src.profiles import get_user_paths
from src.recognizer import GestureRecognizer, PredictionSmoother
from src.settings import load_settings
from src.sound import play_feedback_chime

logger = logging.getLogger("mudraforge.app")


def _get_screen_width() -> int:
    """Query screen width safely for corner window placement."""
    try:
        import tkinter as tk

        root = tk.Tk()
        root.withdraw()
        width = int(root.winfo_screenwidth())
        root.destroy()
        return width
    except Exception:
        return 1280


def run_live_app(
    dry_run: bool = True,
    presentation: bool = False,
    camera_index: Optional[int] = None,
    profile: Optional[str] = None,
    model_path: Optional[Path] = None,
    username: Optional[str] = None,
) -> int:
    """
    Run the MudraForge live gesture control loop.

    Starts DISARMED and in dry-run mode unless `dry_run=False` (--live) is passed.
    Returns 0 on normal exit, or 1 when prerequisites (model/camera) are missing.
    """
    import cv2

    user_paths = get_user_paths(username)
    settings = load_settings(user_paths.settings_path)
    chosen_model = Path(model_path) if model_path is not None else user_paths.model_path

    try:
        recognizer = GestureRecognizer(chosen_model)
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        print(f"\nMudraForge cannot start live control yet:\n  {exc}\n")
        return 1

    chosen_profile = "presentation" if presentation else profile
    controller = ActionController(
        config_path=user_paths.mapping_path,
        profile=chosen_profile,
        dry_run=dry_run,
        settings=settings,
        events_path=user_paths.events_path,
        screenshots_dir=user_paths.screenshots_dir,
    )
    arm_gesture_available = controller.arm_gesture in recognizer.labels
    controller.arm_gesture_available = arm_gesture_available
    if not arm_gesture_available:
        msg = (
            f"Arming gesture '{controller.arm_gesture}' is not in your trained model. "
            f"Click the preview window and press 'a' to ARM/DISARM, or record '{controller.arm_gesture}' in Add gesture."
        )
        logger.warning(msg)
        print(f"\nNOTE: {msg}\n")
    smoother = PredictionSmoother.from_settings(settings)

    cam_idx = camera_index if camera_index is not None else settings.camera_index
    try:
        cap = open_camera(cam_idx, settings.frame_width, settings.frame_height)
    except RuntimeError as exc:
        logger.error("%s", exc)
        print(f"\nCamera error:\n  {exc}\n")
        return 1

    window_name = (
        "MudraForge Presentation"
        if presentation
        else "MudraForge Live Control"
    )
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    if presentation:
        screen_w = _get_screen_width()
        cv2.resizeWindow(window_name, 320, 240)
        cv2.moveWindow(window_name, max(20, screen_w - 340), 20)
        try:
            cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)
        except Exception:
            pass
        print(
            "\nPRESENTATION MODE ACTIVE: Start your slideshow (press F5 in PowerPoint / "
            "Google Slides) and keep the slideshow window focused.\n"
            "Controls: hold open palm 1.5s to ARM/DISARM | 'a' arm | 'r' reload | 'q' quit.\n"
        )
    else:
        screen_w = _get_screen_width()
        win_w, win_h = (480, 360) if settings.accessibility_mode else (380, 285)
        cv2.resizeWindow(window_name, win_w, win_h)
        cv2.moveWindow(window_name, max(20, screen_w - win_w - 20), 20)
        try:
            cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)
        except Exception:
            pass

    mode_label = "DRY-RUN (safe)" if controller.dry_run else "LIVE (OS actions active)"
    logger.info(
        "Started MudraForge in %s | user=%s | profile=%s | model=%s | state=DISARMED.",
        mode_label,
        user_paths.username,
        controller.active_profile,
        recognizer.model_name,
    )

    prev_time = time.perf_counter()
    fps = 0.0
    show_help = False
    active_toast: Optional[str] = None
    toast_until: float = 0.0

    try:
        with HandTracker(
            max_hands=1,
            detection_confidence=settings.detection_confidence,
            tracking_confidence=settings.tracking_confidence,
        ) as tracker:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    logger.warning("Failed to read frame from camera %d.", cam_idx)
                    break

                mirrored, detection = tracker.track_frame(frame)
                env_warnings = tuple(analyze_frame_environment(mirrored, detection))

                now_perf = time.perf_counter()
                dt = now_perf - prev_time
                prev_time = now_perf
                if dt > 0:
                    fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)

                smoothed_label: Optional[str] = None
                smoothed_conf: float = 0.0
                hand_present = detection is not None

                if detection is not None:
                    draw_hand_landmarks(mirrored, detection)
                    vec = normalize_landmarks(detection.landmarks, detection.handedness)
                    raw_label, raw_conf = recognizer.predict(vec)
                    smoothed = smoother.update((raw_label, raw_conf))
                    if smoothed is not None:
                        smoothed_label, smoothed_conf = smoothed
                else:
                    smoother.update(None)

                now_mono = time.monotonic()
                outcome = controller.update(
                    gesture=smoothed_label,
                    confidence=smoothed_conf,
                    hand_present=hand_present,
                    now=now_mono,
                )
                if outcome.triggered:
                    if outcome.action in ("arm", "disarm"):
                        play_feedback_chime(str(outcome.action), enabled=settings.sound_feedback)
                    else:
                        play_feedback_chime("action", enabled=settings.sound_feedback)

                if outcome.toast:
                    active_toast = outcome.toast
                    toast_until = now_mono + 1.5
                elif now_mono > toast_until:
                    active_toast = None

                hud_state = HudState(
                    armed=outcome.armed,
                    dry_run=outcome.dry_run,
                    presentation=presentation,
                    gesture=smoothed_label,
                    confidence=smoothed_conf,
                    mapped_action=outcome.mapped_action,
                    arm_progress=outcome.arm_progress,
                    fps=fps,
                    profile=outcome.profile,
                    toast=active_toast,
                    show_help=show_help,
                    mapping=controller.mapping,
                    env_warnings=env_warnings,
                    large_hud=settings.accessibility_mode,
                    arm_gesture=controller.arm_gesture,
                    arm_gesture_available=arm_gesture_available,
                )
                render_hud(mirrored, hud_state)

                cv2.imshow(window_name, mirrored)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("a"):
                    new_armed = controller.toggle_arm(now=now_mono)
                    play_feedback_chime("arm" if new_armed else "disarm", enabled=settings.sound_feedback)
                    active_toast = "ARMED" if new_armed else "DISARMED"
                    toast_until = now_mono + 1.5
                elif key == ord("r"):
                    controller.reload_mapping()
                    arm_gesture_available = controller.arm_gesture in recognizer.labels
                    controller.arm_gesture_available = arm_gesture_available
                    active_toast = f"Reloaded '{controller.active_profile}'"
                    toast_until = now_mono + 1.5
                elif key == ord("h"):
                    show_help = not show_help
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for app.py."""
    parser = argparse.ArgumentParser(
        description="MudraForge - Real-time Hand-Gesture Desktop Controller"
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Run safely without sending real keystrokes or audio commands (default).",
    )
    mode_group.add_argument(
        "--live",
        action="store_true",
        help="Enable live OS actions when ARMED.",
    )
    parser.add_argument(
        "--presentation",
        action="store_true",
        help="Launch compact top-right corner preview using the 'presentation' profile.",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help="Override camera device index from config/settings.json.",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Override active profile from config/mapping.json (ignored with --presentation).",
    )
    parser.add_argument(
        "--user",
        type=str,
        default=None,
        help="Use a named user profile folder under users/<name>/ (default: active user).",
    )
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = build_arg_parser().parse_args()
    dry_run = not args.live
    exit_code = run_live_app(
        dry_run=dry_run,
        presentation=args.presentation,
        camera_index=args.camera,
        profile=args.profile,
        username=args.user,
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
