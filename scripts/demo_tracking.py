"""
Live hand tracking verification script for Phase 1.
Displays mirrored webcam feed, MediaPipe skeleton, handedness, and real-time FPS.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import cv2

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.features import normalize_landmarks
from src.hand_tracker import HandTracker, draw_hand_landmarks, open_camera
from src.settings import load_settings

logger = logging.getLogger("mudraforge.demo_tracking")


def run_demo(camera_index: int) -> None:
    """Open webcam, run HandTracker, and display skeleton overlay until 'q' is pressed."""
    settings = load_settings()
    cap = open_camera(
        camera_index=camera_index,
        width=settings.frame_width,
        height=settings.frame_height,
    )
    window_name = "MudraForge - Phase 1 Tracking Demo"
    prev_time = time.perf_counter()
    fps = 0.0

    try:
        with HandTracker(
            max_hands=1,
            detection_confidence=settings.detection_confidence,
            tracking_confidence=settings.tracking_confidence,
        ) as tracker:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    logger.warning("Failed to read frame from camera %d.", camera_index)
                    break

                mirrored, detection = tracker.track_frame(frame)

                now = time.perf_counter()
                dt = now - prev_time
                prev_time = now
                if dt > 0:
                    fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)

                status_text = "No hand detected"
                if detection is not None:
                    draw_hand_landmarks(mirrored, detection)
                    vec = normalize_landmarks(detection.landmarks, detection.handedness)
                    status_text = (
                        f"{detection.handedness} ({detection.score:.2f}) | "
                        f"vec={vec.shape[0]}D"
                    )

                cv2.rectangle(mirrored, (10, 10), (380, 72), (32, 33, 36), -1)
                cv2.putText(
                    mirrored,
                    status_text,
                    (20, 36),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    mirrored,
                    f"FPS: {fps:.1f}  |  Press 'q' to quit",
                    (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (180, 210, 255),
                    1,
                    cv2.LINE_AA,
                )

                cv2.imshow(window_name, mirrored)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    settings = load_settings()
    parser = argparse.ArgumentParser(description="MudraForge Phase 1 Hand Tracking Demo")
    parser.add_argument(
        "--camera",
        type=int,
        default=settings.camera_index,
        help=f"Camera device index (default: {settings.camera_index})",
    )
    args = parser.parse_args()
    run_demo(args.camera)


if __name__ == "__main__":
    main()
