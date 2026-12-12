"""
CLI script to record labeled hand-gesture samples into data/gestures.csv.
Video frames stay in memory and are never saved; only 63-D feature vectors are stored.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.recorder import (
    DEFAULT_DATASET_PATH,
    DEFAULT_GESTURES,
    RECORDING_TIPS,
    GestureRecorder,
    validate_label,
)
from src.settings import load_settings


def _record_gesture_sessions(
    gesture: str,
    sessions: int,
    samples: int,
    countdown: int,
    camera: int,
    csv_path: Path,
    tip: str | None,
) -> None:
    """Record one or more sessions for a single gesture label."""
    cleaned = validate_label(gesture)
    for idx in range(sessions):
        round_tip = tip or RECORDING_TIPS[idx % len(RECORDING_TIPS)]
        print(f"\n--- Gesture '{cleaned}' | Session {idx + 1}/{sessions} ---")
        print(f"Tip: {round_tip}")
        if cleaned == "neutral":
            print("Note: Hold a relaxed hand and natural in-between poses so idle frames are ignored.")
        recorder = GestureRecorder(csv_path=csv_path)
        count = recorder.record_from_camera(
            label=cleaned,
            target_samples=samples,
            countdown_seconds=countdown,
            camera_index=camera,
            tip_text=round_tip,
        )
        print(f"Saved {count} samples (session_id={recorder.session_id}) -> {csv_path}")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    settings = load_settings()

    parser = argparse.ArgumentParser(
        description="Record labeled hand-gesture 63-D feature vectors for MudraForge."
    )
    parser.add_argument(
        "--gesture",
        type=str,
        default=None,
        help=f"Gesture label to record (defaults include: {', '.join(DEFAULT_GESTURES)})",
    )
    parser.add_argument(
        "--all-defaults",
        action="store_true",
        help="Walk through recording all 6 default gestures (including neutral).",
    )
    parser.add_argument(
        "--sessions",
        type=int,
        default=1,
        help="Number of recording sessions per gesture (recommended: 3).",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=settings.samples_per_session,
        help=f"Samples per session (default: {settings.samples_per_session}).",
    )
    parser.add_argument(
        "--countdown",
        type=int,
        default=settings.countdown_seconds,
        help=f"Countdown seconds before recording starts (default: {settings.countdown_seconds}).",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=settings.camera_index,
        help=f"Camera device index (default: {settings.camera_index}).",
    )
    parser.add_argument(
        "--tip",
        type=str,
        default=None,
        help="Optional coaching tip shown during recording.",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help=f"Output dataset CSV path (default: {DEFAULT_DATASET_PATH}).",
    )
    args = parser.parse_args()

    gestures_to_record: List[str]
    if args.all_defaults:
        gestures_to_record = list(DEFAULT_GESTURES)
    elif args.gesture:
        gestures_to_record = [validate_label(args.gesture)]
    else:
        print("Default gestures:", ", ".join(DEFAULT_GESTURES))
        chosen = input("Enter gesture name to record (e.g., open_palm): ").strip()
        gestures_to_record = [validate_label(chosen)]

    for gesture in gestures_to_record:
        _record_gesture_sessions(
            gesture=gesture,
            sessions=max(1, args.sessions),
            samples=max(1, args.samples),
            countdown=max(0, args.countdown),
            camera=args.camera,
            csv_path=args.csv,
            tip=args.tip,
        )


if __name__ == "__main__":
    main()
