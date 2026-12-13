"""
False-trigger safety evaluation script for MudraForge.
Monitors resting/neutral hand or empty scene while ARMED (dry-run) for 60s and saves results/false_triggers.json.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.actions import ActionController
from src.features import normalize_landmarks
from src.hand_tracker import HandTracker, draw_hand_landmarks, open_camera
from src.recognizer import DEFAULT_MODEL_PATH, GestureRecognizer, PredictionSmoother
from src.settings import load_settings
from src.trainer import DEFAULT_RESULTS_DIR

logger = logging.getLogger("mudraforge.false_trigger_test")


def summarize_false_triggers(
    triggered_events: List[Dict[str, object]],
    duration_seconds: float,
    frames_processed: int,
) -> Dict[str, object]:
    """Compute false trigger counts and rate per minute."""
    count = len(triggered_events)
    minutes = max(1e-6, duration_seconds / 60.0)
    rate_per_min = float(count / minutes)
    return {
        "duration_seconds": round(float(duration_seconds), 2),
        "frames_processed": int(frames_processed),
        "false_triggers": count,
        "false_triggers_per_min": round(rate_per_min, 3),
        "events": triggered_events,
        "tested_at": datetime.now().isoformat(timespec="seconds"),
    }


def save_false_trigger_results(
    summary: Dict[str, object],
    triggered_events: List[Dict[str, object]],
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> Path:
    """Save false-trigger summary JSON and CSV to results/."""
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / "false_triggers.json"
    csv_path = results_dir / "false_triggers.csv"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(triggered_events or [{"elapsed_s": 0.0, "gesture": "none", "action": "none"}]).to_csv(
        csv_path, index=False
    )
    return json_path


def run_false_trigger_test(
    duration_seconds: float = 60.0,
    camera_index: Optional[int] = None,
    synthetic: bool = False,
    model_path: Path = DEFAULT_MODEL_PATH,
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> int:
    """Run resting-hand / idle safety test in dry-run ARMED state."""
    settings = load_settings()
    try:
        recognizer = GestureRecognizer(model_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"\nCannot run false-trigger test:\n  {exc}\n")
        return 1

    smoother = PredictionSmoother.from_settings(settings)
    controller = ActionController(
        dry_run=True,
        settings=settings,
        events_path=results_dir / "events.csv",
    )
    controller.toggle_arm(now=0.0)  # Arm in dry-run so we test real smoother/neutral protection

    triggered_events: List[Dict[str, object]] = []
    frames_processed = 0
    start = time.monotonic()

    if synthetic:
        # Simulate 100 frames with no hand present
        for i in range(100):
            frames_processed += 1
            smoother.update(None)
            out = controller.update(None, 0.0, hand_present=False, now=0.1 * (i + 1))
            if out.triggered and out.action not in ("arm", "disarm"):
                triggered_events.append({
                    "elapsed_s": round(0.1 * (i + 1), 2),
                    "gesture": "none",
                    "action": out.action,
                })
        elapsed = duration_seconds
    else:
        import cv2

        cam_idx = camera_index if camera_index is not None else settings.camera_index
        cap = open_camera(cam_idx, settings.frame_width, settings.frame_height)
        window_name = "MudraForge - False Trigger Test"
        try:
            with HandTracker(
                max_hands=1,
                detection_confidence=settings.detection_confidence,
                tracking_confidence=settings.tracking_confidence,
            ) as tracker:
                while (time.monotonic() - start) < duration_seconds:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    frames_processed += 1
                    mirrored, det = tracker.track_frame(frame)
                    now_ts = time.monotonic()

                    # Keep controller armed throughout test to stress-test false triggers
                    if not controller.armed:
                        controller.armed = True

                    smoothed_lbl: Optional[str] = None
                    smoothed_conf = 0.0
                    if det is not None:
                        draw_hand_landmarks(mirrored, det)
                        vec = normalize_landmarks(det.landmarks, det.handedness)
                        raw_lbl, raw_conf = recognizer.predict(vec)
                        smoothed = smoother.update((raw_lbl, raw_conf))
                        if smoothed is not None:
                            smoothed_lbl, smoothed_conf = smoothed
                    else:
                        smoother.update(None)

                    out = controller.update(
                        gesture=smoothed_lbl,
                        confidence=smoothed_conf,
                        hand_present=det is not None,
                        now=now_ts,
                    )
                    if out.triggered and out.action not in ("arm", "disarm"):
                        triggered_events.append({
                            "elapsed_s": round(now_ts - start, 2),
                            "gesture": smoothed_lbl or "unknown",
                            "action": out.action,
                        })

                    remaining = max(0.0, duration_seconds - (now_ts - start))
                    cv2.rectangle(mirrored, (10, 10), (540, 84), (32, 33, 36), -1)
                    cv2.putText(
                        mirrored,
                        f"Resting-Hand Safety Test: {remaining:4.1f}s left",
                        (20, 42),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.68,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        mirrored,
                        f"False triggers: {len(triggered_events)} | Hold relaxed/neutral hand | 'q' quit",
                        (20, 70),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (180, 210, 255),
                        1,
                        cv2.LINE_AA,
                    )
                    cv2.imshow(window_name, mirrored)
                    if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                        break
        finally:
            cap.release()
            cv2.destroyAllWindows()
        elapsed = max(0.1, time.monotonic() - start)

    summary = summarize_false_triggers(triggered_events, elapsed, frames_processed)
    out_json = save_false_trigger_results(summary, triggered_events, results_dir=results_dir)
    print(
        f"\nFalse triggers: {summary['false_triggers']} over {summary['duration_seconds']}s "
        f"({summary['false_triggers_per_min']:.2f}/min)"
    )
    print(f"Saved results to {out_json}")
    return 0


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="MudraForge False-Trigger Safety Test")
    parser.add_argument("--duration", type=float, default=60.0, help="Duration in seconds (default: 60)")
    parser.add_argument("--camera", type=int, default=None, help="Camera index")
    parser.add_argument("--synthetic", action="store_true", help="Run offline synthetic idle check")
    args = parser.parse_args()
    raise SystemExit(
        run_false_trigger_test(
            duration_seconds=max(1.0, args.duration),
            camera_index=args.camera,
            synthetic=args.synthetic,
        )
    )


if __name__ == "__main__":
    main()
