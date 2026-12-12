"""
Live accuracy evaluation script for MudraForge.
Runs interactive webcam trials per gesture (default: 20) and saves results/live_accuracy.json & .csv.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.features import normalize_landmarks
from src.hand_tracker import HandTracker, draw_hand_landmarks, open_camera
from src.recognizer import DEFAULT_MODEL_PATH, GestureRecognizer, PredictionSmoother
from src.settings import load_settings
from src.trainer import DEFAULT_RESULTS_DIR

logger = logging.getLogger("mudraforge.live_accuracy")


def summarize_live_trials(
    trial_rows: Sequence[Dict[str, object]],
    model_name: str,
) -> Dict[str, object]:
    """Aggregate per-trial records into per-gesture and overall accuracy metrics."""
    if not trial_rows:
        raise ValueError("Cannot summarize empty trial list.")

    df = pd.DataFrame(trial_rows)
    total = int(len(df))
    correct = int(df["correct"].sum())
    overall_acc = float(correct / total)

    per_gesture: Dict[str, Dict[str, float | int]] = {}
    for label, group in df.groupby("expected", sort=True):
        g_total = int(len(group))
        g_correct = int(group["correct"].sum())
        per_gesture[str(label)] = {
            "trials": g_total,
            "correct": g_correct,
            "accuracy": float(g_correct / g_total),
        }

    return {
        "model_name": model_name,
        "total_trials": total,
        "correct_trials": correct,
        "overall_accuracy": overall_acc,
        "per_gesture": per_gesture,
        "tested_at": datetime.now().isoformat(timespec="seconds"),
    }


def save_live_accuracy_results(
    summary: Dict[str, object],
    trial_rows: Sequence[Dict[str, object]],
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> Path:
    """Persist live accuracy summary JSON and per-trial CSV to results/."""
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / "live_accuracy.json"
    csv_path = results_dir / "live_accuracy.csv"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(trial_rows).to_csv(csv_path, index=False)
    return json_path


def run_live_accuracy_test(
    trials_per_gesture: int = 20,
    timeout_seconds: float = 4.0,
    camera_index: Optional[int] = None,
    gestures: Optional[List[str]] = None,
    model_path: Path = DEFAULT_MODEL_PATH,
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> int:
    """Run prompted live webcam trials for each gesture and export results."""
    import cv2

    settings = load_settings()
    try:
        recognizer = GestureRecognizer(model_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"\nCannot run live accuracy test:\n  {exc}\n")
        return 1

    target_gestures = gestures or [lbl for lbl in recognizer.labels if lbl != "neutral"]
    if not target_gestures:
        target_gestures = recognizer.labels

    cam_idx = camera_index if camera_index is not None else settings.camera_index
    cap = open_camera(cam_idx, settings.frame_width, settings.frame_height)
    smoother = PredictionSmoother.from_settings(settings)
    trial_rows: List[Dict[str, object]] = []
    window_name = "MudraForge - Live Accuracy Test"

    try:
        with HandTracker(
            max_hands=1,
            detection_confidence=settings.detection_confidence,
            tracking_confidence=settings.tracking_confidence,
        ) as tracker:
            aborted = False
            for gesture in target_gestures:
                if aborted:
                    break
                for trial_idx in range(1, trials_per_gesture + 1):
                    smoother.clear()
                    # Brief 1.0s prep pause before sampling
                    prep_end = time.monotonic() + 1.0
                    while time.monotonic() < prep_end:
                        ok, frame = cap.read()
                        if not ok or frame is None:
                            aborted = True
                            break
                        mirrored, det = tracker.track_frame(frame)
                        if det is not None:
                            draw_hand_landmarks(mirrored, det)
                        cv2.rectangle(mirrored, (10, 10), (540, 82), (32, 33, 36), -1)
                        cv2.putText(
                            mirrored,
                            f"Next ({trial_idx}/{trials_per_gesture}): Show '{gesture}'",
                            (20, 42),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (255, 255, 255),
                            2,
                            cv2.LINE_AA,
                        )
                        cv2.putText(
                            mirrored,
                            "Press 'q' to abort",
                            (20, 70),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (180, 210, 255),
                            1,
                            cv2.LINE_AA,
                        )
                        cv2.imshow(window_name, mirrored)
                        if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                            aborted = True
                            break

                    if aborted:
                        break

                    predicted_label: Optional[str] = None
                    predicted_conf: float = 0.0
                    deadline = time.monotonic() + timeout_seconds
                    while time.monotonic() < deadline:
                        ok, frame = cap.read()
                        if not ok or frame is None:
                            aborted = True
                            break
                        mirrored, det = tracker.track_frame(frame)
                        if det is not None:
                            draw_hand_landmarks(mirrored, det)
                            vec = normalize_landmarks(det.landmarks, det.handedness)
                            raw_lbl, raw_conf = recognizer.predict(vec)
                            smoothed = smoother.update((raw_lbl, raw_conf))
                            if smoothed is not None and smoothed[0] != "neutral":
                                predicted_label, predicted_conf = smoothed
                                break
                        else:
                            smoother.update(None)

                        cv2.rectangle(mirrored, (10, 10), (540, 82), (26, 115, 232), -1)
                        cv2.putText(
                            mirrored,
                            f"Trial {trial_idx}/{trials_per_gesture}: Hold '{gesture}'",
                            (20, 42),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (255, 255, 255),
                            2,
                            cv2.LINE_AA,
                        )
                        cv2.putText(
                            mirrored,
                            "Sampling smoothed prediction...",
                            (20, 70),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (235, 242, 255),
                            1,
                            cv2.LINE_AA,
                        )
                        cv2.imshow(window_name, mirrored)
                        if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                            aborted = True
                            break

                    if aborted:
                        break

                    is_correct = predicted_label == gesture
                    trial_rows.append({
                        "expected": gesture,
                        "trial": trial_idx,
                        "predicted": predicted_label or "none",
                        "confidence": round(predicted_conf, 4),
                        "correct": bool(is_correct),
                    })
                    print(
                        f"[{gesture} {trial_idx}/{trials_per_gesture}] "
                        f"predicted={predicted_label or 'none'} ({predicted_conf:.2f}) -> "
                        f"{'PASS' if is_correct else 'FAIL'}"
                    )
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if not trial_rows:
        print("No trials completed; nothing saved.")
        return 1

    summary = summarize_live_trials(trial_rows, recognizer.model_name)
    out_json = save_live_accuracy_results(summary, trial_rows, results_dir=results_dir)
    print(f"\nLive accuracy: {summary['overall_accuracy'] * 100:.1f}% ({summary['correct_trials']}/{summary['total_trials']})")
    print(f"Saved results to {out_json}")
    return 0


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="MudraForge Live Accuracy Test")
    parser.add_argument("--trials", type=int, default=20, help="Trials per gesture (default: 20)")
    parser.add_argument("--timeout", type=float, default=4.0, help="Seconds per trial (default: 4.0)")
    parser.add_argument("--camera", type=int, default=None, help="Camera index")
    parser.add_argument("--gestures", nargs="*", default=None, help="Subset of gestures to test")
    args = parser.parse_args()
    raise SystemExit(
        run_live_accuracy_test(
            trials_per_gesture=max(1, args.trials),
            timeout_seconds=max(0.5, args.timeout),
            camera_index=args.camera,
            gestures=args.gestures,
        )
    )


if __name__ == "__main__":
    main()
