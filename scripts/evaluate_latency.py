"""
Pipeline stage latency and FPS benchmark script for MudraForge.
Measures average and 95th-percentile latency per stage and saves results/latency.json & .csv.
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
from src.hand_tracker import HandTracker, open_camera
from src.recognizer import DEFAULT_MODEL_PATH, GestureRecognizer, PredictionSmoother
from src.settings import load_settings
from src.trainer import DEFAULT_RESULTS_DIR

logger = logging.getLogger("mudraforge.evaluate_latency")


def compute_latency_summary(
    stage_samples_ms: Dict[str, List[float]],
    mode: str,
) -> Dict[str, object]:
    """Compute mean and p95 per stage, total mean/p95 ms, and FPS."""
    if not stage_samples_ms or not next(iter(stage_samples_ms.values())):
        raise ValueError("No frame timing samples collected.")

    df = pd.DataFrame(stage_samples_ms)
    total_per_frame = df.sum(axis=1).to_numpy(dtype=np.float64)

    stages_mean = {col: float(df[col].mean()) for col in df.columns}
    stages_p95 = {col: float(np.percentile(df[col], 95)) for col in df.columns}
    total_mean = float(np.mean(total_per_frame))
    total_p95 = float(np.percentile(total_per_frame, 95))
    fps = float(1000.0 / total_mean) if total_mean > 0 else 0.0

    return {
        "frames": int(len(df)),
        "mode": mode,
        "total_mean_ms": round(total_mean, 3),
        "total_p95_ms": round(total_p95, 3),
        "fps": round(fps, 2),
        "stages_ms": {k: round(v, 3) for k, v in stages_mean.items()},
        "p95_stages_ms": {k: round(v, 3) for k, v in stages_p95.items()},
        "measured_at": datetime.now().isoformat(timespec="seconds"),
    }


def save_latency_results(
    summary: Dict[str, object],
    stage_samples_ms: Dict[str, List[float]],
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> Path:
    """Save latency summary JSON and frame-level timings CSV to results/."""
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / "latency.json"
    csv_path = results_dir / "latency.csv"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(stage_samples_ms).to_csv(csv_path, index=False)
    return json_path


def run_latency_benchmark(
    frames: int = 100,
    camera_index: Optional[int] = None,
    synthetic: bool = False,
    model_path: Path = DEFAULT_MODEL_PATH,
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> int:
    """Benchmark each pipeline stage across `frames` frames."""
    settings = load_settings()
    try:
        recognizer = GestureRecognizer(model_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"\nCannot run latency benchmark:\n  {exc}\n")
        return 1

    smoother = PredictionSmoother.from_settings(settings)
    controller = ActionController(
        dry_run=True,
        settings=settings,
        events_path=results_dir / "events.csv",
    )

    timings: Dict[str, List[float]] = {
        "camera_read": [],
        "hand_tracking": [],
        "normalization": [],
        "classification": [],
        "smoothing_action": [],
    }

    rng = np.random.default_rng(42)
    synthetic_frame = np.zeros((settings.frame_height, settings.frame_width, 3), dtype=np.uint8)
    synthetic_landmarks = rng.uniform(0.2, 0.8, size=(21, 3)).astype(np.float32)

    cap = None
    if not synthetic:
        cam_idx = camera_index if camera_index is not None else settings.camera_index
        cap = open_camera(cam_idx, settings.frame_width, settings.frame_height)

    try:
        with HandTracker(
            max_hands=1,
            detection_confidence=settings.detection_confidence,
            tracking_confidence=settings.tracking_confidence,
        ) as tracker:
            # Warmup 5 frames
            for _ in range(5):
                if synthetic:
                    _ = tracker.process_frame(synthetic_frame)
                else:
                    assert cap is not None
                    ok, frm = cap.read()
                    if ok and frm is not None:
                        _ = tracker.process_frame(frm)

            for _ in range(frames):
                t0 = time.perf_counter()
                if synthetic:
                    frame = synthetic_frame
                else:
                    assert cap is not None
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                t1 = time.perf_counter()

                det = tracker.process_frame(frame)
                t2 = time.perf_counter()

                landmarks = det.landmarks if det is not None else synthetic_landmarks
                handedness = det.handedness if det is not None else "Right"
                vec = normalize_landmarks(landmarks, handedness)
                t3 = time.perf_counter()

                raw_lbl, raw_conf = recognizer.predict(vec)
                t4 = time.perf_counter()

                smoothed = smoother.update((raw_lbl, raw_conf) if det is not None else None)
                controller.update(
                    gesture=smoothed[0] if smoothed else None,
                    confidence=smoothed[1] if smoothed else 0.0,
                    hand_present=det is not None,
                )
                t5 = time.perf_counter()

                timings["camera_read"].append((t1 - t0) * 1000.0)
                timings["hand_tracking"].append((t2 - t1) * 1000.0)
                timings["normalization"].append((t3 - t2) * 1000.0)
                timings["classification"].append((t4 - t3) * 1000.0)
                timings["smoothing_action"].append((t5 - t4) * 1000.0)
    finally:
        if cap is not None:
            cap.release()

    if not timings["hand_tracking"]:
        print("No frames processed; benchmark aborted.")
        return 1

    mode = "synthetic" if synthetic else "webcam"
    summary = compute_latency_summary(timings, mode=mode)
    out_json = save_latency_results(summary, timings, results_dir=results_dir)

    print(f"\nLatency Benchmark ({summary['frames']} frames, mode={mode}):")
    print(f"  Mean total: {summary['total_mean_ms']:.2f} ms | p95 total: {summary['total_p95_ms']:.2f} ms | FPS: {summary['fps']:.1f}")
    for stage, mean_ms in summary["stages_ms"].items():
        p95_ms = summary["p95_stages_ms"][stage]
        print(f"  - {stage:<18}: mean={mean_ms:6.3f} ms | p95={p95_ms:6.3f} ms")
    print(f"Saved results to {out_json}")
    return 0


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="MudraForge Pipeline Latency Benchmark")
    parser.add_argument("--frames", type=int, default=100, help="Frames to measure (default: 100)")
    parser.add_argument("--camera", type=int, default=None, help="Camera index")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Benchmark CPU pipeline stages using synthetic frames (no webcam required).",
    )
    args = parser.parse_args()
    raise SystemExit(
        run_latency_benchmark(
            frames=max(10, args.frames),
            camera_index=args.camera,
            synthetic=args.synthetic,
        )
    )


if __name__ == "__main__":
    main()
