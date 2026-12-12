"""
Gesture dataset recording and management module.
Appends 63-D feature vectors to data/gestures.csv without saving any video frames.
"""
from __future__ import annotations

import csv
import logging
import re
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.features import FEATURE_DIM, normalize_landmarks
from src.settings import PROJECT_ROOT, load_settings

logger = logging.getLogger(__name__)

DEFAULT_DATASET_PATH: Path = PROJECT_ROOT / "data" / "gestures.csv"
DEFAULT_GESTURES: Tuple[str, ...] = (
    "open_palm",
    "fist",
    "point",
    "peace",
    "thumbs_up",
    "neutral",
)
FEATURE_COLUMNS: Tuple[str, ...] = tuple(f"f{i}" for i in range(FEATURE_DIM))
CSV_COLUMNS: Tuple[str, ...] = ("label", "session_id", *FEATURE_COLUMNS)
_LABEL_PATTERN = re.compile(r"^[a-zA-Z0-9_]+$")

RECORDING_TIPS: Tuple[str, ...] = (
    "Round 1: Hold steady at normal distance from webcam",
    "Round 2: Move slightly closer and farther from webcam",
    "Round 3: Slightly tilt your hand angle and vary lighting",
)


@dataclass(frozen=True)
class GestureSummary:
    """Summary statistics for one gesture label in the dataset."""

    label: str
    sample_count: int
    session_count: int
    status: str  # "ready", "low_sessions", or "needs_data"


def validate_label(label: str) -> str:
    """Validate and normalize a gesture label (no spaces, alphanumeric + underscore)."""
    cleaned = label.strip().lower()
    if not cleaned:
        raise ValueError("Gesture label cannot be empty.")
    if not _LABEL_PATTERN.match(cleaned):
        raise ValueError(
            f"Invalid gesture label '{label}'. Use letters, numbers, and underscores only (no spaces)."
        )
    return cleaned


def new_session_id() -> str:
    """Generate a unique session identifier for a recording run."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = uuid.uuid4().hex[:6]
    return f"sess_{stamp}_{suffix}"


def load_dataset(csv_path: Optional[Path] = None) -> pd.DataFrame:
    """
    Load and validate gestures CSV dataset.

    Raises FileNotFoundError or ValueError with clear recovery instructions.
    """
    target = Path(csv_path) if csv_path is not None else DEFAULT_DATASET_PATH
    if not target.exists():
        raise FileNotFoundError(
            f"Dataset not found at {target}. Record gestures first using "
            "'python scripts/record_gestures.py' or the Add Gesture wizard."
        )

    df = pd.read_csv(target)
    missing_cols = [col for col in CSV_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Dataset {target} is missing required columns: {missing_cols[:5]}... "
            "Expected columns: label, session_id, f0..f62."
        )

    if df.empty:
        raise ValueError(
            f"Dataset {target} has 0 rows. Record at least 2 gesture classes before training."
        )

    feature_df = df[list(FEATURE_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    if feature_df.isna().any().any():
        raise ValueError(
            f"Dataset {target} contains missing or non-numeric feature values."
        )

    df = df.copy()
    df["label"] = df["label"].astype(str).str.strip()
    df["session_id"] = df["session_id"].astype(str).str.strip()
    for col in FEATURE_COLUMNS:
        df[col] = feature_df[col].astype(np.float32)

    return df


def load_dataset_if_exists(csv_path: Optional[Path] = None) -> Optional[pd.DataFrame]:
    """Return validated DataFrame if dataset exists and is non-empty, else None."""
    target = Path(csv_path) if csv_path is not None else DEFAULT_DATASET_PATH
    if not target.exists() or target.stat().st_size == 0:
        return None
    try:
        return load_dataset(target)
    except ValueError:
        return None


def summarize_dataset(df: pd.DataFrame) -> List[GestureSummary]:
    """Compute per-gesture sample counts, session counts, and readiness status."""
    summaries: List[GestureSummary] = []
    grouped = df.groupby("label", sort=True)
    for label, group in grouped:
        samples = int(len(group))
        sessions = int(group["session_id"].nunique())
        if samples >= 100 and sessions >= 3:
            status = "ready"
        elif samples >= 100 and sessions >= 2:
            status = "low_sessions"
        else:
            status = "needs_data"
        summaries.append(
            GestureSummary(
                label=str(label),
                sample_count=samples,
                session_count=sessions,
                status=status,
            )
        )
    return summaries


def delete_gesture_samples(label: str, csv_path: Optional[Path] = None) -> int:
    """Delete all rows matching a gesture label from the CSV and return removed row count."""
    cleaned = validate_label(label)
    target = Path(csv_path) if csv_path is not None else DEFAULT_DATASET_PATH
    df = load_dataset(target)
    before = len(df)
    remaining = df[df["label"] != cleaned]
    removed = before - len(remaining)
    if removed > 0:
        remaining.to_csv(target, index=False)
        logger.info("Deleted %d samples for gesture '%s' from %s.", removed, cleaned, target)
    return removed


class GestureRecorder:
    """Manages recording sessions and appends 63-D feature vectors to CSV."""

    def __init__(
        self,
        csv_path: Optional[Path] = None,
        session_id: Optional[str] = None,
    ) -> None:
        self.csv_path: Path = Path(csv_path) if csv_path is not None else DEFAULT_DATASET_PATH
        self.session_id: str = session_id or new_session_id()
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)

    def _ensure_header(self) -> None:
        if not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(CSV_COLUMNS)

    def save_sample(
        self,
        label: str,
        vector: Sequence[float] | np.ndarray,
        session_id: Optional[str] = None,
    ) -> None:
        """Validate and append a single 63-D feature vector to the CSV file."""
        cleaned_label = validate_label(label)
        arr = np.asarray(vector, dtype=np.float32).reshape(-1)
        if arr.shape != (FEATURE_DIM,):
            raise ValueError(
                f"Expected feature vector of length {FEATURE_DIM}, got {arr.shape[0]}."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("Feature vector contains NaN or infinite values.")

        sid = (session_id or self.session_id).strip()
        if not sid:
            raise ValueError("session_id cannot be empty.")

        self._ensure_header()
        row: List[Any] = [cleaned_label, sid, *[f"{float(v):.6f}" for v in arr]]
        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(row)

    def save_batch(
        self,
        label: str,
        vectors: Sequence[Sequence[float] | np.ndarray],
        session_id: Optional[str] = None,
    ) -> int:
        """Validate and append multiple 63-D feature vectors efficiently."""
        cleaned_label = validate_label(label)
        sid = (session_id or self.session_id).strip()
        if not sid:
            raise ValueError("session_id cannot be empty.")

        rows: List[List[Any]] = []
        for vec in vectors:
            arr = np.asarray(vec, dtype=np.float32).reshape(-1)
            if arr.shape != (FEATURE_DIM,):
                raise ValueError(
                    f"Expected feature vector of length {FEATURE_DIM}, got {arr.shape[0]}."
                )
            if not np.all(np.isfinite(arr)):
                raise ValueError("Feature vector contains NaN or infinite values.")
            rows.append([cleaned_label, sid, *[f"{float(v):.6f}" for v in arr]])

        if not rows:
            return 0

        self._ensure_header()
        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerows(rows)
        return len(rows)

    def record_from_camera(
        self,
        label: str,
        target_samples: Optional[int] = None,
        countdown_seconds: Optional[int] = None,
        camera_index: Optional[int] = None,
        tip_text: Optional[str] = None,
    ) -> int:
        """
        Capture live webcam landmarks and save normalized 63-D vectors to CSV.

        Video frames are processed strictly in memory and never saved.
        Returns the number of samples recorded.
        """
        import cv2
        from src.hand_tracker import HandTracker, draw_hand_landmarks, open_camera

        cleaned_label = validate_label(label)
        settings = load_settings()
        n_target = target_samples if target_samples is not None else settings.samples_per_session
        n_countdown = countdown_seconds if countdown_seconds is not None else settings.countdown_seconds
        cam_idx = camera_index if camera_index is not None else settings.camera_index
        tip = tip_text or "Vary hand distance, angle, and lighting slightly"

        cap = open_camera(cam_idx, settings.frame_width, settings.frame_height)
        window_name = f"MudraForge Recorder - {cleaned_label}"
        recorded = 0
        start_time = time.monotonic()

        try:
            with HandTracker(
                max_hands=1,
                detection_confidence=settings.detection_confidence,
                tracking_confidence=settings.tracking_confidence,
            ) as tracker:
                while recorded < n_target:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        logger.warning("Failed to grab frame during recording.")
                        break

                    mirrored, detection = tracker.track_frame(frame)
                    elapsed = time.monotonic() - start_time
                    remaining_countdown = n_countdown - elapsed

                    if detection is not None:
                        draw_hand_landmarks(mirrored, detection)

                    if remaining_countdown > 0:
                        banner = f"Get ready '{cleaned_label}': starting in {int(remaining_countdown) + 1}s"
                        sub_text = tip
                        bar_color = (0, 171, 249)
                    else:
                        if detection is not None:
                            vec = normalize_landmarks(detection.landmarks, detection.handedness)
                            self.save_sample(cleaned_label, vec)
                            recorded += 1
                            banner = f"Recording '{cleaned_label}': {recorded}/{n_target}"
                            sub_text = tip
                            bar_color = (62, 142, 30)
                        else:
                            banner = f"Paused ({recorded}/{n_target}) - Show your hand in frame"
                            sub_text = "No hand detected; frame skipped"
                            bar_color = (37, 48, 217)

                    # Draw clean HUD panel and progress bar
                    h, w = mirrored.shape[:2]
                    cv2.rectangle(mirrored, (10, 10), (w - 10, 105), (32, 33, 36), -1)
                    cv2.putText(mirrored, banner, (22, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.putText(mirrored, sub_text, (22, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 220, 255), 1, cv2.LINE_AA)

                    progress_w = int((w - 44) * (recorded / max(1, n_target)))
                    cv2.rectangle(mirrored, (22, 78), (w - 22, 92), (80, 82, 88), -1)
                    if progress_w > 0:
                        cv2.rectangle(mirrored, (22, 78), (22 + progress_w, 92), bar_color, -1)

                    cv2.putText(mirrored, "Press 'q' to cancel", (22, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
                    cv2.imshow(window_name, mirrored)

                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        logger.info("Recording cancelled early by user at %d/%d samples.", recorded, n_target)
                        break
        finally:
            cap.release()
            cv2.destroyAllWindows()

        logger.info("Recorded %d samples for '%s' (session=%s).", recorded, cleaned_label, self.session_id)
        return recorded
