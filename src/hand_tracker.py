"""
Hand landmark tracking module.
Captures webcam frames in memory, mirrors them, and extracts 21 3D landmarks via MediaPipe Hands.
"""
from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Standard MediaPipe 21-landmark bone connections for lightweight skeleton rendering.
HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index finger
    (0, 9), (9, 10), (10, 11), (11, 12),   # Middle finger
    (0, 13), (13, 14), (14, 15), (15, 16), # Ring finger
    (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
    (5, 9), (9, 13), (13, 17),             # Palm arch
)


@dataclass(frozen=True)
class HandDetection:
    """Structured output for a single detected hand."""

    landmarks: np.ndarray  # Shape (21, 3), dtype float32
    handedness: str        # "Left" or "Right"
    score: float           # Detection confidence score in [0.0, 1.0]


def open_camera(
    camera_index: int = 0,
    width: int = 640,
    height: int = 480,
) -> Any:
    """
    Open a webcam VideoCapture handle with Windows CAP_DSHOW and cross-platform fallback.

    Raises RuntimeError with actionable instructions if the camera cannot be opened.
    """
    import cv2

    cap = None
    if sys.platform == "win32":
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            logger.warning(
                "CAP_DSHOW failed for camera %d; falling back to default backend.",
                camera_index,
            )
            cap.release()
            cap = cv2.VideoCapture(camera_index)
    else:
        cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            f"Could not open camera index {camera_index}. Ensure your webcam is connected, "
            "close other apps using it, or try another index (e.g., --camera 1)."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    logger.info("Opened camera %d at requested %dx%d.", camera_index, width, height)
    return cap


def draw_hand_landmarks(frame: np.ndarray, detection: HandDetection) -> np.ndarray:
    """Draw hand skeleton bones (Google blue) and joints (white) onto a BGR frame."""
    import cv2

    height, width = frame.shape[:2]
    points = [
        (int(lm[0] * width), int(lm[1] * height))
        for lm in detection.landmarks
    ]

    for start_idx, end_idx in HAND_CONNECTIONS:
        cv2.line(frame, points[start_idx], points[end_idx], (232, 115, 26), 2, cv2.LINE_AA)

    for cx, cy in points:
        cv2.circle(frame, (cx, cy), 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 4, (232, 115, 26), 1, cv2.LINE_AA)

    return frame


class HandTracker:
    """Detects a single hand and extracts 21 3D landmarks using MediaPipe Hands."""

    def __init__(
        self,
        static_mode: bool = False,
        max_hands: int = 1,
        detection_confidence: float = 0.7,
        tracking_confidence: float = 0.6,
        hands_backend: Optional[Any] = None,
    ) -> None:
        self.static_mode = static_mode
        self.max_hands = max_hands
        self.detection_confidence = detection_confidence
        self.tracking_confidence = tracking_confidence

        if hands_backend is not None:
            self._hands = hands_backend
        else:
            import mediapipe as mp

            self._hands = mp.solutions.hands.Hands(
                static_image_mode=static_mode,
                max_num_hands=max_hands,
                min_detection_confidence=detection_confidence,
                min_tracking_confidence=tracking_confidence,
            )

    def process_frame(
        self,
        frame: np.ndarray,
        *,
        flip: bool = True,
    ) -> Optional[HandDetection]:
        """
        Mirror a BGR frame horizontally (if flip=True), convert to RGB, and extract landmarks.

        Returns HandDetection(landmarks[21x3 float32], handedness, score) or None.
        """
        if frame is None or frame.size == 0:
            raise ValueError("Received an empty video frame.")

        import cv2

        working = cv2.flip(frame, 1) if flip else frame
        rgb_frame = cv2.cvtColor(working, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        results = self._hands.process(rgb_frame)

        if not results.multi_hand_landmarks:
            return None

        hand_landmarks = results.multi_hand_landmarks[0]
        coords = np.array(
            [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
            dtype=np.float32,
        )

        handedness = "Right"
        score = 0.0
        if results.multi_handedness:
            classification = results.multi_handedness[0].classification[0]
            handedness = str(classification.label)
            score = float(classification.score)

        return HandDetection(landmarks=coords, handedness=handedness, score=score)

    def track_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, Optional[HandDetection]]:
        """Mirror frame once and return (mirrored_frame, HandDetection | None)."""
        import cv2

        mirrored = cv2.flip(frame, 1)
        detection = self.process_frame(mirrored, flip=False)
        return mirrored, detection

    def close(self) -> None:
        """Release MediaPipe Hands resources."""
        if hasattr(self._hands, "close"):
            self._hands.close()

    def __enter__(self) -> HandTracker:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
