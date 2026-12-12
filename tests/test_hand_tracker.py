"""
Unit tests for HandTracker logic using a lightweight mock MediaPipe backend.
No physical camera or MediaPipe graph initialization is required.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.hand_tracker import HandDetection, HandTracker


class _FakeHands:
    """Minimal mock mimicking mediapipe.solutions.hands.Hands."""

    def __init__(self, detected: bool = True) -> None:
        self.detected = detected
        self.last_rgb_shape = None
        self.last_first_pixel = None
        self.closed = False

    def process(self, rgb_image: np.ndarray) -> SimpleNamespace:
        self.last_rgb_shape = rgb_image.shape
        self.last_first_pixel = rgb_image[0, 0].copy()
        if not self.detected:
            return SimpleNamespace(multi_hand_landmarks=None, multi_handedness=None)

        lms = [
            SimpleNamespace(x=i * 0.02, y=i * 0.03, z=-0.01 * i)
            for i in range(21)
        ]
        hand_lm = SimpleNamespace(landmark=lms)
        handedness = SimpleNamespace(
            classification=[SimpleNamespace(label="Right", score=0.96)]
        )
        return SimpleNamespace(
            multi_hand_landmarks=[hand_lm],
            multi_handedness=[handedness],
        )

    def close(self) -> None:
        self.closed = True


def test_process_frame_mirrors_converts_bgr_to_rgb_and_returns_detection() -> None:
    """Verify horizontal mirror flip, BGR->RGB conversion, and 21x3 float32 output."""
    fake_backend = _FakeHands(detected=True)
    # Create 4x6 BGR frame where top-left is blue [255, 0, 0] and top-right is red [0, 0, 255]
    frame = np.zeros((4, 6, 3), dtype=np.uint8)
    frame[0, 0] = [255, 0, 0]   # BGR Blue at left
    frame[0, -1] = [0, 0, 255]  # BGR Red at right

    with HandTracker(hands_backend=fake_backend) as tracker:
        detection = tracker.process_frame(frame)

    assert fake_backend.closed is True
    assert fake_backend.last_rgb_shape == (4, 6, 3)
    # After horizontal flip, top-right BGR Red [0,0,255] moves to top-left, then BGR->RGB gives [255,0,0]
    np.testing.assert_array_equal(fake_backend.last_first_pixel, np.array([255, 0, 0], dtype=np.uint8))

    assert isinstance(detection, HandDetection)
    assert detection.landmarks.shape == (21, 3)
    assert detection.landmarks.dtype == np.float32
    assert detection.handedness == "Right"
    assert np.isclose(detection.score, 0.96)


def test_process_frame_returns_none_when_no_hand() -> None:
    """Verify None is returned cleanly when MediaPipe detects no hand."""
    fake_backend = _FakeHands(detected=False)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    tracker = HandTracker(hands_backend=fake_backend)
    assert tracker.process_frame(frame) is None


def test_track_frame_returns_mirrored_frame_and_detection() -> None:
    """Verify track_frame mirrors once and aligns frame with detection."""
    fake_backend = _FakeHands(detected=True)
    frame = np.zeros((4, 6, 3), dtype=np.uint8)
    frame[0, -1] = [10, 20, 30]

    tracker = HandTracker(hands_backend=fake_backend)
    mirrored, detection = tracker.track_frame(frame)

    np.testing.assert_array_equal(mirrored[0, 0], np.array([10, 20, 30], dtype=np.uint8))
    assert detection is not None


def test_empty_frame_raises_value_error() -> None:
    """Passing an empty frame should raise a clear ValueError."""
    tracker = HandTracker(hands_backend=_FakeHands(detected=False))
    with pytest.raises(ValueError, match="empty"):
        tracker.process_frame(np.array([], dtype=np.uint8))
