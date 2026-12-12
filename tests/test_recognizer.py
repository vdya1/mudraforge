"""
Unit tests for GestureRecognizer and PredictionSmoother.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.features import FEATURE_DIM
from src.recognizer import GestureRecognizer, PredictionSmoother


def test_smoother_accepts_only_with_enough_votes_and_confidence() -> None:
    """Smoother requires >=5 matching labels in last 7 frames with avg conf >= 0.70."""
    smoother = PredictionSmoother(
        window_size=7, min_votes=5, min_confidence=0.70, no_hand_clear_frames=10
    )

    # First 4 matching frames are not enough (< 5 votes)
    for _ in range(4):
        assert smoother.update(("point", 0.90)) is None

    # 5th matching frame reaches consensus
    res = smoother.update(("point", 0.90))
    assert res is not None
    assert res[0] == "point"
    assert np.isclose(res[1], 0.90)


def test_smoother_rejects_low_average_confidence() -> None:
    """Even with 5+ votes, low average confidence (<0.70) must return None."""
    smoother = PredictionSmoother(window_size=7, min_votes=5, min_confidence=0.70)
    for _ in range(6):
        assert smoother.update(("fist", 0.55)) is None


def test_smoother_clears_buffer_after_ten_no_hand_frames() -> None:
    """Buffer clears only after 10 consecutive None frames."""
    smoother = PredictionSmoother(
        window_size=7, min_votes=5, min_confidence=0.70, no_hand_clear_frames=10
    )
    for _ in range(5):
        smoother.update(("peace", 0.95))
    assert len(smoother.buffer) == 5

    # 9 frames without hand preserve buffer
    for _ in range(9):
        assert smoother.update(None) is None
    assert len(smoother.buffer) == 5

    # 10th consecutive no-hand frame clears buffer
    assert smoother.update(None) is None
    assert len(smoother.buffer) == 0


def test_gesture_recognizer_loads_and_predicts(tmp_path: Path) -> None:
    """GestureRecognizer loads best_model.joblib artifact and predicts label + confidence."""
    X = np.vstack([
        np.zeros((10, FEATURE_DIM), dtype=np.float32),
        np.ones((10, FEATURE_DIM), dtype=np.float32) * 5.0,
    ])
    y = np.array(["open_palm"] * 10 + ["fist"] * 10)
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=3))])
    pipe.fit(X, y)

    model_path = tmp_path / "best_model.joblib"
    joblib.dump(
        {
            "pipeline": pipe,
            "labels": ["fist", "open_palm"],
            "feature_dim": FEATURE_DIM,
            "model_name": "KNN",
            "trained_at": "2026-12-13T00:00:00",
            "metrics": {"cv_macro_f1_mean": 1.0},
        },
        model_path,
    )

    recognizer = GestureRecognizer(model_path)
    assert recognizer.model_name == "KNN"
    assert recognizer.labels == ["fist", "open_palm"]

    label, conf = recognizer.predict(np.ones(FEATURE_DIM, dtype=np.float32) * 5.0)
    assert label == "fist"
    assert conf >= 0.99

    with pytest.raises(ValueError, match="63-D"):
        recognizer.predict(np.zeros(10, dtype=np.float32))


def test_gesture_recognizer_missing_model_raises_helpful_error(tmp_path: Path) -> None:
    """Missing model raises FileNotFoundError with next-step instructions."""
    with pytest.raises(FileNotFoundError, match="Record gestures"):
        GestureRecognizer(tmp_path / "missing.joblib")
