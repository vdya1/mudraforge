"""
Unit tests for 63-D hand landmark feature normalization.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.features import FEATURE_DIM, normalize_landmarks


def _sample_hand() -> np.ndarray:
    """Create a deterministic synthetic 21x3 hand landmark array."""
    rng = np.random.default_rng(42)
    pts = rng.uniform(0.2, 0.8, size=(21, 3)).astype(np.float32)
    pts[0] = np.array([0.5, 0.7, 0.0], dtype=np.float32)  # Wrist
    return pts


def test_output_shape_and_dtype() -> None:
    """Normalized vector must be flat shape (63,) with dtype float32."""
    landmarks = _sample_hand()
    vec = normalize_landmarks(landmarks, handedness="Right")

    assert vec.shape == (FEATURE_DIM,)
    assert FEATURE_DIM == 63
    assert vec.dtype == np.float32
    # Wrist (first 3 elements) must sit at the origin (0, 0, 0)
    np.testing.assert_allclose(vec[:3], np.zeros(3, dtype=np.float32), atol=1e-6)


def test_translation_invariance() -> None:
    """Shifting all landmarks by an arbitrary offset must yield the same features."""
    landmarks = _sample_hand()
    shifted = landmarks + np.array([0.35, -0.45, 1.2], dtype=np.float32)

    vec_orig = normalize_landmarks(landmarks, handedness="Right")
    vec_shifted = normalize_landmarks(shifted, handedness="Right")

    np.testing.assert_allclose(vec_orig, vec_shifted, atol=1e-5)


def test_scale_invariance() -> None:
    """Scaling the hand around the wrist must yield the same normalized vector."""
    landmarks = _sample_hand()
    wrist = landmarks[0]
    scaled = wrist + 2.75 * (landmarks - wrist)

    vec_orig = normalize_landmarks(landmarks, handedness="Right")
    vec_scaled = normalize_landmarks(scaled, handedness="Right")

    np.testing.assert_allclose(vec_orig, vec_scaled, atol=1e-5)
    # Maximum Euclidean norm of any landmark after scaling should be 1.0
    norms = np.linalg.norm(vec_orig.reshape(21, 3), axis=1)
    assert np.isclose(np.max(norms), 1.0, atol=1e-5)


def test_left_right_mirror_equality() -> None:
    """Horizontally mirrored Left and Right hands must produce identical vectors."""
    right_hand = _sample_hand()
    left_hand = right_hand.copy()
    left_hand[:, 0] = 1.0 - left_hand[:, 0]  # Mirror across vertical image axis

    vec_right = normalize_landmarks(right_hand, handedness="Right")
    vec_left = normalize_landmarks(left_hand, handedness="Left")

    np.testing.assert_allclose(vec_right, vec_left, atol=1e-5)


def test_zero_distance_guard() -> None:
    """Identical landmarks (zero distance from wrist) must return zeros without NaN."""
    collapsed = np.ones((21, 3), dtype=np.float32) * 0.5
    vec = normalize_landmarks(collapsed, handedness="Right")

    assert vec.shape == (FEATURE_DIM,)
    assert np.all(np.isfinite(vec))
    np.testing.assert_array_equal(vec, np.zeros(FEATURE_DIM, dtype=np.float32))


def test_invalid_inputs_raise_value_error() -> None:
    """Invalid shape, NaN coordinates, or unknown handedness should raise ValueError."""
    with pytest.raises(ValueError, match="shape"):
        normalize_landmarks(np.zeros((20, 3), dtype=np.float32))

    bad = _sample_hand()
    bad[5, 1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        normalize_landmarks(bad)

    with pytest.raises(ValueError, match="handedness"):
        normalize_landmarks(_sample_hand(), handedness="Center")
