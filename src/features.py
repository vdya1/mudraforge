"""
Feature normalization and extraction module.
Converts 21 3D hand landmarks into a translation-, scale-, and handedness-invariant 63-D vector.
"""
from __future__ import annotations

from typing import Sequence, Union

import numpy as np

NUM_LANDMARKS: int = 21
LANDMARK_DIMS: int = 3
FEATURE_DIM: int = NUM_LANDMARKS * LANDMARK_DIMS  # 63
_EPSILON: float = 1e-6


def normalize_landmarks(
    landmarks: Union[np.ndarray, Sequence[Sequence[float]]],
    handedness: str = "Right",
) -> np.ndarray:
    """
    Normalize 21 3D hand landmarks into a flat 63-element float32 feature vector.

    Steps:
    1. Subtract the wrist landmark (index 0) from all 21 points (translation invariance).
    2. If handedness is "Left", flip the x-axis (* -1) so left and right hands align.
    3. Divide by the max Euclidean distance from the wrist (scale invariance),
       guarding against division by zero.
    4. Flatten into a 63-element float32 array.
    """
    coords = np.asarray(landmarks, dtype=np.float32)
    if coords.shape != (NUM_LANDMARKS, LANDMARK_DIMS):
        raise ValueError(
            f"Expected landmarks with shape ({NUM_LANDMARKS}, {LANDMARK_DIMS}), "
            f"got {coords.shape}."
        )
    if not np.all(np.isfinite(coords)):
        raise ValueError("Landmarks contain NaN or infinite values.")

    # Translate so the wrist (landmark 0) sits at the origin (0, 0, 0).
    centered = coords - coords[0]

    # Mirror x-coordinates for Left hand into canonical Right-hand space.
    side = handedness.strip().lower()
    if side == "left":
        centered = centered.copy()
        centered[:, 0] *= -1.0
    elif side not in ("right", ""):
        raise ValueError(
            f"Invalid handedness '{handedness}'. Expected 'Left' or 'Right'."
        )

    # Scale by the farthest point from the wrist so hand size/distance cancels out.
    distances = np.linalg.norm(centered, axis=1)
    max_distance = float(np.max(distances))
    if max_distance > _EPSILON:
        centered = centered / max_distance

    return centered.reshape(FEATURE_DIM).astype(np.float32)
