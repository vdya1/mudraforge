"""
Frame and hand-pose environment diagnostics for MudraForge.
Detects low lighting, distant hands, and hands partially clipped by frame edges.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np

from src.hand_tracker import HandDetection

LOW_LIGHT_THRESHOLD: float = 55.0
MIN_HAND_SPAN: float = 0.14
EDGE_MARGIN: float = 0.03


def analyze_frame_environment(
    frame: np.ndarray,
    detection: Optional[HandDetection] = None,
) -> List[str]:
    """
    Inspect the current BGR frame and optional HandDetection for environmental issues.

    Returns human-readable warning strings (empty list when conditions are good).
    """
    warnings: List[str] = []
    if frame is not None and frame.size > 0:
        mean_brightness = float(np.mean(frame))
        if mean_brightness < LOW_LIGHT_THRESHOLD:
            warnings.append("Low light — face a brighter light source")

    if detection is not None and detection.landmarks.shape == (21, 3):
        xy = detection.landmarks[:, :2]
        min_x, min_y = float(np.min(xy[:, 0])), float(np.min(xy[:, 1]))
        max_x, max_y = float(np.max(xy[:, 0])), float(np.max(xy[:, 1]))

        if (
            min_x < EDGE_MARGIN
            or max_x > (1.0 - EDGE_MARGIN)
            or min_y < EDGE_MARGIN
            or max_y > (1.0 - EDGE_MARGIN)
        ):
            warnings.append("Hand near edge — center hand in frame")

        span = max(max_x - min_x, max_y - min_y)
        if span < MIN_HAND_SPAN:
            warnings.append("Hand too far — move closer to webcam")

    return warnings
