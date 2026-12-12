"""
Optional non-blocking audio chime feedback for MudraForge.
Uses Windows winsound on a daemon thread with safe silent fallback on other platforms.
"""
from __future__ import annotations

import logging
import sys
import threading
from typing import Dict, Tuple

logger = logging.getLogger(__name__)

_CHIME_TONES: Dict[str, Tuple[int, int]] = {
    "arm": (880, 90),
    "disarm": (440, 90),
    "action": (660, 60),
}


def _beep_worker(freq: int, duration_ms: int) -> None:
    try:
        if sys.platform == "win32":
            import winsound

            winsound.Beep(freq, duration_ms)
    except Exception as exc:
        logger.debug("Audio feedback skipped: %s", exc)


def play_feedback_chime(kind: str, enabled: bool = True) -> None:
    """Play a short asynchronous tone when `enabled=True` without blocking the video loop."""
    if not enabled:
        return
    freq, duration_ms = _CHIME_TONES.get(kind, (660, 60))
    if sys.platform != "win32":
        return
    thread = threading.Thread(
        target=_beep_worker,
        args=(freq, duration_ms),
        daemon=True,
    )
    thread.start()
