"""
Configuration management for MudraForge.
Loads, validates, saves, and resets runtime thresholds and user preferences.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_SETTINGS_PATH: Path = PROJECT_ROOT / "config" / "settings.json"


@dataclass
class Settings:
    """Validated runtime settings for tracking, smoothing, actions, and UI."""

    camera_index: int = 0
    frame_width: int = 640
    frame_height: int = 480
    detection_confidence: float = 0.7
    tracking_confidence: float = 0.6
    smoothing_window: int = 7
    min_votes: int = 5
    min_confidence: float = 0.70
    no_hand_clear_frames: int = 10
    cooldown_seconds: float = 1.0
    continuous_interval_seconds: float = 0.15
    arm_hold_seconds: float = 1.5
    auto_disarm_seconds: float = 5.0
    samples_per_session: int = 200
    countdown_seconds: int = 3
    sound_feedback: bool = False
    accessibility_mode: bool = False


def validate_settings(settings: Settings) -> Settings:
    """Validate setting ranges and cross-field constraints."""
    if settings.camera_index < 0:
        raise ValueError("camera_index must be 0 or greater.")
    if settings.frame_width <= 0 or settings.frame_height <= 0:
        raise ValueError("frame_width and frame_height must be positive integers.")
    if not (0.0 < settings.detection_confidence <= 1.0):
        raise ValueError("detection_confidence must be in (0.0, 1.0].")
    if not (0.0 < settings.tracking_confidence <= 1.0):
        raise ValueError("tracking_confidence must be in (0.0, 1.0].")
    if settings.smoothing_window < 1:
        raise ValueError("smoothing_window must be at least 1.")
    if not (1 <= settings.min_votes <= settings.smoothing_window):
        raise ValueError("min_votes must be between 1 and smoothing_window.")
    if not (0.0 <= settings.min_confidence <= 1.0):
        raise ValueError("min_confidence must be in [0.0, 1.0].")
    if settings.no_hand_clear_frames < 1:
        raise ValueError("no_hand_clear_frames must be at least 1.")
    if settings.cooldown_seconds < 0.0:
        raise ValueError("cooldown_seconds cannot be negative.")
    if settings.continuous_interval_seconds <= 0.0:
        raise ValueError("continuous_interval_seconds must be positive.")
    if settings.arm_hold_seconds < 0.2:
        raise ValueError("arm_hold_seconds must be at least 0.2 seconds.")
    if settings.auto_disarm_seconds < 1.0:
        raise ValueError("auto_disarm_seconds must be at least 1.0 second.")
    if settings.samples_per_session < 10:
        raise ValueError("samples_per_session must be at least 10.")
    if settings.countdown_seconds < 0:
        raise ValueError("countdown_seconds cannot be negative.")
    return settings


def _coerce_settings(raw: Dict[str, Any]) -> Settings:
    """Merge raw JSON keys with defaults and cast fields to expected types."""
    defaults = asdict(Settings())
    merged: Dict[str, Any] = {}
    for key, default_val in defaults.items():
        value = raw.get(key, default_val)
        if isinstance(default_val, bool):
            if not isinstance(value, bool):
                raise ValueError(f"Setting '{key}' must be a boolean.")
            merged[key] = value
        elif isinstance(default_val, int):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"Setting '{key}' must be an integer.")
            merged[key] = value
        elif isinstance(default_val, float):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Setting '{key}' must be a number.")
            merged[key] = float(value)
        else:
            merged[key] = value
    return validate_settings(Settings(**merged))


def load_settings(path: Optional[Path] = None) -> Settings:
    """Load settings from JSON, falling back to defaults if file is missing."""
    target = Path(path) if path is not None else DEFAULT_SETTINGS_PATH
    if not target.exists():
        logger.warning("Settings file not found at %s; using default settings.", target)
        return Settings()

    try:
        raw_text = target.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in {target}: {exc}. Fix the file or reset to defaults."
        ) from exc

    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {target}, got {type(data).__name__}.")

    return _coerce_settings(data)


def save_settings(settings: Settings, path: Optional[Path] = None) -> Path:
    """Validate and persist settings to JSON."""
    validated = validate_settings(settings)
    target = Path(path) if path is not None else DEFAULT_SETTINGS_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(asdict(validated), indent=2) + "\n", encoding="utf-8")
    logger.info("Saved settings to %s.", target)
    return target


def reset_settings(path: Optional[Path] = None) -> Settings:
    """Reset settings file to validated defaults and return them."""
    defaults = Settings()
    save_settings(defaults, path=path)
    return defaults
