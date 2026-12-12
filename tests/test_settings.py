"""
Unit tests for settings loading, saving, validation, and reset behavior.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.settings import (
    DEFAULT_SETTINGS_PATH,
    Settings,
    load_settings,
    reset_settings,
    save_settings,
    validate_settings,
)


def test_project_default_settings_file_loads() -> None:
    """The repository config/settings.json must exist and pass validation."""
    assert DEFAULT_SETTINGS_PATH.is_file()
    settings = load_settings()
    assert settings.detection_confidence == 0.7
    assert settings.tracking_confidence == 0.6
    assert settings.frame_width == 640
    assert settings.frame_height == 480


def test_missing_file_returns_defaults(tmp_path: Path) -> None:
    """Missing settings file must gracefully return default Settings."""
    missing = tmp_path / "does_not_exist.json"
    loaded = load_settings(missing)
    assert loaded == Settings()


def test_save_load_and_reset_roundtrip(tmp_path: Path) -> None:
    """Saving, loading, and resetting settings must persist accurately."""
    target = tmp_path / "config" / "settings.json"
    custom = Settings(camera_index=1, smoothing_window=9, min_votes=6, sound_feedback=True)
    save_settings(custom, target)

    loaded = load_settings(target)
    assert loaded == custom

    reset = reset_settings(target)
    assert reset == Settings()
    assert load_settings(target) == Settings()


def test_validation_rejects_invalid_thresholds() -> None:
    """Out-of-range or inconsistent thresholds must raise ValueError."""
    with pytest.raises(ValueError, match="min_votes"):
        validate_settings(Settings(smoothing_window=5, min_votes=6))

    with pytest.raises(ValueError, match="detection_confidence"):
        validate_settings(Settings(detection_confidence=1.5))

    with pytest.raises(ValueError, match="arm_hold_seconds"):
        validate_settings(Settings(arm_hold_seconds=0.1))


def test_corrupted_json_raises_clear_error(tmp_path: Path) -> None:
    """Malformed JSON must raise ValueError with helpful guidance."""
    bad_file = tmp_path / "settings.json"
    bad_file.write_text("{bad json", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid JSON"):
        load_settings(bad_file)


def test_partial_json_merges_with_defaults(tmp_path: Path) -> None:
    """Older or partial JSON files should fill missing keys from defaults."""
    partial = tmp_path / "settings.json"
    partial.write_text(json.dumps({"camera_index": 2}), encoding="utf-8")

    loaded = load_settings(partial)
    assert loaded.camera_index == 2
    assert loaded.smoothing_window == 7
