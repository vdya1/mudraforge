"""
Unit tests for Phase 7 features:
environment warnings, sound feedback, accessibility mode, usage analytics,
gesture packs export/import, and per-user profile isolation.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.actions import ActionController, default_mapping_data, load_mapping_config, save_mapping_config
from src.env_checks import analyze_frame_environment
from src.events import compute_usage_analytics, log_event
from src.features import FEATURE_DIM
from src.hand_tracker import HandDetection
from src.hud import HudState, render_hud
from src.packs import export_gesture_pack, import_gesture_pack
import src.profiles as profiles_mod
from src.recorder import GestureRecorder, load_dataset
from src.settings import Settings
from src.sound import play_feedback_chime


def test_env_checks_low_light_far_and_edge() -> None:
    """Detect low lighting, far hand span, edge clipping, and clean centered hands."""
    dark_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    assert any("Low light" in w for w in analyze_frame_environment(dark_frame, None))

    bright_frame = np.full((480, 640, 3), 140, dtype=np.uint8)

    # Small span (< 0.14) -> too far
    far_lms = np.full((21, 3), 0.5, dtype=np.float32)
    far_lms[8, :2] = [0.55, 0.55]
    far_det = HandDetection(landmarks=far_lms, handedness="Right", score=0.95)
    assert any("too far" in w for w in analyze_frame_environment(bright_frame, far_det))

    # Near edge (< 0.03) -> center hand
    edge_lms = np.linspace(0.01, 0.4, 21 * 3, dtype=np.float32).reshape(21, 3)
    edge_det = HandDetection(landmarks=edge_lms, handedness="Right", score=0.95)
    assert any("near edge" in w for w in analyze_frame_environment(bright_frame, edge_det))

    # Well-centered normal hand -> no warnings
    good_lms = np.linspace(0.3, 0.7, 21 * 3, dtype=np.float32).reshape(21, 3)
    good_det = HandDetection(landmarks=good_lms, handedness="Right", score=0.95)
    assert analyze_frame_environment(bright_frame, good_det) == []


def test_sound_feedback_disabled_and_safe() -> None:
    """Sound feedback helper returns cleanly when disabled without blocking."""
    play_feedback_chime("arm", enabled=False)
    play_feedback_chime("disarm", enabled=False)
    play_feedback_chime("action", enabled=False)


def test_accessibility_mode_extends_hold_and_cooldown_and_enlarges_hud(tmp_path: Path) -> None:
    """Accessibility mode enforces >=2.5s arm hold, >=1.5s cooldown, and renders large HUD."""
    cfg_path = tmp_path / "mapping.json"
    save_mapping_config(default_mapping_data(), cfg_path)
    fired: list[str] = []
    settings = Settings(
        accessibility_mode=True,
        arm_hold_seconds=1.5,
        cooldown_seconds=1.0,
    )
    ctrl = ActionController(
        config_path=cfg_path,
        dry_run=False,
        settings=settings,
        events_path=tmp_path / "events.csv",
        dispatcher=lambda act: fired.append(act),
    )

    # Hold open_palm for 1.6s -> must NOT arm yet because accessibility requires >=2.5s
    ctrl.update("open_palm", confidence=0.95, hand_present=True, now=0.0)
    out_mid = ctrl.update("open_palm", confidence=0.95, hand_present=True, now=1.6)
    assert out_mid.armed is False

    # Reach 2.6s -> ARMED
    out_armed = ctrl.update("open_palm", confidence=0.95, hand_present=True, now=2.6)
    assert out_armed.armed is True

    # Discrete cooldown is extended to >=1.5s
    assert ctrl.update("point", confidence=0.95, hand_present=True, now=5.0).triggered is True
    assert ctrl.update("point", confidence=0.95, hand_present=True, now=6.2).triggered is False
    assert ctrl.update("point", confidence=0.95, hand_present=True, now=6.6).triggered is True
    assert fired == ["next_slide", "next_slide"]

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    state = HudState(
        armed=True,
        dry_run=True,
        presentation=False,
        gesture="point",
        confidence=0.91,
        mapped_action="next_slide",
        arm_progress=0.4,
        fps=30.0,
        profile="default",
        toast="[DRY-RUN] Next slide",
        show_help=False,
        mapping={"point": "next_slide"},
        env_warnings=("Low light — face a brighter light source",),
        large_hud=True,
    )
    rendered = render_hud(frame, state)
    assert rendered.shape == frame.shape
    assert np.any(rendered > 0)


def test_usage_analytics_from_events_csv(tmp_path: Path) -> None:
    """compute_usage_analytics aggregates events.csv accurately and handles empty files."""
    events_path = tmp_path / "events.csv"
    empty_stats = compute_usage_analytics(events_path)
    assert empty_stats["total_events"] == 0
    assert empty_stats["mean_confidence"] is None

    log_event("open_palm", 0.95, "arm", True, True, events_path=events_path)
    log_event("point", 0.90, "next_slide", True, True, events_path=events_path)
    log_event("point", 0.85, "next_slide", True, False, events_path=events_path)
    log_event("peace", 0.80, "prev_slide", True, False, events_path=events_path)
    log_event("fist", 0.75, "ignored_disarmed:play_pause", False, True, events_path=events_path)

    stats = compute_usage_analytics(events_path)
    assert stats["total_events"] == 5
    assert stats["live_events"] == 2
    assert stats["dry_run_events"] == 3
    assert np.isclose(stats["mean_confidence"], 0.85)
    assert stats["top_gestures"]["point"] == 2
    assert stats["top_actions"] == {"next_slide": 2, "prev_slide": 1}


def test_gesture_pack_export_and_import_roundtrip(tmp_path: Path) -> None:
    """Exported gesture pack .zip imports cleanly into another dataset and mapping."""
    src_csv = tmp_path / "src" / "gestures.csv"
    src_map = tmp_path / "src" / "mapping.json"
    cfg = default_mapping_data()
    cfg["profiles"]["default"]["mapping"]["snap"] = "play_pause"
    save_mapping_config(cfg, src_map)

    rec = GestureRecorder(csv_path=src_csv, session_id="s1")
    rec.save_batch("snap", np.ones((12, FEATURE_DIM), dtype=np.float32))
    rec.save_batch("other", np.zeros((5, FEATURE_DIM), dtype=np.float32))

    zip_bytes = export_gesture_pack(
        ["snap"],
        pack_name="snap_pack",
        csv_path=src_csv,
        mapping_path=src_map,
    )

    dst_csv = tmp_path / "dst" / "gestures.csv"
    dst_map = tmp_path / "dst" / "mapping.json"
    save_mapping_config(default_mapping_data(), dst_map)

    res = import_gesture_pack(zip_bytes, csv_path=dst_csv, mapping_path=dst_map)
    assert res.imported_samples == 12
    assert res.imported_gestures == ["snap"]
    assert "snap" in res.updated_mappings

    imported_df = load_dataset(dst_csv)
    assert len(imported_df) == 12
    assert set(imported_df["label"].unique()) == {"snap"}
    dst_cfg = load_mapping_config(dst_map)
    assert dst_cfg["profiles"]["default"]["mapping"]["snap"] == "play_pause"

    with pytest.raises(ValueError, match="gestures.csv"):
        import_gesture_pack(b"PK\x05\x06" + b"\x00" * 18, csv_path=dst_csv, mapping_path=dst_map)


def test_per_user_profiles_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Per-user profiles create isolated folders under users/<name>/ and reject bad names."""
    monkeypatch.setattr(profiles_mod, "USERS_ROOT", tmp_path / "users")
    monkeypatch.setattr(profiles_mod, "ACTIVE_USER_FILE", tmp_path / "config" / "active_user.json")

    assert profiles_mod.get_active_user() == "default"
    assert profiles_mod.list_users() == ["default"]

    alice_paths = profiles_mod.set_active_user("Alice")
    assert alice_paths.username == "alice"
    assert alice_paths.root == tmp_path / "users" / "alice"
    assert alice_paths.mapping_path.is_file()
    assert alice_paths.settings_path.is_file()
    assert profiles_mod.get_active_user() == "alice"
    assert profiles_mod.list_users() == ["default", "alice"]

    with pytest.raises(ValueError, match="Invalid username"):
        profiles_mod.validate_username("bad user!")
