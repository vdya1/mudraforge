"""
Unit tests for ActionController, profile mappings, events logging, and HUD rendering.
All tests use a mock dispatcher and never move the mouse or press real keys.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.actions import (
    ActionController,
    default_mapping_data,
    get_assigned_actions,
    get_available_actions_for_gesture,
    get_profile_mapping,
    save_mapping_config,
)
from src.events import read_recent_events
from src.hud import HudState, render_hud
from src.settings import Settings


def _make_controller(
    tmp_path: Path,
    *,
    dry_run: bool = True,
    profile: str = "default",
    dispatched: List[str] | None = None,
) -> ActionController:
    cfg_path = tmp_path / "mapping.json"
    save_mapping_config(default_mapping_data(), cfg_path)
    events_path = tmp_path / "events.csv"
    settings = Settings(
        arm_hold_seconds=1.5,
        auto_disarm_seconds=5.0,
        cooldown_seconds=1.0,
        continuous_interval_seconds=0.15,
    )
    return ActionController(
        config_path=cfg_path,
        profile=profile,
        dry_run=dry_run,
        settings=settings,
        events_path=events_path,
        screenshots_dir=tmp_path / "screenshots",
        dispatcher=(lambda act: dispatched.append(act)) if dispatched is not None else None,
    )


def test_starts_disarmed_and_dry_run_by_default(tmp_path: Path) -> None:
    """Controller must start DISARMED and dry-run, ignoring gestures until armed."""
    fired: List[str] = []
    ctrl = _make_controller(tmp_path, dry_run=True, dispatched=fired)

    assert ctrl.armed is False
    assert ctrl.dry_run is True

    outcome = ctrl.update("point", confidence=0.95, hand_present=True, now=1.0)
    assert outcome.triggered is False
    assert fired == []


def test_arm_gesture_hold_toggles_once_and_auto_disarms(tmp_path: Path) -> None:
    """Holding open_palm 1.5s toggles armed state; 5s no-hand auto-disarms."""
    fired: List[str] = []
    ctrl = _make_controller(tmp_path, dry_run=False, dispatched=fired)

    # Hold arm gesture for 1.0s -> still DISARMED, progress < 1
    out1 = ctrl.update("open_palm", confidence=0.95, hand_present=True, now=10.0)
    assert out1.armed is False
    out2 = ctrl.update("open_palm", confidence=0.95, hand_present=True, now=11.0)
    assert out2.armed is False
    assert out2.arm_progress > 0.5

    # Reach 1.5s -> ARMED
    out3 = ctrl.update("open_palm", confidence=0.95, hand_present=True, now=11.6)
    assert out3.armed is True
    assert out3.toast == "ARMED"

    # Continuing to hold without releasing does NOT immediately toggle back
    out4 = ctrl.update("open_palm", confidence=0.95, hand_present=True, now=13.5)
    assert out4.armed is True

    # Hand disappears for 4.9s -> still armed; at 5.0s -> auto-disarmed
    ctrl.update(None, hand_present=False, now=14.0)
    assert ctrl.armed is True
    out5 = ctrl.update(None, hand_present=False, now=19.0)
    assert out5.armed is False
    assert out5.action == "auto_disarm"


def test_neutral_never_triggers_and_cooldowns_are_enforced(tmp_path: Path) -> None:
    """Neutral never fires; discrete uses 1.0s cooldown; continuous uses 0.15s."""
    fired: List[str] = []
    ctrl = _make_controller(tmp_path, dry_run=False, dispatched=fired)
    ctrl.toggle_arm(now=0.0)
    assert ctrl.armed is True

    # Neutral must never trigger
    out_n = ctrl.update("neutral", confidence=0.99, hand_present=True, now=1.0)
    assert out_n.triggered is False
    assert fired == []

    # Discrete action (next_slide) fires once, then blocked for 1.0s
    assert ctrl.update("point", confidence=0.9, hand_present=True, now=2.0).triggered is True
    assert ctrl.update("point", confidence=0.9, hand_present=True, now=2.5).triggered is False
    assert ctrl.update("point", confidence=0.9, hand_present=True, now=3.1).triggered is True
    assert fired == ["next_slide", "next_slide"]

    # Continuous action (volume_up) repeats every 0.15s
    fired.clear()
    assert ctrl.update("thumbs_up", confidence=0.9, hand_present=True, now=5.0).triggered is True
    assert ctrl.update("thumbs_up", confidence=0.9, hand_present=True, now=5.10).triggered is False
    assert ctrl.update("thumbs_up", confidence=0.9, hand_present=True, now=5.16).triggered is True
    assert fired == ["volume_up", "volume_up"]


def test_dry_run_logs_events_without_executing_dispatcher(tmp_path: Path) -> None:
    """Dry-run logs actions to events.csv without calling the OS dispatcher."""
    fired: List[str] = []
    ctrl = _make_controller(tmp_path, dry_run=True, dispatched=fired)
    ctrl.toggle_arm(now=0.0)

    out = ctrl.update("point", confidence=0.92, hand_present=True, now=1.0)
    assert out.triggered is True
    assert out.action == "next_slide"
    assert "[DRY-RUN]" in (out.toast or "")
    assert fired == []

    events = read_recent_events(limit=10, events_path=tmp_path / "events.csv")
    assert len(events) == 2
    assert events[0].action == "next_slide"
    assert events[0].dry_run is True
    assert events[0].armed is True


def test_presentation_profile_restricts_to_slide_actions_and_hot_reloads(tmp_path: Path) -> None:
    """Presentation profile allows only next_slide/prev_slide; reload_mapping picks up edits."""
    fired: List[str] = []
    ctrl = _make_controller(
        tmp_path, dry_run=False, profile="presentation", dispatched=fired
    )
    ctrl.toggle_arm(now=0.0)

    # fist -> play_pause in default, must NOT fire in presentation profile
    assert ctrl.update("fist", confidence=0.95, hand_present=True, now=1.0).triggered is False
    assert ctrl.update("point", confidence=0.95, hand_present=True, now=2.0).triggered is True
    assert fired == ["next_slide"]

    # Edit mapping on disk and hot-reload
    cfg_path = tmp_path / "mapping.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["profiles"]["presentation"]["mapping"]["wave"] = "prev_slide"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    ctrl.reload_mapping()
    assert ctrl.update("wave", confidence=0.95, hand_present=True, now=4.0).triggered is True
    assert fired == ["next_slide", "prev_slide"]


def test_render_hud_in_normal_and_presentation_modes() -> None:
    """HUD renderer draws cleanly without error in both full and presentation modes."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    state_full = HudState(
        armed=True,
        dry_run=True,
        presentation=False,
        gesture="point",
        confidence=0.88,
        mapped_action="next_slide",
        arm_progress=0.5,
        fps=29.5,
        profile="default",
        toast="[DRY-RUN] Next slide",
        show_help=True,
        mapping={"point": "next_slide"},
    )
    out_full = render_hud(frame.copy(), state_full)
    assert out_full.shape == frame.shape
    assert np.any(out_full > 0)

    small = np.zeros((240, 320, 3), dtype=np.uint8)
    state_pres = HudState(
        armed=True,
        dry_run=False,
        presentation=True,
        gesture="point",
        confidence=0.91,
        mapped_action="next_slide",
        arm_progress=0.0,
        fps=30.0,
        profile="presentation",
        toast="Next slide",
        show_help=False,
        mapping={"point": "next_slide"},
    )
    out_pres = render_hud(small.copy(), state_pres)
    assert out_pres.shape == small.shape
    assert np.any(out_pres > 0)


def test_arm_hold_survives_brief_flicker_and_has_toggle_cooldown(tmp_path: Path) -> None:
    """Brief None flicker (<0.35s) keeps hold progress; cooldown prevents instant re-disarm."""
    ctrl = _make_controller(tmp_path, dry_run=True)

    ctrl.update("open_palm", confidence=0.9, hand_present=True, now=10.0)
    ctrl.update("open_palm", confidence=0.9, hand_present=True, now=11.0)
    # 0.1s prediction flicker (None, hand still visible) should not reset hold start
    ctrl.update(None, confidence=0.0, hand_present=True, now=11.1)
    out_arm = ctrl.update("open_palm", confidence=0.9, hand_present=True, now=11.6)
    assert out_arm.armed is True
    assert out_arm.toast == "ARMED"

    # Release briefly (>0.35s) and re-show open_palm within 2.0s toggle cooldown -> stays ARMED
    ctrl.update(None, confidence=0.0, hand_present=True, now=12.1)
    out_cd = ctrl.update("open_palm", confidence=0.9, hand_present=True, now=13.0)
    assert out_cd.armed is True

    # After 2.0s cooldown passes, a >=0.35s release, and another 1.5s hold -> disarms cleanly
    ctrl.update(None, confidence=0.0, hand_present=True, now=14.0)
    ctrl.update(None, confidence=0.0, hand_present=True, now=14.4)
    ctrl.update("open_palm", confidence=0.9, hand_present=True, now=14.5)
    out_disarm = ctrl.update("open_palm", confidence=0.9, hand_present=True, now=16.1)
    assert out_disarm.armed is False
    assert out_disarm.toast == "DISARMED"


def test_disarmed_mapped_gesture_returns_helpful_toast(tmp_path: Path) -> None:
    """Showing a mapped gesture while DISARMED provides a helpful arming toast."""
    ctrl = _make_controller(tmp_path, dry_run=False)
    out = ctrl.update("point", confidence=0.95, hand_present=True, now=1.0)
    assert out.triggered is False
    assert out.toast is not None
    assert "DISARMED" in out.toast
    assert "open_palm" in out.toast


def test_failsafe_exception_disarms_without_crashing(tmp_path: Path) -> None:
    """PyAutoGUI FailSafeException disarms safely and returns a warning toast instead of crashing."""
    class FailSafeException(Exception):
        pass

    def _fail_dispatch(_act: str) -> None:
        raise FailSafeException("Corner triggered")

    cfg_path = tmp_path / "mapping.json"
    save_mapping_config(default_mapping_data(), cfg_path)
    ctrl = ActionController(
        config_path=cfg_path,
        dry_run=False,
        events_path=tmp_path / "events.csv",
        dispatcher=_fail_dispatch,
    )
    ctrl.toggle_arm(now=0.0)
    assert ctrl.armed is True

    out = ctrl.update("point", confidence=0.95, hand_present=True, now=1.0)
    assert out.triggered is False
    assert ctrl.armed is False
    assert out.toast is not None and "FAILSAFE" in out.toast


def test_profile_mapping_excludes_arm_gesture() -> None:
    """get_profile_mapping removes arm_gesture and neutral even if present in JSON."""
    cfg = default_mapping_data()
    cfg["profiles"]["default"]["mapping"]["open_palm"] = "screenshot"
    cfg["profiles"]["default"]["mapping"]["neutral"] = "play_pause"
    _, arm_g, mapping = get_profile_mapping(cfg, "default")
    assert arm_g == "open_palm"
    assert "open_palm" not in mapping
    assert "neutral" not in mapping


def test_assigned_and_available_actions_prevent_duplicates() -> None:
    """Already-mapped actions are blocked for new gestures while preserved for the owner."""
    cfg = default_mapping_data()
    assigned_for_new = get_assigned_actions(cfg, profile_name="default", exclude_gesture=None)
    assert assigned_for_new["play_pause"] == "fist"
    assert assigned_for_new["next_slide"] == "point"

    available_for_new = get_available_actions_for_gesture(
        cfg, profile_name="default", current_gesture=None
    )
    assert "play_pause" not in available_for_new
    assert "next_slide" not in available_for_new
    assert "screenshot" in available_for_new

    available_for_fist = get_available_actions_for_gesture(
        cfg, profile_name="default", current_gesture="fist"
    )
    assert "play_pause" in available_for_fist
    assert "next_slide" not in available_for_fist


def test_disarmed_toast_when_arm_gesture_not_trained(tmp_path: Path) -> None:
    """When arm_gesture is absent from the trained model, toast instructs pressing 'a'."""
    cfg_path = tmp_path / "mapping.json"
    save_mapping_config(default_mapping_data(), cfg_path)
    ctrl = ActionController(
        config_path=cfg_path,
        dry_run=False,
        events_path=tmp_path / "events.csv",
        arm_gesture_available=False,
    )
    out = ctrl.update("fist", confidence=0.9, hand_present=True, now=1.0)
    assert out.triggered is False
    assert out.toast is not None
    assert "press 'a'" in out.toast
    assert "open_palm" not in out.toast
