"""
Safe action controller and profile mapping module.
Manages ARMED/DISARMED states, cooldowns, dry-run mode, and OS-level actions.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Set, Tuple

from src.events import DEFAULT_EVENTS_PATH, log_event
from src.settings import PROJECT_ROOT, Settings, load_settings

logger = logging.getLogger(__name__)

DEFAULT_MAPPING_PATH: Path = PROJECT_ROOT / "config" / "mapping.json"
DEFAULT_SCREENSHOTS_DIR: Path = PROJECT_ROOT / "screenshots"

DISCRETE_ACTIONS: Set[str] = {
    "next_slide",
    "prev_slide",
    "play_pause",
    "mute",
    "screenshot",
}
CONTINUOUS_ACTIONS: Set[str] = {
    "volume_up",
    "volume_down",
    "scroll_up",
    "scroll_down",
}
ACTION_LABELS: Dict[str, str] = {
    "next_slide": "Next slide",
    "prev_slide": "Previous slide",
    "play_pause": "Play / Pause",
    "mute": "Mute audio",
    "screenshot": "Take screenshot",
    "volume_up": "Volume up",
    "volume_down": "Volume down",
    "scroll_up": "Scroll up",
    "scroll_down": "Scroll down",
}
AVAILABLE_ACTIONS: Tuple[str, ...] = tuple(ACTION_LABELS.keys())


@dataclass(frozen=True)
class ActionOutcome:
    """Result returned by ActionController.update() for HUD and logging."""

    armed: bool
    dry_run: bool
    triggered: bool
    action: Optional[str]
    mapped_action: Optional[str]
    arm_progress: float
    toast: Optional[str]
    profile: str


def default_mapping_data() -> Dict[str, Any]:
    """Return the default profile-based mapping dictionary."""
    return {
        "active_profile": "default",
        "arm_gesture": "open_palm",
        "arm_hold_seconds": 1.5,
        "profiles": {
            "default": {
                "arm_gesture": "open_palm",
                "mapping": {
                    "point": "next_slide",
                    "peace": "prev_slide",
                    "fist": "play_pause",
                    "thumbs_up": "volume_up",
                },
            },
            "presentation": {
                "arm_gesture": "open_palm",
                "mapping": {
                    "point": "next_slide",
                    "peace": "prev_slide",
                },
            },
        },
    }


def load_mapping_config(path: Optional[Path | str] = None) -> Dict[str, Any]:
    """Load config/mapping.json, normalizing legacy flat schemas if encountered."""
    target = Path(path) if path is not None else DEFAULT_MAPPING_PATH
    if not target.exists():
        logger.warning("Mapping config not found at %s; using defaults.", target)
        return default_mapping_data()

    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {target}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {target}.")

    # Normalize legacy flat format into profile format cleanly
    if "profiles" not in data:
        arm_g = str(data.get("arm_gesture", "open_palm"))
        legacy_map = dict(data.get("mapping", {}))
        pres_map = {
            g: act
            for g, act in legacy_map.items()
            if act in ("next_slide", "prev_slide")
        }
        return {
            "active_profile": "default",
            "arm_gesture": arm_g,
            "arm_hold_seconds": float(data.get("arm_hold_seconds", 1.5)),
            "profiles": {
                "default": {"arm_gesture": arm_g, "mapping": legacy_map},
                "presentation": {"arm_gesture": arm_g, "mapping": pres_map},
            },
        }

    return data


def save_mapping_config(
    data: Dict[str, Any],
    path: Optional[Path | str] = None,
) -> Path:
    """Persist mapping configuration JSON to disk."""
    target = Path(path) if path is not None else DEFAULT_MAPPING_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    logger.info("Saved mapping configuration to %s.", target)
    return target


def get_profile_mapping(
    config: Dict[str, Any],
    profile_name: Optional[str] = None,
) -> Tuple[str, str, Dict[str, str]]:
    """Return `(resolved_profile, arm_gesture, gesture_to_action_dict)`."""
    profiles = config.get("profiles", {})
    chosen = profile_name or str(config.get("active_profile", "default"))
    if chosen not in profiles:
        chosen = "default" if "default" in profiles else next(iter(profiles), "default")
    profile_obj = profiles.get(chosen, {})
    arm_gesture = str(
        profile_obj.get("arm_gesture", config.get("arm_gesture", "open_palm"))
    )
    mapping = {
        str(k): str(v)
        for k, v in profile_obj.get("mapping", {}).items()
        if str(k) not in ("neutral", arm_gesture)
    }
    if chosen == "presentation":
        mapping = {
            g: act for g, act in mapping.items() if act in ("next_slide", "prev_slide")
        }
    return chosen, arm_gesture, mapping


def get_assigned_actions(
    config: Dict[str, Any],
    profile_name: str = "default",
    exclude_gesture: Optional[str] = None,
) -> Dict[str, str]:
    """Return `{action_key: gesture_name}` for all actions mapped in `profile_name`."""
    _, _, mapping = get_profile_mapping(config, profile_name)
    return {
        act: gest
        for gest, act in mapping.items()
        if gest != exclude_gesture
    }


def get_available_actions_for_gesture(
    config: Dict[str, Any],
    profile_name: str = "default",
    current_gesture: Optional[str] = None,
) -> List[str]:
    """Return actions not yet assigned to any other gesture in `profile_name`."""
    assigned = get_assigned_actions(
        config,
        profile_name=profile_name,
        exclude_gesture=current_gesture,
    )
    return [act for act in AVAILABLE_ACTIONS if act not in assigned]


def _windows_pycaw_volume(action: str) -> bool:
    """Adjust Windows master volume via pycaw if available. Returns True if handled."""
    if sys.platform != "win32":
        return False
    try:
        from pycaw.pycaw import AudioUtilities

        speakers = AudioUtilities.GetSpeakers()
        endpoint = getattr(speakers, "EndpointVolume", None)
        if endpoint is None:
            from ctypes import POINTER, cast
            from comtypes import CLSCTX_ALL
            from pycaw.pycaw import IAudioEndpointVolume

            interface = speakers.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            endpoint = cast(interface, POINTER(IAudioEndpointVolume))

        if action == "mute":
            current_mute = bool(endpoint.GetMute())
            endpoint.SetMute(0 if current_mute else 1, None)
            return True

        current_scalar = float(endpoint.GetMasterVolumeLevelScalar())
        step = 0.05 if action == "volume_up" else -0.05
        new_scalar = min(1.0, max(0.0, current_scalar + step))
        endpoint.SetMasterVolumeLevelScalar(new_scalar, None)
        return True
    except Exception as exc:
        logger.debug("pycaw volume fallback triggered (%s); using media keys.", exc)
        return False


def execute_os_action(
    action: str,
    screenshots_dir: Path = DEFAULT_SCREENSHOTS_DIR,
) -> None:
    """Execute a live OS action using pyautogui (FAILSAFE=True) and pycaw."""
    import pyautogui

    pyautogui.FAILSAFE = True
    pyautogui.PAUSE = 0.0

    if action == "next_slide":
        pyautogui.press("right")
    elif action == "prev_slide":
        pyautogui.press("left")
    elif action == "play_pause":
        pyautogui.press("space")
    elif action == "mute":
        if not _windows_pycaw_volume("mute"):
            pyautogui.press("volumemute")
    elif action == "volume_up":
        if not _windows_pycaw_volume("volume_up"):
            pyautogui.press("volumeup")
    elif action == "volume_down":
        if not _windows_pycaw_volume("volume_down"):
            pyautogui.press("volumedown")
    elif action == "scroll_up":
        pyautogui.scroll(300)
    elif action == "scroll_down":
        pyautogui.scroll(-300)
    elif action == "screenshot":
        screenshots_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = screenshots_dir / f"screenshot_{stamp}.png"
        pyautogui.screenshot(str(out_path))
        logger.info("Saved screenshot to %s.", out_path)
    else:
        raise ValueError(f"Unsupported action '{action}'.")


class ActionController:
    """
    Safety-first gesture-to-action controller.

    Starts DISARMED and in dry-run mode unless `dry_run=False` (--live) is passed.
    """

    _ARM_TOGGLE_COOLDOWN: float = 2.5
    _ARM_RELEASE_GRACE: float = 0.35

    def __init__(
        self,
        config_path: Optional[Path | str] = None,
        profile: Optional[str] = None,
        dry_run: bool = True,
        settings: Optional[Settings] = None,
        events_path: Optional[Path] = None,
        screenshots_dir: Optional[Path] = None,
        dispatcher: Optional[Callable[[str], None]] = None,
        arm_gesture_available: bool = True,
    ) -> None:
        self.config_path = Path(config_path) if config_path is not None else DEFAULT_MAPPING_PATH
        self.requested_profile = profile
        self.dry_run = bool(dry_run)
        self.settings = settings if settings is not None else load_settings()
        self.events_path = Path(events_path) if events_path is not None else DEFAULT_EVENTS_PATH
        self.screenshots_dir = (
            Path(screenshots_dir) if screenshots_dir is not None else DEFAULT_SCREENSHOTS_DIR
        )
        self._dispatcher = dispatcher
        self.arm_gesture_available = bool(arm_gesture_available)

        self.armed: bool = False
        self.active_profile: str = "default"
        self.arm_gesture: str = "open_palm"
        self.arm_hold_seconds: float = self.settings.arm_hold_seconds
        self.mapping: Dict[str, str] = {}

        self._arm_hold_start: Optional[float] = None
        self._arm_toggled_this_hold: bool = False
        self._arm_release_start: Optional[float] = None
        self._last_arm_toggle_time: float = -1e9
        self._last_disarmed_toast_time: float = -1e9
        self._last_hand_time: Optional[float] = None
        self._last_action_time: float = -1e9
        self._last_logged_gesture: Optional[str] = None

        self.reload_mapping()

    def reload_mapping(self) -> None:
        """Hot-reload gesture mappings and arming config from config/mapping.json."""
        config = load_mapping_config(self.config_path)
        profile, arm_gesture, mapping = get_profile_mapping(config, self.requested_profile)
        self.active_profile = profile
        self.arm_gesture = arm_gesture
        self.mapping = mapping
        # Use settings.arm_hold_seconds (extended in accessibility mode)
        base_hold = float(
            self.settings.arm_hold_seconds
            or config.get("arm_hold_seconds", 1.5)
        )
        self.arm_hold_seconds = (
            max(base_hold, 2.5) if self.settings.accessibility_mode else base_hold
        )
        logger.info(
            "Loaded profile '%s' (arm=%s, actions=%s).",
            self.active_profile,
            self.arm_gesture,
            self.mapping,
        )

    def toggle_arm(self, now: Optional[float] = None) -> bool:
        """Manually toggle ARMED/DISARMED state (e.g., via 'a' hotkey)."""
        ts = time.monotonic() if now is None else float(now)
        self.armed = not self.armed
        self._last_hand_time = ts
        self._arm_hold_start = None
        self._arm_toggled_this_hold = False
        self._arm_release_start = None
        self._last_arm_toggle_time = ts
        state_action = "arm" if self.armed else "disarm"
        log_event(
            gesture="hotkey_a",
            confidence=1.0,
            action=state_action,
            armed=self.armed,
            dry_run=self.dry_run,
            events_path=self.events_path,
        )
        logger.info("Manual toggle -> %s.", state_action.upper())
        return self.armed

    def _run_action(self, action: str) -> Tuple[bool, Optional[str]]:
        if self.dry_run:
            logger.info("[DRY-RUN] Would execute action: %s", action)
            return True, None
        try:
            if self._dispatcher is not None:
                self._dispatcher(action)
            else:
                execute_os_action(action, screenshots_dir=self.screenshots_dir)
            return True, None
        except Exception as exc:
            if type(exc).__name__ == "FailSafeException":
                self.armed = False
                logger.warning("PyAutoGUI FailSafe triggered; disarmed safely.")
                return False, "FAILSAFE: move mouse from corner"
            logger.exception("Failed executing action '%s': %s", action, exc)
            return False, f"Action error: {action}"

    def update(
        self,
        gesture: Optional[str],
        confidence: float = 0.0,
        hand_present: bool = True,
        now: Optional[float] = None,
    ) -> ActionOutcome:
        """
        Process one frame's smoothed gesture state and return an ActionOutcome.

        `now` can be injected for deterministic testing without sleeping.
        """
        ts = time.monotonic() if now is None else float(now)

        # 1. Auto-disarm when hand is absent for auto_disarm_seconds
        if not hand_present:
            self._arm_hold_start = None
            self._arm_toggled_this_hold = False
            self._arm_release_start = None
            self._last_logged_gesture = None
            if (
                self.armed
                and self._last_hand_time is not None
                and (ts - self._last_hand_time) >= self.settings.auto_disarm_seconds
            ):
                self.armed = False
                log_event(
                    gesture="no_hand",
                    confidence=0.0,
                    action="auto_disarm",
                    armed=self.armed,
                    dry_run=self.dry_run,
                    events_path=self.events_path,
                )
                return ActionOutcome(
                    armed=self.armed,
                    dry_run=self.dry_run,
                    triggered=False,
                    action="auto_disarm",
                    mapped_action=None,
                    arm_progress=0.0,
                    toast="Auto-disarmed (no hand)",
                    profile=self.active_profile,
                )
            return ActionOutcome(
                armed=self.armed,
                dry_run=self.dry_run,
                triggered=False,
                action=None,
                mapped_action=None,
                arm_progress=0.0,
                toast=None,
                profile=self.active_profile,
            )

        self._last_hand_time = ts

        # 2. Handle arming gesture hold (default 1.5s, with post-toggle cooldown)
        if gesture == self.arm_gesture:
            self._arm_release_start = None
            if (ts - self._last_arm_toggle_time) < self._ARM_TOGGLE_COOLDOWN:
                return ActionOutcome(
                    armed=self.armed,
                    dry_run=self.dry_run,
                    triggered=False,
                    action=None,
                    mapped_action="arm_toggle",
                    arm_progress=0.0,
                    toast=None,
                    profile=self.active_profile,
                )

            if self._arm_hold_start is None:
                self._arm_hold_start = ts
                self._arm_toggled_this_hold = False

            held = ts - self._arm_hold_start
            progress = min(1.0, held / max(0.1, self.arm_hold_seconds))
            if not self._arm_toggled_this_hold and held >= self.arm_hold_seconds:
                self.armed = not self.armed
                self._arm_toggled_this_hold = True
                self._last_arm_toggle_time = ts
                state_action = "arm" if self.armed else "disarm"
                log_event(
                    gesture=gesture,
                    confidence=confidence,
                    action=state_action,
                    armed=self.armed,
                    dry_run=self.dry_run,
                    events_path=self.events_path,
                )
                return ActionOutcome(
                    armed=self.armed,
                    dry_run=self.dry_run,
                    triggered=True,
                    action=state_action,
                    mapped_action=state_action,
                    arm_progress=1.0,
                    toast="ARMED" if self.armed else "DISARMED",
                    profile=self.active_profile,
                )

            return ActionOutcome(
                armed=self.armed,
                dry_run=self.dry_run,
                triggered=False,
                action=None,
                mapped_action="arm_toggle",
                arm_progress=0.0 if self._arm_toggled_this_hold else progress,
                toast=None,
                profile=self.active_profile,
            )

        if gesture is None:
            if self._arm_hold_start is not None:
                if self._arm_release_start is None:
                    self._arm_release_start = ts
                elif (ts - self._arm_release_start) >= self._ARM_RELEASE_GRACE:
                    self._arm_hold_start = None
                    self._arm_toggled_this_hold = False
                    self._arm_release_start = None
        else:
            self._arm_hold_start = None
            self._arm_toggled_this_hold = False
            self._arm_release_start = None

        # 3. Neutral or unrecognized gesture never triggers an action
        if gesture is None or gesture == "neutral":
            self._last_logged_gesture = gesture
            return ActionOutcome(
                armed=self.armed,
                dry_run=self.dry_run,
                triggered=False,
                action=None,
                mapped_action=None,
                arm_progress=0.0,
                toast=None,
                profile=self.active_profile,
            )

        mapped_action = self.mapping.get(gesture)
        if mapped_action is None:
            if gesture != self._last_logged_gesture:
                log_event(
                    gesture=gesture,
                    confidence=confidence,
                    action="unmapped",
                    armed=self.armed,
                    dry_run=self.dry_run,
                    events_path=self.events_path,
                )
                self._last_logged_gesture = gesture
            return ActionOutcome(
                armed=self.armed,
                dry_run=self.dry_run,
                triggered=False,
                action=None,
                mapped_action=None,
                arm_progress=0.0,
                toast=None,
                profile=self.active_profile,
            )

        # 4. Require ARMED state before running any mapped action
        if not self.armed:
            if gesture != self._last_logged_gesture:
                log_event(
                    gesture=gesture,
                    confidence=confidence,
                    action=f"ignored_disarmed:{mapped_action}",
                    armed=self.armed,
                    dry_run=self.dry_run,
                    events_path=self.events_path,
                )
                self._last_logged_gesture = gesture
            disarmed_toast: Optional[str] = None
            if (ts - self._last_disarmed_toast_time) >= 2.0:
                if self.arm_gesture_available:
                    disarmed_toast = (
                        f"DISARMED - hold {self.arm_gesture} {self.arm_hold_seconds:.1f}s or press 'a'"
                    )
                else:
                    disarmed_toast = "DISARMED - click preview & press 'a' to ARM"
                self._last_disarmed_toast_time = ts
            return ActionOutcome(
                armed=self.armed,
                dry_run=self.dry_run,
                triggered=False,
                action=None,
                mapped_action=mapped_action,
                arm_progress=0.0,
                toast=disarmed_toast,
                profile=self.active_profile,
            )

        # 5. Enforce discrete cooldown (1.0s, extended in accessibility mode) or continuous interval (0.15s)
        discrete_wait = (
            max(self.settings.cooldown_seconds, 1.5)
            if self.settings.accessibility_mode
            else self.settings.cooldown_seconds
        )
        wait_needed = (
            self.settings.continuous_interval_seconds
            if mapped_action in CONTINUOUS_ACTIONS
            else discrete_wait
        )
        if (ts - self._last_action_time) < wait_needed:
            return ActionOutcome(
                armed=self.armed,
                dry_run=self.dry_run,
                triggered=False,
                action=None,
                mapped_action=mapped_action,
                arm_progress=0.0,
                toast=None,
                profile=self.active_profile,
            )

        self._last_action_time = ts
        self._last_logged_gesture = gesture
        ok, err_toast = self._run_action(mapped_action)
        if not ok:
            log_event(
                gesture=gesture,
                confidence=confidence,
                action=f"error:{mapped_action}",
                armed=self.armed,
                dry_run=self.dry_run,
                events_path=self.events_path,
            )
            return ActionOutcome(
                armed=self.armed,
                dry_run=self.dry_run,
                triggered=False,
                action=None,
                mapped_action=mapped_action,
                arm_progress=0.0,
                toast=err_toast,
                profile=self.active_profile,
            )

        log_event(
            gesture=gesture,
            confidence=confidence,
            action=mapped_action,
            armed=self.armed,
            dry_run=self.dry_run,
            events_path=self.events_path,
        )

        friendly = ACTION_LABELS.get(mapped_action, mapped_action)
        toast = f"[DRY-RUN] {friendly}" if self.dry_run else friendly
        return ActionOutcome(
            armed=self.armed,
            dry_run=self.dry_run,
            triggered=True,
            action=mapped_action,
            mapped_action=mapped_action,
            arm_progress=0.0,
            toast=toast,
            profile=self.active_profile,
        )

    def execute(self, gesture_name: str) -> ActionOutcome:
        """Backward-compatible single-call helper using current monotonic clock."""
        return self.update(gesture=gesture_name, confidence=1.0, hand_present=True)
