"""
OpenCV Heads-Up Display (HUD) renderer for MudraForge live control.
Draws Material-inspired status pills, confidence bar, arming ring, toasts, and help overlay.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from src.actions import ACTION_LABELS

# BGR color constants matching Material Design 3 tokens
COLOR_DARK_BG: Tuple[int, int, int] = (32, 33, 36)       # #202124
COLOR_WHITE: Tuple[int, int, int] = (255, 255, 255)
COLOR_MUTED: Tuple[int, int, int] = (195, 200, 208)
COLOR_BLUE: Tuple[int, int, int] = (232, 115, 26)        # #1A73E8
COLOR_GREEN: Tuple[int, int, int] = (62, 142, 30)        # #1E8E3E
COLOR_GREY: Tuple[int, int, int] = (104, 99, 95)         # #5F6368
COLOR_AMBER: Tuple[int, int, int] = (0, 171, 249)        # #F9AB00
COLOR_RED: Tuple[int, int, int] = (37, 48, 217)          # #D93025


@dataclass(frozen=True)
class HudState:
    """Snapshot of live state rendered by HudRenderer."""

    armed: bool
    dry_run: bool
    presentation: bool
    gesture: Optional[str]
    confidence: float
    mapped_action: Optional[str]
    arm_progress: float
    fps: float
    profile: str
    toast: Optional[str]
    show_help: bool
    mapping: Dict[str, str]
    env_warnings: Tuple[str, ...] = ()
    large_hud: bool = False
    arm_gesture: str = "open_palm"
    arm_gesture_available: bool = True


def _draw_rounded_rect(
    img: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    radius: int = 12,
    alpha: float = 0.72,
) -> None:
    """Draw a translucent filled rounded rectangle onto `img` in-place."""
    import cv2

    x1, y1 = pt1
    x2, y2 = pt2
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
    if x2 <= x1 or y2 <= y1:
        return

    overlay = img.copy()
    r = min(radius, (x2 - x1) // 2, (y2 - y1) // 2)
    cv2.rectangle(overlay, (x1 + r, y1), (x2 - r, y2), color, -1)
    cv2.rectangle(overlay, (x1, y1 + r), (x2, y2 - r), color, -1)
    for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
        cv2.circle(overlay, (cx, cy), r, color, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0, dst=img)


def _draw_pill(
    img: np.ndarray,
    x: int,
    y: int,
    text: str,
    bg_color: Tuple[int, int, int],
    text_color: Tuple[int, int, int] = COLOR_WHITE,
    font_scale: float = 0.45,
) -> int:
    """Draw a rounded pill badge and return its right x-coordinate."""
    import cv2

    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
    pad_x, pad_y = 10, 6
    w = tw + pad_x * 2
    h = th + pad_y * 2
    _draw_rounded_rect(img, (x, y), (x + w, y + h), bg_color, radius=h // 2, alpha=0.92)
    cv2.putText(
        img,
        text,
        (x + pad_x, y + pad_y + th),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        text_color,
        1,
        cv2.LINE_AA,
    )
    return x + w


def _draw_arming_ring(
    img: np.ndarray,
    progress: float,
    armed: bool,
) -> None:
    """Draw a circular progress ring at center-right while arming gesture is held."""
    import cv2

    if progress <= 0.02:
        return
    h, w = img.shape[:2]
    center = (w - 50, 50)
    radius = 24
    ring_color = COLOR_GREY if armed else COLOR_GREEN
    cv2.circle(img, center, radius, (70, 72, 78), 4, cv2.LINE_AA)
    end_angle = int(-90 + 360 * min(1.0, progress))
    cv2.ellipse(img, center, (radius, radius), 0, -90, end_angle, ring_color, 4, cv2.LINE_AA)
    label = f"{int(progress * 100)}%"
    cv2.putText(img, label, (center[0] - 16, center[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.38, COLOR_WHITE, 1, cv2.LINE_AA)


def _draw_toast(img: np.ndarray, toast: Optional[str]) -> None:
    """Draw a centered bottom toast notification when an action fires."""
    import cv2

    if not toast:
        return
    h, w = img.shape[:2]
    font_scale = 0.55 if w >= 480 else 0.48
    (tw, th), _ = cv2.getTextSize(toast, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
    pad_x, pad_y = 16, 8
    box_w = tw + pad_x * 2
    box_h = th + pad_y * 2
    x1 = max(10, (w - box_w) // 2)
    y2 = h - 14
    y1 = max(10, y2 - box_h)
    _draw_rounded_rect(img, (x1, y1), (x1 + box_w, y2), COLOR_DARK_BG, radius=14, alpha=0.85)
    cv2.putText(
        img,
        toast,
        (x1 + pad_x, y1 + pad_y + th),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        COLOR_WHITE,
        1,
        cv2.LINE_AA,
    )


def _draw_help_overlay(img: np.ndarray, state: HudState) -> None:
    """Draw full-card help and shortcut overlay when 'h' is toggled."""
    import cv2

    h, w = img.shape[:2]
    _draw_rounded_rect(img, (24, 24), (w - 24, h - 24), (24, 26, 30), radius=16, alpha=0.90)
    lines = [
        "MudraForge Controls & Shortcuts",
        "  a     : Toggle ARMED / DISARMED manually",
        "  r     : Hot-reload config/mapping.json",
        "  h     : Toggle this help overlay",
        "  q/ESC : Quit live controller",
        "",
        f"Active Profile: {state.profile}",
    ]
    for gesture, action in state.mapping.items():
        friendly = ACTION_LABELS.get(action, action)
        lines.append(f"  {gesture:<14} -> {friendly}")

    y = 56
    for idx, line in enumerate(lines):
        if y > h - 36:
            break
        scale = 0.62 if idx == 0 else 0.46
        color = COLOR_BLUE if idx == 0 else COLOR_WHITE
        thickness = 2 if idx == 0 else 1
        cv2.putText(img, line, (42, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)
        y += 26 if idx == 0 else 22


def render_hud(frame: np.ndarray, state: HudState) -> np.ndarray:
    """Render either the compact Presentation HUD or the full Live HUD onto `frame`."""
    import cv2

    arm_text = "ARMED [ON]" if state.armed else "DISARMED"
    arm_color = COLOR_GREEN if state.armed else COLOR_GREY
    mode_text = "DRY-RUN" if state.dry_run else "LIVE"
    mode_color = COLOR_AMBER if state.dry_run else COLOR_RED

    if state.presentation:
        # Compact presentation HUD: only status pill, arming ring, and bottom toast
        next_x = _draw_pill(frame, 10, 10, arm_text, arm_color, font_scale=0.42)
        _draw_pill(frame, next_x + 6, 10, mode_text, mode_color, font_scale=0.42)
        _draw_arming_ring(frame, state.arm_progress, state.armed)
        _draw_toast(frame, state.toast)
        if state.show_help:
            _draw_help_overlay(frame, state)
        return frame

    # Full HUD: translucent top-left panel (~70% opacity, enlarged when accessibility large_hud=True)
    panel_w = 430 if state.large_hud else 320
    panel_h = 212 if state.large_hud else 168
    _draw_rounded_rect(frame, (12, 12), (panel_w, panel_h), COLOR_DARK_BG, radius=14, alpha=0.70)

    pill_scale = 0.54 if state.large_hud else 0.45
    next_x = _draw_pill(frame, 24, 24, arm_text, arm_color, font_scale=pill_scale)
    _draw_pill(frame, next_x + 8, 24, mode_text, mode_color, font_scale=pill_scale)

    gesture_text = state.gesture if state.gesture else "Waiting..."
    cv2.putText(
        frame,
        gesture_text,
        (24, 96 if state.large_hud else 82),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.05 if state.large_hud else 0.85,
        COLOR_WHITE,
        2,
        cv2.LINE_AA,
    )

    # Confidence bar
    bar_x = 24
    bar_y = 112 if state.large_hud else 94
    bar_w = 290 if state.large_hud else 210
    bar_h = 14 if state.large_hud else 10
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (70, 72, 78), -1)
    fill_w = int(bar_w * min(1.0, max(0.0, state.confidence)))
    if fill_w > 0:
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), COLOR_BLUE, -1)
    cv2.putText(
        frame,
        f"{state.confidence * 100:.0f}%",
        (bar_x + bar_w + 10, bar_y + bar_h),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52 if state.large_hud else 0.42,
        COLOR_MUTED,
        1,
        cv2.LINE_AA,
    )

    # Mapped action chip & FPS
    chip_y = 140 if state.large_hud else 114
    chip_scale = 0.50 if state.large_hud else 0.42
    if not state.armed:
        arm_prompt = (
            f"Hold {state.arm_gesture} to ARM"
            if state.arm_gesture_available
            else "Press 'a' to ARM"
        )
        _draw_pill(
            frame,
            24,
            chip_y,
            arm_prompt,
            (35, 95, 165),
            COLOR_WHITE,
            font_scale=chip_scale,
        )
    elif state.mapped_action:
        friendly = ACTION_LABELS.get(state.mapped_action, state.mapped_action)
        _draw_pill(frame, 24, chip_y, friendly, (54, 65, 86), font_scale=chip_scale)
    else:
        _draw_pill(frame, 24, chip_y, "No action", (55, 57, 62), COLOR_MUTED, font_scale=chip_scale)

    cv2.putText(
        frame,
        f"FPS {state.fps:.1f}  |  {state.profile}  |  [h] help",
        (24, 196 if state.large_hud else 156),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48 if state.large_hud else 0.40,
        COLOR_MUTED,
        1,
        cv2.LINE_AA,
    )

    # Subtle environment warnings below panel
    warn_y = panel_h + 10
    for warn_msg in state.env_warnings[:2]:
        _draw_pill(frame, 12, warn_y, f"! {warn_msg}", (35, 95, 165), COLOR_WHITE, font_scale=0.42)
        warn_y += 30

    _draw_arming_ring(frame, state.arm_progress, state.armed)
    _draw_toast(frame, state.toast)
    if state.show_help:
        _draw_help_overlay(frame, state)
    return frame
