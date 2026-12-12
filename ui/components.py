"""
Reusable Material-inspired UI components for the MudraForge dashboard.
Provides headers, stat tiles, status/action chips, empty states, steppers, and quality cards.
"""
from __future__ import annotations

import html
from contextlib import contextmanager
from typing import Iterator, Optional, Sequence

import streamlit as st

from src.actions import ACTION_LABELS


def page_header(title: str, subtitle: str) -> None:
    """Render a slim page header with title and one-line subtitle."""
    safe_title = html.escape(title)
    safe_sub = html.escape(subtitle)
    st.markdown(
        f"""
        <div class="mf-header">
          <div class="mf-title">{safe_title}</div>
          <p class="mf-subtitle">{safe_sub}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def stat_tile(label: str, value: str, hint: str = "") -> None:
    """Render a clean metric stat tile without inventing dummy values."""
    safe_label = html.escape(label)
    safe_val = html.escape(value)
    safe_hint = html.escape(hint)
    st.markdown(
        f"""
        <div class="mf-stat-tile">
          <div class="mf-stat-label">{safe_label}</div>
          <div class="mf-stat-value">{safe_val}</div>
          <div class="mf-stat-hint">{safe_hint}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_chip_html(label: str, tone: str = "neutral", symbol: str = "") -> str:
    """Build HTML for a status chip pairing tone color with explicit text/symbol."""
    tone_class = {
        "neutral": "mf-chip-neutral",
        "success": "mf-chip-success",
        "warning": "mf-chip-warning",
        "error": "mf-chip-error",
        "muted": "mf-chip-muted",
    }.get(tone, "mf-chip-neutral")
    prefix = f"{html.escape(symbol)} " if symbol else ""
    return f'<span class="mf-chip {tone_class}">{prefix}{html.escape(label)}</span>'


def status_chip(label: str, tone: str = "neutral", symbol: str = "") -> None:
    """Render a status chip."""
    st.markdown(status_chip_html(label, tone=tone, symbol=symbol), unsafe_allow_html=True)


def action_chip_html(action_key: Optional[str]) -> str:
    """Build HTML for a mapped action chip."""
    if not action_key:
        return status_chip_html("Unmapped", tone="muted", symbol="—")
    friendly = ACTION_LABELS.get(action_key, action_key)
    return status_chip_html(friendly, tone="neutral", symbol="→")


@contextmanager
def card(title: Optional[str] = None, subtitle: Optional[str] = None) -> Iterator[None]:
    """Bordered Material-style card container."""
    with st.container(border=True):
        if title:
            st.subheader(title)
        if subtitle:
            st.caption(subtitle)
        yield


def empty_state(
    title: str,
    message: str,
    button_label: Optional[str] = None,
    key: Optional[str] = None,
) -> bool:
    """
    Render an honest empty state telling the user what to do next.

    Returns True if the optional primary action button was clicked.
    """
    safe_title = html.escape(title)
    safe_msg = html.escape(message)
    st.markdown(
        f"""
        <div class="mf-empty">
          <div class="mf-empty-title">{safe_title}</div>
          <div class="mf-empty-desc">{safe_msg}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if button_label:
        _, mid, _ = st.columns([1, 1, 1])
        with mid:
            return st.button(button_label, type="primary", use_container_width=True, key=key)
    return False


def stepper(steps: Sequence[str], current_index: int) -> None:
    """Render a horizontal numbered stepper with checkmarks on completed steps."""
    parts = ['<div class="mf-stepper">']
    for idx, name in enumerate(steps):
        safe_name = html.escape(name)
        if idx < current_index:
            parts.append(f'<span class="mf-step mf-step-done">✓ {idx + 1}. {safe_name}</span>')
        elif idx == current_index:
            parts.append(f'<span class="mf-step mf-step-active">{idx + 1}. {safe_name}</span>')
        else:
            parts.append(f'<span class="mf-step">{idx + 1}. {safe_name}</span>')
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def traffic_light_card(title: str, status: str, summary: str, advice: str) -> None:
    """Render a pass/warn/fail quality card with icon, summary, and advice."""
    normalized = status.lower()
    if normalized == "pass":
        tone_cls, chip_tone, badge = "mf-traffic-pass", "success", "✓ PASS"
    elif normalized == "warn":
        tone_cls, chip_tone, badge = "mf-traffic-warn", "warning", "! WARN"
    else:
        tone_cls, chip_tone, badge = "mf-traffic-fail", "error", "✕ FAIL"

    st.markdown(
        f"""
        <div class="mf-traffic {tone_cls}">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
            <strong>{html.escape(title)}</strong>
            {status_chip_html(badge, tone=chip_tone)}
          </div>
          <div style="font-size:14px;margin-bottom:4px;">{html.escape(summary)}</div>
          <div style="font-size:13px;color:var(--mf-text-sec);">{html.escape(advice)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_toast(message: str, icon: str = "✅") -> None:
    """Display a non-blocking toast notification."""
    st.toast(message, icon=icon)
