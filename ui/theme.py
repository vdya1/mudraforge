"""
Design tokens and global CSS for the MudraForge Streamlit dashboard.
Inspired by Google Material Design 3 with offline-safe typography and dark mode support.
"""
from __future__ import annotations

import streamlit as st

TOKENS = {
    "primary": "#1A73E8",
    "primary_container": "#E8F0FE",
    "background": "#F8F9FA",
    "surface": "#FFFFFF",
    "text": "#202124",
    "text_secondary": "#5F6368",
    "outline": "#DADCE0",
    "success": "#1E8E3E",
    "success_bg": "#E6F4EA",
    "warning": "#F9AB00",
    "warning_bg": "#FEF7E0",
    "error": "#D93025",
    "error_bg": "#FCE8E6",
    "dark_background": "#121212",
    "dark_surface": "#1E1F22",
    "dark_primary": "#8AB4F8",
    "dark_text": "#E8EAED",
}

_THEME_CSS = """
<style>
:root {
  --mf-primary: #1A73E8;
  --mf-primary-container: #E8F0FE;
  --mf-bg: #F8F9FA;
  --mf-surface: #FFFFFF;
  --mf-text: #202124;
  --mf-text-sec: #5F6368;
  --mf-outline: #DADCE0;
  --mf-success: #1E8E3E;
  --mf-success-bg: #E6F4EA;
  --mf-warning: #B06000;
  --mf-warning-bg: #FEF7E0;
  --mf-error: #D93025;
  --mf-error-bg: #FCE8E6;
  --mf-radius-card: 16px;
  --mf-radius-chip: 8px;
}

@media (prefers-color-scheme: dark) {
  [data-theme="dark"], .stApp[data-testid="stAppViewContainer"] {
    --mf-primary: #8AB4F8;
    --mf-primary-container: rgba(138, 180, 248, 0.16);
    --mf-bg: #121212;
    --mf-surface: #1E1F22;
    --mf-text: #E8EAED;
    --mf-text-sec: #9AA0A6;
    --mf-outline: #3C4043;
    --mf-success: #81C995;
    --mf-success-bg: rgba(129, 201, 149, 0.14);
    --mf-warning: #FDD663;
    --mf-warning-bg: rgba(253, 214, 99, 0.14);
    --mf-error: #F28B82;
    --mf-error-bg: rgba(242, 139, 130, 0.14);
  }
}

html, body, [class*="css"] {
  font-family: "Roboto", "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  font-weight: 400;
}

.block-container {
  max-width: 1100px;
  padding-top: 1.5rem;
  padding-bottom: 3rem;
}

h1, h2, h3 {
  font-weight: 500 !important;
  letter-spacing: -0.01em;
}

/* Pill-shaped buttons on 8px grid */
.stButton > button, .stDownloadButton > button {
  border-radius: 999px !important;
  font-weight: 500 !important;
  padding: 0.45rem 1.2rem !important;
  transition: box-shadow 0.15s ease, transform 0.1s ease;
}

.stButton > button:hover {
  box-shadow: 0 2px 8px rgba(26, 115, 232, 0.18);
}

/* Material bordered containers */
[data-testid="stVerticalBlockBorderWrapper"] {
  border-radius: var(--mf-radius-card) !important;
  border: 1px solid var(--mf-outline) !important;
  transition: box-shadow 0.18s ease;
}

[data-testid="stVerticalBlockBorderWrapper"]:hover {
  box-shadow: 0 4px 14px rgba(32, 33, 36, 0.06);
}

.mf-header {
  margin-bottom: 1.25rem;
  padding-bottom: 0.75rem;
  border-bottom: 1px solid var(--mf-outline);
}

.mf-title {
  font-size: 26px;
  font-weight: 500;
  margin: 0 0 4px 0;
  line-height: 1.25;
}

.mf-subtitle {
  font-size: 15px;
  color: var(--mf-text-sec);
  margin: 0;
}

.mf-stat-tile {
  background: var(--mf-surface);
  border: 1px solid var(--mf-outline);
  border-radius: var(--mf-radius-card);
  padding: 16px 18px;
  transition: box-shadow 0.18s ease;
}

.mf-stat-tile:hover {
  box-shadow: 0 4px 12px rgba(32, 33, 36, 0.08);
}

.mf-stat-label {
  font-size: 12px;
  font-weight: 500;
  color: var(--mf-text-sec);
  margin-bottom: 6px;
}

.mf-stat-value {
  font-size: 22px;
  font-weight: 500;
  line-height: 1.2;
  margin-bottom: 4px;
}

.mf-stat-hint {
  font-size: 12px;
  color: var(--mf-text-sec);
}

.mf-chip {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 4px 10px;
  border-radius: var(--mf-radius-chip);
  font-size: 12px;
  font-weight: 500;
  line-height: 1.3;
  border: 1px solid transparent;
}

.mf-chip-neutral {
  background: var(--mf-primary-container);
  color: var(--mf-primary);
}

.mf-chip-success {
  background: var(--mf-success-bg);
  color: var(--mf-success);
}

.mf-chip-warning {
  background: var(--mf-warning-bg);
  color: var(--mf-warning);
}

.mf-chip-error {
  background: var(--mf-error-bg);
  color: var(--mf-error);
}

.mf-chip-muted {
  background: rgba(95, 99, 104, 0.12);
  color: var(--mf-text-sec);
}

.mf-empty {
  border: 1px dashed var(--mf-outline);
  border-radius: var(--mf-radius-card);
  padding: 32px 24px;
  text-align: center;
  margin: 12px 0;
}

.mf-empty-title {
  font-size: 18px;
  font-weight: 500;
  margin-bottom: 6px;
}

.mf-empty-desc {
  font-size: 14px;
  color: var(--mf-text-sec);
  max-width: 520px;
  margin: 0 auto 12px auto;
}

.mf-stepper {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 18px;
}

.mf-step {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 6px 12px;
  border-radius: 999px;
  font-size: 13px;
  font-weight: 500;
  border: 1px solid var(--mf-outline);
  color: var(--mf-text-sec);
}

.mf-step-active {
  background: var(--mf-primary);
  color: #FFFFFF;
  border-color: var(--mf-primary);
}

.mf-step-done {
  background: var(--mf-success-bg);
  color: var(--mf-success);
  border-color: transparent;
}

.mf-traffic {
  border-radius: var(--mf-radius-card);
  padding: 14px 16px;
  border: 1px solid var(--mf-outline);
  margin-bottom: 10px;
}

.mf-traffic-pass { border-left: 5px solid var(--mf-success); }
.mf-traffic-warn { border-left: 5px solid var(--mf-warning); }
.mf-traffic-fail { border-left: 5px solid var(--mf-error); }
</style>
"""


def inject_theme() -> None:
    """Inject Material Design 3 inspired CSS tokens into the active Streamlit page."""
    st.markdown(_THEME_CSS, unsafe_allow_html=True)
