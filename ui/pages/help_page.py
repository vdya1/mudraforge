"""
Help page placeholder (full documentation implemented in Phase 6).
"""
from __future__ import annotations

import streamlit as st

from ui.components import empty_state, page_header


def render() -> None:
    page_header(
        "Help",
        "How MudraForge works, safety guarantees, troubleshooting, and privacy notes.",
    )
    if empty_state(
        "Full Help guide coming in Phase 6",
        "Video frames are processed strictly in memory and never saved. The live controller starts DISARMED in dry-run mode.",
        button_label="Back to Home",
        key="help_placeholder_home",
    ):
        st.switch_page("ui/pages/home.py")


render()
