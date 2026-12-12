"""
Evaluation page placeholder (implemented in Phase 5).
"""
from __future__ import annotations

import streamlit as st

from ui.components import empty_state, page_header


def render() -> None:
    page_header(
        "Evaluation",
        "Cross-session accuracy, live accuracy trials, latency percentiles, FPS, and false-trigger checks.",
    )
    if empty_state(
        "Evaluation dashboard coming in Phase 5",
        "No evaluation benchmarks have been recorded yet.",
        button_label="Back to Home",
        key="eval_placeholder_home",
    ):
        st.switch_page("ui/pages/home.py")


render()
