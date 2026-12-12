"""
Add Gesture wizard page placeholder (full 5-step wizard implemented in Phase 5).
"""
from __future__ import annotations

import streamlit as st

from ui.components import empty_state, page_header


def render() -> None:
    page_header(
        "Add gesture",
        "Guided 5-step wizard to record, quality-check, train, test, and map a custom gesture.",
    )
    if empty_state(
        "Add gesture wizard coming in Phase 5",
        "In the meantime, you can record gestures from the terminal using 'python scripts/record_gestures.py --all-defaults --sessions 3'.",
        button_label="Back to Home",
        key="add_gesture_placeholder_home",
    ):
        st.switch_page("ui/pages/home.py")


render()
