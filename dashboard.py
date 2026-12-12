"""
MudraForge Streamlit Dashboard entry point.
Uses st.navigation with Material Design 3-inspired theme tokens and icons.
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ui.theme import inject_theme


def main() -> None:
    st.set_page_config(
        page_title="MudraForge — Forge your own gestures",
        page_icon="🖐️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_theme()

    pages = [
        st.Page("ui/pages/home.py", title="Home", icon=":material/home:", default=True),
        st.Page("ui/pages/live_control.py", title="Live control", icon=":material/play_circle:"),
        st.Page("ui/pages/gestures.py", title="Gestures", icon=":material/pan_tool:"),
        st.Page("ui/pages/add_gesture.py", title="Add gesture", icon=":material/add_circle:"),
        st.Page("ui/pages/train.py", title="Train and compare", icon=":material/model_training:"),
        st.Page("ui/pages/evaluation.py", title="Evaluation", icon=":material/analytics:"),
        st.Page("ui/pages/settings_page.py", title="Settings", icon=":material/settings:"),
        st.Page("ui/pages/help_page.py", title="Help", icon=":material/help:"),
    ]

    with st.sidebar:
        st.markdown("### 🖐️ MudraForge")
        st.caption("Forge your own gestures • Offline CPU")

    nav = st.navigation(pages)
    nav.run()


if __name__ == "__main__":
    main()
