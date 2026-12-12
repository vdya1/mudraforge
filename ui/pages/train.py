"""
Train and Compare page placeholder (implemented in Phase 5).
"""
from __future__ import annotations

import streamlit as st

from ui.components import empty_state, page_header


def render() -> None:
    page_header(
        "Train and compare",
        "Train KNN, RandomForest, SVM, and LogisticRegression and inspect confusion matrices.",
    )
    if empty_state(
        "Training studio coming in Phase 5",
        "You can currently train and compare all 4 models via CLI with 'python scripts/train_models.py'.",
        button_label="Back to Home",
        key="train_placeholder_home",
    ):
        st.switch_page("ui/pages/home.py")


render()
