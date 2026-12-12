"""
Help page for MudraForge dashboard.
Explains the 5-step workflow, safety model, troubleshooting tips, and privacy guarantees.
"""
from __future__ import annotations

import streamlit as st

from ui.components import card, page_header


def render() -> None:
    page_header(
        "Help & Safety Guide",
        "Everything you need to run, train, troubleshoot, and present MudraForge safely.",
    )

    with card("How MudraForge works in 5 short steps"):
        st.markdown(
            """
            1. **Capture & Mirror:** Your webcam reads frames in memory and flips them like a mirror.
            2. **Track 21 Landmarks:** MediaPipe Hands extracts 21 3D coordinates `(x, y, z)` on your CPU.
            3. **Normalize to 63 Features:** Coordinates are centered on your wrist, aligned for left/right hands, and scaled by hand size so distance and position do not matter.
            4. **Classify & Smooth:** A trained scikit-learn classifier predicts the gesture, and a 7-frame smoother requires at least 5 matching votes at ≥70% confidence.
            5. **Safe Action Execution:** Only when **ARMED** and in **Live** mode does the controller trigger keyboard, media, scroll, or volume actions.
            """
        )

    st.write("")
    left, right = st.columns(2)

    with left:
        with card("The 4-layer safety model"):
            st.markdown(
                """
                - **Starts DISARMED:** Launching the app never fires actions immediately. Hold your arming gesture (`open_palm`) for **1.5 seconds** (or press **`a`**) to ARM, and it auto-disarms after **5 seconds** without a hand.
                - **Dry-run by default:** Both `python app.py` and the Live Control page default to **Dry-run** (logs intended actions without touching your keyboard or mouse) until you choose **Live**.
                - **Cooldowns & Neutral class:** Single-shot actions (Next slide, Screenshot) wait **1.0 second** between triggers; the mandatory **`neutral`** class teaches the model to ignore relaxed hands.
                - **PyAutoGUI Fail-Safe:** Moving your mouse quickly to any corner of the screen aborts PyAutoGUI input immediately.
                """
            )

    with right:
        with card("Privacy guarantee (offline & zero video saved)"):
            st.markdown(
                """
                - **100% Offline CPU:** No cloud APIs, no login, no telemetry, and no internet connection required at runtime.
                - **Video is never saved:** Webcam frames are processed strictly in RAM and discarded immediately after landmark extraction.
                - **What is stored:** Only normalized 63-number feature vectors are appended to `data/gestures.csv` (plus optional desktop screenshots if you trigger the `screenshot` action).
                """
            )

    st.write("")
    with card("Troubleshooting tips"):
        t1, t2, t3 = st.columns(3)
        with t1:
            st.markdown("**Lighting & Background**")
            st.write(
                "Face a light source rather than sitting with a bright window behind you. "
                "Avoid fast-moving hands in the background since MudraForge tracks 1 hand."
            )
        with t2:
            st.markdown("**Distance & Angle**")
            st.write(
                "Keep your whole hand visible inside the frame, roughly 40–80 cm from the webcam. "
                "When recording a gesture, include 3 rounds (normal, far, slightly tilted)."
            )
        with t3:
            st.markdown("**Presentation Mode Focus**")
            st.write(
                "After clicking **Start presentation mode**, press **F5** in PowerPoint (or Present in Google Slides) "
                "so the slideshow window has keyboard focus for Right/Left arrow keys."
            )


render()
