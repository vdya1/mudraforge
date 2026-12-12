"""
Gestures page for MudraForge dashboard.
Displays gesture cards with real sample counts, mappings, and edit/re-record/delete actions.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import streamlit as st

from src.actions import (
    ACTION_LABELS,
    AVAILABLE_ACTIONS,
    get_profile_mapping,
    load_mapping_config,
    save_mapping_config,
)
from src.recorder import (
    DEFAULT_DATASET_PATH,
    delete_gesture_samples,
    load_dataset_if_exists,
    summarize_dataset,
)
from src.settings import PROJECT_ROOT
from ui.components import action_chip_html, card, empty_state, page_header, status_chip_html

REPORTS_JSON_PATH: Path = PROJECT_ROOT / "results" / "classification_reports.json"
BEST_MODEL_PATH: Path = PROJECT_ROOT / "models" / "best_model.joblib"


def _load_per_gesture_recall() -> Dict[str, float]:
    """Load per-gesture recall for the best model from classification_reports.json."""
    if not REPORTS_JSON_PATH.exists():
        return {}
    try:
        reports = json.loads(REPORTS_JSON_PATH.read_text(encoding="utf-8"))
        # Identify best model name if available
        best_name: Optional[str] = None
        if BEST_MODEL_PATH.exists():
            import joblib

            art = joblib.load(BEST_MODEL_PATH)
            best_name = art.get("model_name")
        target = reports.get(best_name) if best_name and best_name in reports else next(iter(reports.values()), {})
        return {
            label: float(vals["recall"])
            for label, vals in target.items()
            if isinstance(vals, dict) and "recall" in vals
        }
    except Exception:
        return {}


@st.dialog("Delete gesture")
def _confirm_delete_dialog(gesture_name: str, sample_count: int) -> None:
    st.warning(
        f"Delete **{gesture_name}**? This removes **{sample_count}** recorded samples from "
        "`data/gestures.csv` and clears its action mapping."
    )
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Cancel", use_container_width=True):
            st.rerun()
    with c2:
        if st.button("Delete permanently", type="primary", use_container_width=True):
            if DEFAULT_DATASET_PATH.exists() and sample_count > 0:
                delete_gesture_samples(gesture_name, DEFAULT_DATASET_PATH)
            cfg = load_mapping_config()
            for prof in cfg.get("profiles", {}).values():
                prof.get("mapping", {}).pop(gesture_name, None)
            save_mapping_config(cfg)
            st.toast(f"Deleted gesture '{gesture_name}'.", icon="🗑️")
            st.rerun()


def render() -> None:
    page_header(
        "Gestures",
        "Inspect recorded samples, edit action bindings, re-record, or clean up gestures.",
    )

    top_left, top_right = st.columns([3, 1])
    with top_right:
        if st.button("Add gesture", type="primary", icon=":material/add:", use_container_width=True):
            st.switch_page("ui/pages/add_gesture.py")

    df = load_dataset_if_exists(DEFAULT_DATASET_PATH)
    mapping_cfg = load_mapping_config()
    _, arm_gesture, default_map = get_profile_mapping(mapping_cfg, "default")
    _, _, pres_map = get_profile_mapping(mapping_cfg, "presentation")
    recalls = _load_per_gesture_recall()

    summaries = {s.label: s for s in summarize_dataset(df)} if df is not None else {}
    all_labels = sorted(set(summaries.keys()) | set(default_map.keys()) | set(pres_map.keys()))

    if not all_labels:
        if empty_state(
            "No gestures recorded yet",
            "Use the Add gesture wizard or run 'python scripts/record_gestures.py --all-defaults --sessions 3' to start.",
            button_label="Add your first gesture",
            key="gestures_empty_btn",
        ):
            st.switch_page("ui/pages/add_gesture.py")
        return

    with top_left:
        st.caption(
            f"Showing {len(all_labels)} gesture(s). Arming gesture: **{arm_gesture}**. "
            "Edits save immediately without restarting."
        )

    cols = st.columns(3)
    for idx, label in enumerate(all_labels):
        summary = summaries.get(label)
        samples = summary.sample_count if summary else 0
        sessions = summary.session_count if summary else 0
        mapped_action = default_map.get(label)
        recall = recalls.get(label)

        with cols[idx % 3]:
            with card():
                st.markdown(f"### :material/pan_tool: `{label}`")
                if label == arm_gesture:
                    st.markdown(
                        action_chip_html(None).replace("Unmapped", "Arming toggle (1.5s)"),
                        unsafe_allow_html=True,
                    )
                elif label == "neutral":
                    st.markdown(
                        status_chip_html("Neutral (idle / no action)", tone="muted", symbol="⏸"),
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(action_chip_html(mapped_action), unsafe_allow_html=True)

                st.write("")
                m1, m2 = st.columns(2)
                m1.metric("Samples", samples)
                m2.metric("Sessions", sessions)

                if recall is not None:
                    st.caption(f"Last model recall: **{recall * 100:.1f}%**")
                else:
                    st.caption("Last model recall: Not measured yet")

                if samples < 100 or sessions < 2:
                    st.markdown(
                        status_chip_html("Low data (need ≥100 samples, ≥2 sessions)", tone="warning", symbol="!"),
                        unsafe_allow_html=True,
                    )

                with st.expander("Manage"):
                    if label not in (arm_gesture, "neutral"):
                        action_options = ["(Unmapped)", *AVAILABLE_ACTIONS]
                        cur_idx = (
                            action_options.index(mapped_action)
                            if mapped_action in action_options
                            else 0
                        )
                        chosen_action = st.selectbox(
                            "Mapped action",
                            options=action_options,
                            index=cur_idx,
                            format_func=lambda k: ACTION_LABELS.get(k, k),
                            key=f"map_sel_{label}",
                        )
                        in_pres = label in pres_map
                        allow_pres = chosen_action in ("next_slide", "prev_slide")
                        pres_checked = st.checkbox(
                            "Include in presentation mode",
                            value=in_pres and allow_pres,
                            disabled=not allow_pres,
                            help="Presentation mode only allows next_slide or prev_slide.",
                            key=f"pres_chk_{label}",
                        )
                        if st.button("Save mapping", key=f"save_map_{label}", use_container_width=True):
                            cfg = load_mapping_config()
                            def_prof = cfg["profiles"]["default"]["mapping"]
                            pres_prof = cfg["profiles"]["presentation"]["mapping"]
                            if chosen_action == "(Unmapped)":
                                def_prof.pop(label, None)
                                pres_prof.pop(label, None)
                            else:
                                def_prof[label] = chosen_action
                                if allow_pres and pres_checked:
                                    pres_prof[label] = chosen_action
                                else:
                                    pres_prof.pop(label, None)
                            save_mapping_config(cfg)
                            st.toast(f"Updated mapping for '{label}'.", icon="✅")
                            st.rerun()

                    b_rec, b_del = st.columns(2)
                    with b_rec:
                        if st.button("Re-record", key=f"rerec_{label}", use_container_width=True):
                            st.session_state["wizard_prefill_gesture"] = label
                            st.switch_page("ui/pages/add_gesture.py")
                    with b_del:
                        if st.button("Delete", key=f"del_{label}", use_container_width=True):
                            _confirm_delete_dialog(label, samples)


render()
