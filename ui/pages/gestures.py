"""
Gestures page for MudraForge dashboard.
Displays gesture cards with real sample counts, mappings, and edit/re-record/delete actions.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Dict, Optional

import streamlit as st

from src.actions import (
    ACTION_LABELS,
    AVAILABLE_ACTIONS,
    get_assigned_actions,
    get_available_actions_for_gesture,
    get_profile_mapping,
    load_mapping_config,
    save_mapping_config,
)
from src.packs import export_gesture_pack, import_gesture_pack
from src.profiles import get_user_paths
from src.recorder import (
    delete_gesture_samples,
    load_dataset_if_exists,
    summarize_dataset,
)
from ui.components import action_chip_html, card, empty_state, page_header, status_chip_html


def _load_per_gesture_recall(reports_path: Path, model_path: Path) -> Dict[str, float]:
    """Load per-gesture recall for the best model from classification_reports.json."""
    if not reports_path.exists():
        return {}
    try:
        reports = json.loads(reports_path.read_text(encoding="utf-8"))
        best_name: Optional[str] = None
        if model_path.exists():
            import joblib

            art = joblib.load(model_path)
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
def _confirm_delete_dialog(
    gesture_name: str,
    sample_count: int,
    dataset_path: Path,
    mapping_path: Path,
) -> None:
    st.warning(
        f"Delete **{gesture_name}**? This removes **{sample_count}** recorded samples from "
        f"`{dataset_path.name}` and clears its action mapping."
    )
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Cancel", use_container_width=True):
            st.rerun()
    with c2:
        if st.button("Delete permanently", type="primary", use_container_width=True):
            if dataset_path.exists() and sample_count > 0:
                delete_gesture_samples(gesture_name, dataset_path)
            cfg = load_mapping_config(mapping_path)
            for prof in cfg.get("profiles", {}).values():
                prof.get("mapping", {}).pop(gesture_name, None)
            save_mapping_config(cfg, mapping_path)
            st.toast(f"Deleted gesture '{gesture_name}'.", icon="🗑️")
            st.rerun()


def render() -> None:
    user_paths = get_user_paths()
    page_header(
        "Gestures",
        f"Inspect recorded samples, edit action bindings, and export/import packs (user: {user_paths.username}).",
    )

    top_left, top_right = st.columns([3, 1])
    with top_right:
        if st.button("Add gesture", type="primary", icon=":material/add:", use_container_width=True):
            st.switch_page("ui/pages/add_gesture.py")

    df = load_dataset_if_exists(user_paths.dataset_path)
    mapping_cfg = load_mapping_config(user_paths.mapping_path)
    _, arm_gesture, default_map = get_profile_mapping(mapping_cfg, "default")
    _, _, pres_map = get_profile_mapping(mapping_cfg, "presentation")
    recalls = _load_per_gesture_recall(
        user_paths.results_dir / "classification_reports.json",
        user_paths.model_path,
    )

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
                        assigned_other = get_assigned_actions(
                            mapping_cfg,
                            profile_name="default",
                            exclude_gesture=label,
                        )
                        free_actions = get_available_actions_for_gesture(
                            mapping_cfg,
                            profile_name="default",
                            current_gesture=label,
                        )
                        action_options = ["(Unmapped)", *free_actions]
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
                        if assigned_other:
                            blocked_str = ", ".join(
                                f"{ACTION_LABELS.get(a, a)} ({g})"
                                for a, g in assigned_other.items()
                            )
                            st.caption(f"Blocked (already mapped): {blocked_str}")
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
                            cfg = load_mapping_config(user_paths.mapping_path)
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
                            save_mapping_config(cfg, user_paths.mapping_path)
                            st.toast(f"Updated mapping for '{label}'.", icon="✅")
                            st.rerun()

                    b_rec, b_del = st.columns(2)
                    with b_rec:
                        if st.button("Re-record", key=f"rerec_{label}", use_container_width=True):
                            st.session_state["wizard_prefill_gesture"] = label
                            st.switch_page("ui/pages/add_gesture.py")
                    with b_del:
                        if st.button("Delete", key=f"del_{label}", use_container_width=True):
                            _confirm_delete_dialog(
                                label,
                                samples,
                                user_paths.dataset_path,
                                user_paths.mapping_path,
                            )

    st.write("")
    with card("Gesture packs (Export / Import)", "Share or back up gestures and mappings as a portable .zip pack"):
        exp_col, imp_col = st.columns(2)
        with exp_col:
            recorded_labels = sorted(summaries.keys())
            if df is not None and recorded_labels:
                chosen_pack = st.multiselect(
                    "Select gestures to export",
                    options=recorded_labels,
                    default=recorded_labels,
                    key="pack_export_select",
                )
                if chosen_pack:
                    pack_bytes = export_gesture_pack(
                        chosen_pack,
                        pack_name=f"mudraforge_{user_paths.username}_pack",
                        csv_path=user_paths.dataset_path,
                        mapping_path=user_paths.mapping_path,
                    )
                    st.download_button(
                        "Export pack (.zip)",
                        data=pack_bytes,
                        file_name=f"mudraforge_{user_paths.username}_pack.zip",
                        mime="application/zip",
                        use_container_width=True,
                    )
                else:
                    st.caption("Select at least one gesture to enable export.")
            else:
                st.caption("Record gestures first to export a pack.")

        with imp_col:
            uploaded = st.file_uploader(
                "Import gesture pack (.zip)",
                type=["zip"],
                key="pack_uploader",
            )
            if uploaded is not None:
                if st.button("Import pack", type="primary", key="btn_import_pack", use_container_width=True):
                    try:
                        res = import_gesture_pack(
                            uploaded.getvalue(),
                            csv_path=user_paths.dataset_path,
                            mapping_path=user_paths.mapping_path,
                        )
                        st.toast(
                            f"Imported {res.imported_samples} samples for {len(res.imported_gestures)} gesture(s).",
                            icon="📦",
                        )
                        st.rerun()
                    except (ValueError, zipfile.BadZipFile) as exc:
                        st.error(f"Could not import gesture pack: {exc}")


render()
