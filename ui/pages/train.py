"""
Train and Compare page for MudraForge dashboard.
Trains all 4 pipelines, highlights the winner, displays confusion matrices, and supports rollback.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib
import pandas as pd
import streamlit as st

from src.profiles import get_user_paths
from src.recorder import load_dataset_if_exists
from src.trainer import (
    list_archived_models,
    rollback_model,
    train_and_compare,
)
from ui.components import card, empty_state, page_header, status_chip_html

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _load_archive_entries(archive_dir: Path) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    for path in list_archived_models(archive_dir):
        try:
            art = joblib.load(path)
            metrics = art.get("metrics", {}) if isinstance(art, dict) else {}
            entries.append({
                "path": path,
                "filename": path.name,
                "model_name": art.get("model_name", "unknown") if isinstance(art, dict) else "unknown",
                "trained_at": art.get("trained_at", "unknown") if isinstance(art, dict) else "unknown",
                "holdout_accuracy": metrics.get("holdout_accuracy"),
            })
        except Exception:
            entries.append({
                "path": path,
                "filename": path.name,
                "model_name": "unreadable",
                "trained_at": "-",
                "holdout_accuracy": None,
            })
    return entries


def render() -> None:
    user_paths = get_user_paths()
    comparison_csv = user_paths.results_dir / "model_comparison.csv"
    page_header(
        "Train and compare",
        f"Train KNN, RandomForest, SVM, and LogisticRegression (user: {user_paths.username}).",
    )

    df = load_dataset_if_exists(user_paths.dataset_path)
    n_classes = int(df["label"].nunique()) if df is not None else 0
    can_train = n_classes >= 2

    with card("Model training"):
        c1, c2 = st.columns([2, 1])
        with c1:
            if can_train:
                st.write(
                    f"Dataset ready: **{len(df)}** samples across **{n_classes}** gesture classes "
                    f"and **{df['session_id'].nunique()}** session(s)."
                )
            else:
                st.warning("Record at least 2 gesture classes (including 'neutral') before training.")
        with c2:
            if st.button(
                "Train all models",
                type="primary",
                icon=":material/model_training:",
                disabled=not can_train,
                help="Need at least 2 gesture classes to train." if not can_train else "Train and compare all 4 classifiers",
                use_container_width=True,
            ):
                with st.spinner("Training KNN, RandomForest, SVM, and LogisticRegression..."):
                    summary = train_and_compare(
                        csv_path=user_paths.dataset_path,
                        models_dir=user_paths.models_dir,
                        results_dir=user_paths.results_dir,
                    )
                st.toast(f"Training complete! Best model: {summary.best_model_name}", icon="✅")
                if summary.warning:
                    st.warning(summary.warning)
                st.rerun()

    if not comparison_csv.exists():
        empty_state(
            "No model comparison results yet",
            "Click 'Train all models' above or run 'python scripts/train_models.py' once you have recorded gestures.",
        )
    else:
        comp_df = pd.read_csv(comparison_csv)
        if comp_df.empty:
            empty_state("Comparison file is empty", "Re-run 'Train all models' to generate metrics.")
        else:
            if "split_strategy" in comp_df.columns and "stratified_fallback" in comp_df["split_strategy"].values:
                st.warning(
                    "Last training run used a stratified fallback (<3 independent sessions per class). "
                    "Metrics may be optimistic until you record 3+ sessions per gesture."
                )

            with card("Classifier comparison"):
                def _highlight_best(row: pd.Series) -> List[str]:
                    if bool(row.get("is_best", False)):
                        return ["background-color: rgba(26, 115, 232, 0.14); font-weight: 500"] * len(row)
                    return [""] * len(row)

                styled = comp_df.style.apply(_highlight_best, axis=1).format({
                    "cv_macro_f1_mean": "{:.3f}",
                    "cv_macro_f1_std": "{:.3f}",
                    "holdout_accuracy": "{:.3f}",
                    "holdout_macro_f1": "{:.3f}",
                    "inference_ms_per_sample": "{:.4f}",
                })
                st.dataframe(styled, use_container_width=True, hide_index=True)

            ch_col, cm_col = st.columns(2)
            with ch_col:
                with card("Macro-F1 comparison"):
                    fig, ax = plt.subplots(figsize=(5.5, 3.6))
                    models = comp_df["model_name"].tolist()
                    cv_scores = comp_df["cv_macro_f1_mean"].tolist()
                    colors = [
                        "#1A73E8" if bool(b) else "#AECBFA"
                        for b in comp_df["is_best"].tolist()
                    ]
                    bars = ax.bar(models, cv_scores, color=colors)
                    ax.set_ylim(0, 1.08)
                    ax.set_ylabel("CV Macro-F1")
                    ax.set_title("Cross-Validation Macro-F1 by Classifier")
                    for bar, val in zip(bars, cv_scores):
                        ax.text(
                            bar.get_x() + bar.get_width() / 2,
                            val + 0.02,
                            f"{val:.3f}",
                            ha="center",
                            fontsize=9,
                        )
                    plt.xticks(rotation=15)
                    plt.tight_layout()
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)

            with cm_col:
                with card("Confusion matrix (blue scale)"):
                    selected_model = st.selectbox(
                        "Inspect model confusion matrix",
                        options=comp_df["model_name"].tolist(),
                        index=int(comp_df["is_best"].idxmax()) if "is_best" in comp_df else 0,
                    )
                    cm_png = user_paths.results_dir / f"confusion_matrix_{selected_model.lower()}.png"
                    if cm_png.exists():
                        st.image(str(cm_png), use_container_width=True)
                    else:
                        st.info(f"Confusion matrix image not found for {selected_model}.")

    st.write("")
    with card("Model history & Rollback", "Previous models archived automatically before each overwrite"):
        if user_paths.model_path.exists():
            try:
                cur_art = joblib.load(user_paths.model_path)
                cur_acc = cur_art.get("metrics", {}).get("holdout_accuracy")
                acc_txt = f"{cur_acc * 100:.1f}%" if isinstance(cur_acc, (int, float)) else "n/a"
                st.markdown(
                    f"Active model: {status_chip_html(cur_art.get('model_name', 'unknown'), tone='success', symbol='✓')} "
                    f"trained at `{cur_art.get('trained_at', 'n/a')}` (Hold-out accuracy: **{acc_txt}**)",
                    unsafe_allow_html=True,
                )
            except Exception:
                pass

        archives = _load_archive_entries(user_paths.archive_dir)
        if not archives:
            st.caption("No archived models yet. An archive backup is created automatically whenever you retrain.")
        else:
            for item in archives[:10]:
                r1, r2, r3 = st.columns([2.2, 1.2, 1])
                acc_val = (
                    f"{item['holdout_accuracy'] * 100:.1f}%"
                    if isinstance(item["holdout_accuracy"], (int, float))
                    else "n/a"
                )
                r1.write(f"**{item['model_name']}** (`{item['filename']}`)")
                r2.caption(f"{item['trained_at']} • Acc: {acc_val}")
                if r3.button("Rollback", key=f"rb_{item['filename']}", use_container_width=True):
                    rollback_model(
                        archive_path=item["path"],
                        model_path=user_paths.model_path,
                        archive_dir=user_paths.archive_dir,
                    )
                    st.toast(f"Restored model {item['filename']}.", icon="↩️")
                    st.rerun()


render()
