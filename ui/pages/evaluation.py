"""
Evaluation page for MudraForge dashboard.
Shows real cross-session, live accuracy, latency, FPS, and false-trigger metrics from results/.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib
import pandas as pd
import streamlit as st

from src.events import compute_usage_analytics
from src.profiles import get_user_paths
from src.settings import PROJECT_ROOT
from ui.components import card, empty_state, page_header, stat_tile

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SCRIPTS_DIR = PROJECT_ROOT / "scripts"


def _read_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _launch_eval_script(script_name: str) -> bool:
    script_path = SCRIPTS_DIR / script_name
    if not script_path.exists():
        return False
    subprocess.Popen([sys.executable, str(script_path)], cwd=str(PROJECT_ROOT))
    return True


def render() -> None:
    user_paths = get_user_paths()
    page_header(
        "Evaluation",
        f"Honest measurements for user '{user_paths.username}' read directly from results/.",
    )

    comp_path = user_paths.results_dir / "model_comparison.csv"
    reports_path = user_paths.results_dir / "classification_reports.json"
    live_acc_data = _read_json_if_exists(user_paths.results_dir / "live_accuracy.json")
    latency_data = _read_json_if_exists(user_paths.results_dir / "latency.json")
    false_trig_data = _read_json_if_exists(user_paths.results_dir / "false_triggers.json")

    cross_val = "Not measured yet"
    cross_hint = "Train models with ≥3 sessions"
    comp_df: Optional[pd.DataFrame] = None
    if comp_path.exists():
        try:
            comp_df = pd.read_csv(comp_path)
            if not comp_df.empty and "is_best" in comp_df.columns:
                best_row = comp_df[comp_df["is_best"] == True].iloc[0]  # noqa: E712
                cross_val = f"{float(best_row['holdout_accuracy']) * 100:.1f}%"
                cross_hint = f"{best_row['model_name']} ({best_row.get('split_strategy', 'n/a')})"
        except Exception:
            comp_df = None

    live_val = (
        f"{float(live_acc_data['overall_accuracy']) * 100:.1f}%"
        if live_acc_data and "overall_accuracy" in live_acc_data
        else "Not measured yet"
    )
    live_hint = (
        f"{live_acc_data.get('total_trials', 0)} trials"
        if live_acc_data
        else "Run live accuracy test"
    )

    lat_val = (
        f"{float(latency_data['total_mean_ms']):.1f} ms"
        if latency_data and "total_mean_ms" in latency_data
        else "Not measured yet"
    )
    lat_hint = (
        f"p95: {float(latency_data['total_p95_ms']):.1f} ms"
        if latency_data and "total_p95_ms" in latency_data
        else "Run latency benchmark"
    )

    fps_val = (
        f"{float(latency_data['fps']):.1f}"
        if latency_data and "fps" in latency_data
        else "Not measured yet"
    )
    fps_hint = "Frames per second on CPU" if latency_data else "Measured with latency test"

    ft_val = (
        f"{float(false_trig_data['false_triggers_per_min']):.2f}/min"
        if false_trig_data and "false_triggers_per_min" in false_trig_data
        else "Not measured yet"
    )
    ft_hint = (
        f"{false_trig_data.get('false_triggers', 0)} in {false_trig_data.get('duration_seconds', 60)}s"
        if false_trig_data
        else "Run 60s resting-hand test"
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        stat_tile("Cross-session acc", cross_val, cross_hint)
    with c2:
        stat_tile("Live accuracy", live_val, live_hint)
    with c3:
        stat_tile("Avg latency", lat_val, lat_hint)
    with c4:
        stat_tile("Pipeline FPS", fps_val, fps_hint)
    with c5:
        stat_tile("False triggers", ft_val, ft_hint)

    st.write("")
    with card("Benchmark test runners", "Launch real measurement scripts (writes results to results/)"):
        model_ready = user_paths.model_path.exists()
        b1, b2, b3 = st.columns(3)

        tests_info = [
            (b1, "Run live accuracy test", "live_accuracy_test.py", "20 trials per gesture on webcam"),
            (b2, "Run latency & FPS test", "evaluate_latency.py", "Measures average, p95 latency & FPS"),
            (b3, "Run false-trigger test", "false_trigger_test.py", "60s resting-hand safety check"),
        ]
        for col, label, script_file, desc in tests_info:
            with col:
                script_exists = (SCRIPTS_DIR / script_file).exists()
                disabled = (not model_ready) or (not script_exists)
                tip = (
                    "Train a model first."
                    if not model_ready
                    else ("Available in Phase 6." if not script_exists else desc)
                )
                if st.button(label, disabled=disabled, help=tip, use_container_width=True):
                    if _launch_eval_script(script_file):
                        st.toast(f"Launched {script_file}.", icon="📊")

    st.write("")
    reports_data = _read_json_if_exists(reports_path)
    if reports_data is None and comp_df is None:
        if empty_state(
            "No evaluation results measured yet",
            "Train your models or run the evaluation benchmarks to see per-gesture precision, recall, and latency charts.",
            button_label="Go to Train and compare",
            key="eval_go_train",
        ):
            st.switch_page("ui/pages/train.py")

    if reports_data:
        with card("Per-gesture recall & F1-score"):
            model_names = list(reports_data.keys())
            chosen = st.selectbox("Select trained classifier", options=model_names)
            rep = reports_data[chosen]
            rows = [
                {
                    "Gesture": lbl,
                    "Precision": vals.get("precision", 0.0),
                    "Recall": vals.get("recall", 0.0),
                    "F1-score": vals.get("f1-score", 0.0),
                    "Support": int(vals.get("support", 0)),
                }
                for lbl, vals in rep.items()
                if isinstance(vals, dict) and lbl not in ("macro avg", "weighted avg")
            ]
            if rows:
                rep_df = pd.DataFrame(rows)
                fig, ax = plt.subplots(figsize=(7.5, 3.6))
                x = range(len(rep_df))
                ax.bar([i - 0.2 for i in x], rep_df["Precision"], width=0.2, label="Precision", color="#AECBFA")
                ax.bar(x, rep_df["Recall"], width=0.2, label="Recall", color="#1A73E8")
                ax.bar([i + 0.2 for i in x], rep_df["F1-score"], width=0.2, label="F1-score", color="#1E8E3E")
                ax.set_xticks(list(x))
                ax.set_xticklabels(rep_df["Gesture"], rotation=20, ha="right")
                ax.set_ylim(0, 1.08)
                ax.set_ylabel("Score")
                ax.legend()
                plt.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
                st.dataframe(rep_df, use_container_width=True, hide_index=True)

    if latency_data and "stages_ms" in latency_data:
        with card("Stage latency breakdown (ms)"):
            stages = latency_data["stages_ms"]
            st.bar_chart(pd.DataFrame.from_dict(stages, orient="index", columns=["Mean ms"]))

    st.write("")
    analytics = compute_usage_analytics(user_paths.events_path)
    with card("Usage analytics", "Computed from real activity logged in results/events.csv"):
        if analytics["total_events"] == 0:
            st.caption("No usage events logged yet. Run Live control to collect gesture usage analytics.")
        else:
            u1, u2, u3, u4 = st.columns(4)
            u1.metric("Total events", analytics["total_events"])
            u2.metric("Live events", analytics["live_events"])
            u3.metric("Dry-run events", analytics["dry_run_events"])
            mean_c = analytics["mean_confidence"]
            u4.metric("Avg confidence", f"{mean_c * 100:.1f}%" if mean_c is not None else "n/a")

            g_col, a_col = st.columns(2)
            with g_col:
                if analytics["top_gestures"]:
                    st.caption("Most recognized gestures")
                    st.bar_chart(pd.Series(analytics["top_gestures"], name="Count"))
            with a_col:
                if analytics["top_actions"]:
                    st.caption("Most triggered actions")
                    st.bar_chart(pd.Series(analytics["top_actions"], name="Count"))


render()
