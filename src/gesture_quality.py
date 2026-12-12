"""
Gesture quality analysis module.
Checks sample sufficiency, centroid similarity separation, and post-train confusion.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from src.recorder import DEFAULT_DATASET_PATH, FEATURE_COLUMNS, load_dataset_if_exists
from src.trainer import DEFAULT_MODEL_PATH, DEFAULT_RESULTS_DIR


@dataclass(frozen=True)
class QualityCheckResult:
    """Structured traffic-light result for one quality dimension."""

    name: str
    status: str  # "pass", "warn", or "fail"
    summary: str
    advice: str
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GestureQualityReport:
    """Combined quality report across samples, similarity, and confusion checks."""

    gesture: str
    samples_check: QualityCheckResult
    similarity_check: QualityCheckResult
    confusion_check: QualityCheckResult

    @property
    def overall_status(self) -> str:
        statuses = {
            self.samples_check.status,
            self.similarity_check.status,
            self.confusion_check.status,
        }
        if "fail" in statuses:
            return "fail"
        if "warn" in statuses:
            return "warn"
        return "pass"


def check_sample_sufficiency(
    df: Optional[pd.DataFrame],
    gesture: str,
) -> QualityCheckResult:
    """Check whether a gesture has >= 100 samples across >= 2 recording sessions."""
    if df is None or df.empty:
        return QualityCheckResult(
            name="Sample sufficiency",
            status="fail",
            summary="No recorded dataset found.",
            advice="Record at least 100 samples across 2 or more sessions first.",
            details={"sample_count": 0, "session_count": 0},
        )

    subset = df[df["label"] == gesture]
    samples = int(len(subset))
    sessions = int(subset["session_id"].nunique()) if samples > 0 else 0
    details = {"sample_count": samples, "session_count": sessions}

    if samples >= 100 and sessions >= 2:
        extra = (
            " Recording a 3rd session is recommended for GroupShuffleSplit validation."
            if sessions == 2
            else " Great cross-session coverage."
        )
        return QualityCheckResult(
            name="Sample sufficiency",
            status="pass",
            summary=f"{samples} samples across {sessions} session(s).",
            advice=f"Meets the minimum (>=100 samples, >=2 sessions).{extra}",
            details=details,
        )

    if samples >= 40:
        return QualityCheckResult(
            name="Sample sufficiency",
            status="warn",
            summary=f"{samples} samples across {sessions} session(s).",
            advice="Record at least 100 samples across 2+ sessions (vary distance and angle) for stable recognition.",
            details=details,
        )

    return QualityCheckResult(
        name="Sample sufficiency",
        status="fail",
        summary=f"Only {samples} sample(s) across {sessions} session(s).",
        advice="Record at least 100 samples across 2+ separate rounds before trusting accuracy.",
        details=details,
    )


def check_gesture_similarity(
    df: Optional[pd.DataFrame],
    gesture: str,
) -> QualityCheckResult:
    """
    Compare mean feature vector distance against existing gestures.

    Warns if Euclidean distance to the closest existing gesture is below 50% of the
    median pairwise distance among existing gestures.
    """
    if df is None or df.empty:
        return QualityCheckResult(
            name="Pose similarity",
            status="warn",
            summary="Cannot measure similarity without a dataset.",
            advice="Record samples first to compare against existing gestures.",
        )

    target_df = df[df["label"] == gesture]
    if target_df.empty:
        return QualityCheckResult(
            name="Pose similarity",
            status="fail",
            summary=f"No samples found for '{gesture}'.",
            advice="Record at least one round before running similarity checks.",
        )

    feature_cols = list(FEATURE_COLUMNS)
    new_mean = target_df[feature_cols].to_numpy(dtype=np.float32).mean(axis=0)

    other_means: Dict[str, np.ndarray] = {}
    for other_label, group in df[df["label"] != gesture].groupby("label"):
        other_means[str(other_label)] = group[feature_cols].to_numpy(dtype=np.float32).mean(axis=0)

    if not other_means:
        return QualityCheckResult(
            name="Pose similarity",
            status="pass",
            summary="First gesture in the dataset.",
            advice="Add more gestures (including 'neutral') to check inter-class separation.",
            details={"closest_gesture": None, "min_distance": None},
        )

    distances = {
        lbl: float(np.linalg.norm(new_mean - mean_vec))
        for lbl, mean_vec in other_means.items()
    }
    closest_label, min_dist = min(distances.items(), key=lambda kv: kv[1])

    other_labels = sorted(other_means.keys())
    median_pairwise: Optional[float] = None
    if len(other_labels) >= 2:
        pair_dists: List[float] = []
        for i in range(len(other_labels)):
            for j in range(i + 1, len(other_labels)):
                d = float(np.linalg.norm(other_means[other_labels[i]] - other_means[other_labels[j]]))
                pair_dists.append(d)
        median_pairwise = float(np.median(pair_dists))
        threshold = 0.50 * median_pairwise
        too_close = min_dist < threshold
    else:
        threshold = 0.50
        too_close = min_dist < threshold

    details = {
        "closest_gesture": closest_label,
        "min_distance": min_dist,
        "median_pairwise_distance": median_pairwise,
        "threshold": threshold,
    }

    if too_close:
        ref_str = (
            f"50% of existing median ({median_pairwise:.3f})"
            if median_pairwise is not None
            else f"reference threshold ({threshold:.3f})"
        )
        return QualityCheckResult(
            name="Pose similarity",
            status="warn",
            summary=f"Very close to '{closest_label}' (distance {min_dist:.3f} < {ref_str}).",
            advice=(
                f"'{gesture}' may get confused with '{closest_label}'. Try adjusting finger spacing "
                "or hand tilt and re-recording."
            ),
            details=details,
        )

    return QualityCheckResult(
        name="Pose similarity",
        status="pass",
        summary=f"Distinct from existing gestures (closest: '{closest_label}', distance {min_dist:.3f}).",
        advice="Mean hand pose is well separated from your existing gesture vocabulary.",
        details=details,
    )


def check_post_train_confusion(
    gesture: str,
    results_dir: Optional[Path] = None,
    model_path: Optional[Path] = None,
) -> QualityCheckResult:
    """Check per-class recall and top confused class after retraining."""
    res_dir = Path(results_dir) if results_dir is not None else DEFAULT_RESULTS_DIR
    m_path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
    reports_path = res_dir / "classification_reports.json"
    cms_path = res_dir / "confusion_matrices.json"

    if not reports_path.exists():
        return QualityCheckResult(
            name="Post-training confusion",
            status="warn",
            summary="No evaluation report available yet.",
            advice="Complete Step 4 (Train) to measure per-class recall and confusion.",
        )

    try:
        reports = json.loads(reports_path.read_text(encoding="utf-8"))
    except Exception:
        return QualityCheckResult(
            name="Post-training confusion",
            status="warn",
            summary="Could not read classification_reports.json.",
            advice="Re-run training in Step 4 to regenerate evaluation reports.",
        )

    best_name: Optional[str] = None
    if m_path.exists():
        try:
            art = joblib.load(m_path)
            if isinstance(art, dict):
                best_name = art.get("model_name")
        except Exception:
            best_name = None

    model_key = best_name if best_name and best_name in reports else next(iter(reports.keys()), None)
    if not model_key:
        return QualityCheckResult(
            name="Post-training confusion",
            status="warn",
            summary="No model metrics found.",
            advice="Train the model in Step 4 first.",
        )

    report = reports[model_key]
    if gesture not in report or not isinstance(report[gesture], dict):
        return QualityCheckResult(
            name="Post-training confusion",
            status="warn",
            summary=f"'{gesture}' is not included in the latest trained model ({model_key}).",
            advice="Run Step 4 (Train) so the classifier learns this new gesture.",
        )

    recall = float(report[gesture].get("recall", 0.0))
    confused_with: Optional[str] = None
    confused_count = 0

    if cms_path.exists():
        try:
            cms = json.loads(cms_path.read_text(encoding="utf-8"))
            cm_entry = cms.get(model_key)
            if cm_entry and gesture in cm_entry.get("labels", []):
                labels = cm_entry["labels"]
                matrix = cm_entry["matrix"]
                row_idx = labels.index(gesture)
                row_vals = matrix[row_idx]
                best_other_count = 0
                for col_idx, cnt in enumerate(row_vals):
                    if col_idx != row_idx and int(cnt) > best_other_count:
                        best_other_count = int(cnt)
                        confused_with = str(labels[col_idx])
                confused_count = best_other_count
        except Exception:
            pass

    details = {
        "model_name": model_key,
        "recall": recall,
        "most_confused_with": confused_with,
        "confused_count": confused_count,
    }

    if recall >= 0.85:
        conf_note = (
            f" Occasional overlap with '{confused_with}' ({confused_count} sample(s))."
            if confused_with
            else " Zero hold-out confusion observed."
        )
        return QualityCheckResult(
            name="Post-training confusion",
            status="pass",
            summary=f"{model_key} recall for '{gesture}': {recall * 100:.1f}%.",
            advice=f"Strong recognition performance.{conf_note}",
            details=details,
        )

    if recall >= 0.65:
        target_msg = f" Most confused with '{confused_with}'." if confused_with else ""
        return QualityCheckResult(
            name="Post-training confusion",
            status="warn",
            summary=f"{model_key} recall for '{gesture}' is moderate ({recall * 100:.1f}%).{target_msg}",
            advice="Record another session with clearer pose contrast or use Rollback if needed.",
            details=details,
        )

    target_msg = f" Frequently confused with '{confused_with}'." if confused_with else ""
    return QualityCheckResult(
        name="Post-training confusion",
        status="fail",
        summary=f"Low recall for '{gesture}' ({recall * 100:.1f}%).{target_msg}",
        advice="Re-record with a more distinct hand shape or roll back to the previous model.",
        details=details,
    )


def evaluate_gesture_quality(
    gesture: str,
    csv_path: Optional[Path] = None,
    results_dir: Optional[Path] = None,
    model_path: Optional[Path] = None,
) -> GestureQualityReport:
    """Run all three quality checks for `gesture` and return a structured report."""
    df = load_dataset_if_exists(csv_path if csv_path is not None else DEFAULT_DATASET_PATH)
    return GestureQualityReport(
        gesture=gesture,
        samples_check=check_sample_sufficiency(df, gesture),
        similarity_check=check_gesture_similarity(df, gesture),
        confusion_check=check_post_train_confusion(
            gesture, results_dir=results_dir, model_path=model_path
        ),
    )
