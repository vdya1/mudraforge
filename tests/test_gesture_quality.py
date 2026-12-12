"""
Unit tests for GestureQuality checks (sample sufficiency, similarity, post-train confusion).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.features import FEATURE_DIM
from src.gesture_quality import (
    check_gesture_similarity,
    check_post_train_confusion,
    check_sample_sufficiency,
    evaluate_gesture_quality,
)
from src.recorder import GestureRecorder, load_dataset


def _make_dataset(tmp_path: Path) -> Path:
    csv_path = tmp_path / "gestures.csv"
    rng = np.random.default_rng(7)
    # Existing gestures well separated in 63-D space
    centers = {"open_palm": 0.0, "fist": 4.0, "neutral": -4.0}
    for sid in ("s1", "s2", "s3"):
        rec = GestureRecorder(csv_path=csv_path, session_id=sid)
        for lbl, center in centers.items():
            vecs = center + rng.normal(0.0, 0.05, size=(40, FEATURE_DIM)).astype(np.float32)
            rec.save_batch(lbl, vecs)
    return csv_path


def test_sample_sufficiency_pass_warn_fail(tmp_path: Path) -> None:
    """Verify >=100 samples across >=2 sessions passes, <100 warns, <40 fails."""
    csv_path = _make_dataset(tmp_path)
    df = load_dataset(csv_path)
    res_pass = check_sample_sufficiency(df, "open_palm")
    assert res_pass.status == "pass"

    rec_warn = GestureRecorder(csv_path=csv_path, session_id="s4")
    rec_warn.save_batch("point", np.ones((50, FEATURE_DIM), dtype=np.float32))
    df_w = load_dataset(csv_path)
    assert check_sample_sufficiency(df_w, "point").status == "warn"

    rec_fail = GestureRecorder(csv_path=csv_path, session_id="s5")
    rec_fail.save_batch("wave", np.ones((15, FEATURE_DIM), dtype=np.float32))
    df_f = load_dataset(csv_path)
    assert check_sample_sufficiency(df_f, "wave").status == "fail"


def test_similarity_warns_when_close_to_existing_and_passes_when_far(tmp_path: Path) -> None:
    """New gesture close to an existing centroid warns and names closest gesture."""
    csv_path = _make_dataset(tmp_path)

    # Close to 'fist' (center 4.0 vs 4.1 -> distance ~0.79 << 50% of median pairwise ~31.7)
    rec_close = GestureRecorder(csv_path=csv_path, session_id="s_close")
    rec_close.save_batch("grab", np.ones((30, FEATURE_DIM), dtype=np.float32) * 4.05)
    df_close = load_dataset(csv_path)
    sim_warn = check_gesture_similarity(df_close, "grab")
    assert sim_warn.status == "warn"
    assert sim_warn.details["closest_gesture"] == "fist"
    assert "fist" in sim_warn.summary

    # Distinct gesture far from all existing centers (center 12.0)
    rec_far = GestureRecorder(csv_path=csv_path, session_id="s_far")
    rec_far.save_batch("peace", np.ones((30, FEATURE_DIM), dtype=np.float32) * 12.0)
    df_far = load_dataset(csv_path)
    sim_pass = check_gesture_similarity(df_far, "peace")
    assert sim_pass.status == "pass"


def test_post_train_confusion_reads_reports_and_cm(tmp_path: Path) -> None:
    """Post-train confusion check reports recall and most confused class."""
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    model_path = tmp_path / "best_model.joblib"
    joblib.dump({"model_name": "SVM"}, model_path)

    (results_dir / "classification_reports.json").write_text(
        json.dumps({
            "SVM": {
                "open_palm": {"recall": 0.95},
                "grab": {"recall": 0.60},
                "fist": {"recall": 0.90},
            }
        }),
        encoding="utf-8",
    )
    (results_dir / "confusion_matrices.json").write_text(
        json.dumps({
            "SVM": {
                "labels": ["fist", "grab", "open_palm"],
                "matrix": [
                    [18, 2, 0],
                    [7, 12, 1],
                    [0, 1, 19],
                ],
            }
        }),
        encoding="utf-8",
    )

    res_fail = check_post_train_confusion("grab", results_dir=results_dir, model_path=model_path)
    assert res_fail.status == "fail"
    assert res_fail.details["most_confused_with"] == "fist"
    assert "fist" in res_fail.summary

    res_pass = check_post_train_confusion("open_palm", results_dir=results_dir, model_path=model_path)
    assert res_pass.status == "pass"


def test_evaluate_gesture_quality_combined_report(tmp_path: Path) -> None:
    """evaluate_gesture_quality returns all 3 checks and aggregate overall_status."""
    csv_path = _make_dataset(tmp_path)
    report = evaluate_gesture_quality(
        "fist",
        csv_path=csv_path,
        results_dir=tmp_path / "results",
        model_path=tmp_path / "missing.joblib",
    )
    assert report.samples_check.status == "pass"
    assert report.similarity_check.status == "pass"
    assert report.confusion_check.status == "warn"
    assert report.overall_status == "warn"
