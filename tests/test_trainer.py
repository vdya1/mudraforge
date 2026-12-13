"""
Unit tests for model training, session-aware splitting, comparison artifacts, and rollback.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.features import FEATURE_DIM
from src.recorder import GestureRecorder
from src.trainer import list_archived_models, rollback_model, train_and_compare


def _populate_synthetic_dataset(
    csv_path: Path,
    sessions: tuple[str, ...],
    samples_per_class_per_session: int = 20,
) -> None:
    """Write separable 3-class synthetic feature vectors across given sessions."""
    rng = np.random.default_rng(123)
    centers = {
        "open_palm": 0.0,
        "fist": 3.0,
        "neutral": -3.0,
    }
    for sid in sessions:
        rec = GestureRecorder(csv_path=csv_path, session_id=sid)
        for label, offset in centers.items():
            vecs = offset + rng.normal(
                0.0, 0.25, size=(samples_per_class_per_session, FEATURE_DIM)
            ).astype(np.float32)
            rec.save_batch(label, vecs)


def test_train_and_compare_with_session_groups(tmp_path: Path) -> None:
    """With >=3 multi-class sessions, GroupShuffleSplit & GroupKFold run without warning."""
    csv_path = tmp_path / "data" / "gestures.csv"
    models_dir = tmp_path / "models"
    results_dir = tmp_path / "results"
    _populate_synthetic_dataset(csv_path, sessions=("s1", "s2", "s3", "s4"))

    summary = train_and_compare(csv_path=csv_path, models_dir=models_dir, results_dir=results_dir)

    assert summary.warning is None
    assert len(summary.results) == 4
    assert {r.model_name for r in summary.results} == {
        "KNN",
        "RandomForest",
        "SVM",
        "LogisticRegression",
    }
    assert all(r.split_strategy == "group_session" for r in summary.results)
    assert sum(1 for r in summary.results if r.is_best) == 1

    # Check exported comparison CSV, confusion matrices, and reports
    comp_df = pd.read_csv(results_dir / "model_comparison.csv")
    assert len(comp_df) == 4
    for name in ("knn", "randomforest", "svm", "logisticregression"):
        assert (results_dir / f"confusion_matrix_{name}.png").is_file()
        assert (results_dir / f"classification_report_{name}.txt").is_file()

    reports = json.loads((results_dir / "classification_reports.json").read_text(encoding="utf-8"))
    assert "RandomForest" in reports

    # Check saved model artifact schema
    artifact = joblib.load(models_dir / "best_model.joblib")
    assert artifact["feature_dim"] == 63
    assert artifact["model_name"] == summary.best_model_name
    assert set(artifact["labels"]) == {"open_palm", "fist", "neutral"}
    assert "pipeline" in artifact and "trained_at" in artifact and "metrics" in artifact
    assert artifact["metrics"]["cv_macro_f1_mean"] >= 0.9


def test_fewer_than_three_sessions_triggers_optimistic_warning(tmp_path: Path) -> None:
    """With <3 sessions, training falls back to stratified split and warns user."""
    csv_path = tmp_path / "data" / "gestures.csv"
    _populate_synthetic_dataset(csv_path, sessions=("s1", "s2"))

    summary = train_and_compare(
        csv_path=csv_path,
        models_dir=tmp_path / "models",
        results_dir=tmp_path / "results",
    )

    assert summary.warning is not None
    assert "optimistic" in summary.warning.lower()
    assert all(r.split_strategy == "stratified_fallback" for r in summary.results)


def test_archive_and_rollback(tmp_path: Path) -> None:
    """Retraining archives the previous best_model.joblib and rollback restores it."""
    csv_path = tmp_path / "data" / "gestures.csv"
    models_dir = tmp_path / "models"
    results_dir = tmp_path / "results"
    _populate_synthetic_dataset(csv_path, sessions=("s1", "s2", "s3", "s4"))

    first = train_and_compare(csv_path=csv_path, models_dir=models_dir, results_dir=results_dir)
    assert first.archived_previous_path is None
    first_timestamp = joblib.load(models_dir / "best_model.joblib")["trained_at"]

    # Add a 4th gesture class so the second model differs clearly from the first
    rng = np.random.default_rng(99)
    rec = GestureRecorder(csv_path=csv_path, session_id="s5")
    rec.save_batch("point", 6.0 + rng.normal(0.0, 0.25, size=(40, FEATURE_DIM)).astype(np.float32))

    second = train_and_compare(csv_path=csv_path, models_dir=models_dir, results_dir=results_dir)
    assert second.archived_previous_path is not None
    assert second.archived_previous_path.is_file()
    assert "point" in joblib.load(models_dir / "best_model.joblib")["labels"]

    archives = list_archived_models(models_dir / "archive")
    assert len(archives) == 1

    rollback_model(model_path=models_dir / "best_model.joblib", archive_dir=models_dir / "archive")
    restored = joblib.load(models_dir / "best_model.joblib")
    assert restored["trained_at"] == first_timestamp
    assert "point" not in restored["labels"]


def test_single_class_dataset_raises_clear_error(tmp_path: Path) -> None:
    """Training on fewer than 2 classes must fail with actionable guidance."""
    csv_path = tmp_path / "gestures.csv"
    rec = GestureRecorder(csv_path=csv_path, session_id="s1")
    rec.save_batch("open_palm", np.ones((20, FEATURE_DIM), dtype=np.float32))

    with pytest.raises(ValueError, match="at least 2 distinct gesture classes"):
        train_and_compare(
            csv_path=csv_path,
            models_dir=tmp_path / "models",
            results_dir=tmp_path / "results",
        )


def test_single_label_per_session_group_cv_is_accurate(tmp_path: Path) -> None:
    """When each session_id holds only one gesture, StratifiedGroupKFold keeps CV balanced."""
    csv_path = tmp_path / "data" / "gestures.csv"
    rng = np.random.default_rng(77)

    for idx in range(4):
        rec_l = GestureRecorder(csv_path=csv_path, session_id=f"left_s{idx}")
        rec_l.save_batch(
            "swipe_left",
            -3.0 + rng.normal(0.0, 0.25, size=(25, FEATURE_DIM)).astype(np.float32),
        )
        rec_r = GestureRecorder(csv_path=csv_path, session_id=f"right_s{idx}")
        rec_r.save_batch(
            "swipe_right",
            3.0 + rng.normal(0.0, 0.25, size=(25, FEATURE_DIM)).astype(np.float32),
        )

    summary = train_and_compare(
        csv_path=csv_path,
        models_dir=tmp_path / "models",
        results_dir=tmp_path / "results",
    )

    assert summary.warning is None
    assert all(r.split_strategy == "group_session" for r in summary.results)
    best = next(r for r in summary.results if r.is_best)
    assert best.cv_macro_f1_mean >= 0.9
    assert best.holdout_accuracy >= 0.9
