"""
Unit tests for Phase 6 evaluation and ablation scripts (offline/synthetic, no webcam).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.evaluate_latency import compute_latency_summary, run_latency_benchmark
from scripts.false_trigger_test import run_false_trigger_test, summarize_false_triggers
from scripts.live_accuracy_test import save_live_accuracy_results, summarize_live_trials
from scripts.run_ablations import run_ablations
from src.features import FEATURE_DIM
from src.recorder import GestureRecorder


def _save_dummy_model(model_path: Path) -> None:
    X = np.vstack([
        np.zeros((10, FEATURE_DIM), dtype=np.float32),
        np.ones((10, FEATURE_DIM), dtype=np.float32) * 3.0,
    ])
    y = np.array(["open_palm"] * 10 + ["point"] * 10)
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=3))])
    pipe.fit(X, y)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipe,
            "labels": ["open_palm", "point"],
            "feature_dim": FEATURE_DIM,
            "model_name": "KNN",
            "trained_at": "2026-12-13T00:00:00",
            "metrics": {"holdout_accuracy": 1.0},
        },
        model_path,
    )


def test_live_accuracy_summary_and_export(tmp_path: Path) -> None:
    """summarize_live_trials and save_live_accuracy_results export expected schema."""
    rows = [
        {"expected": "point", "trial": 1, "predicted": "point", "confidence": 0.9, "correct": True},
        {"expected": "point", "trial": 2, "predicted": "peace", "confidence": 0.7, "correct": False},
        {"expected": "peace", "trial": 1, "predicted": "peace", "confidence": 0.95, "correct": True},
    ]
    summary = summarize_live_trials(rows, model_name="RandomForest")
    assert summary["total_trials"] == 3
    assert summary["correct_trials"] == 2
    assert np.isclose(summary["overall_accuracy"], 2.0 / 3.0)
    assert summary["per_gesture"]["point"]["accuracy"] == 0.5

    out = save_live_accuracy_results(summary, rows, results_dir=tmp_path)
    assert out.is_file()
    assert (tmp_path / "live_accuracy.csv").is_file()


def test_latency_summary_and_synthetic_benchmark(tmp_path: Path) -> None:
    """Latency benchmark runs offline in synthetic mode and exports latency.json & .csv."""
    summary = compute_latency_summary(
        {
            "camera_read": [1.0, 2.0, 3.0, 4.0],
            "hand_tracking": [10.0, 12.0, 14.0, 16.0],
        },
        mode="synthetic",
    )
    assert summary["frames"] == 4
    assert summary["total_mean_ms"] > 0
    assert summary["total_p95_ms"] >= summary["total_mean_ms"]
    assert summary["fps"] > 0

    model_path = tmp_path / "models" / "best_model.joblib"
    _save_dummy_model(model_path)
    res_dir = tmp_path / "results"
    code = run_latency_benchmark(
        frames=10,
        synthetic=True,
        model_path=model_path,
        results_dir=res_dir,
    )
    assert code == 0
    data = json.loads((res_dir / "latency.json").read_text(encoding="utf-8"))
    assert data["frames"] == 10
    assert "hand_tracking" in data["stages_ms"]


def test_false_trigger_summary_and_synthetic_run(tmp_path: Path) -> None:
    """False trigger test runs offline in synthetic mode and logs 0 triggers for empty frames."""
    summary = summarize_false_triggers(
        triggered_events=[{"elapsed_s": 10.0, "gesture": "fist", "action": "play_pause"}],
        duration_seconds=30.0,
        frames_processed=300,
    )
    assert summary["false_triggers"] == 1
    assert np.isclose(summary["false_triggers_per_min"], 2.0)

    model_path = tmp_path / "models" / "best_model.joblib"
    _save_dummy_model(model_path)
    res_dir = tmp_path / "results"
    code = run_false_trigger_test(
        duration_seconds=10.0,
        synthetic=True,
        model_path=model_path,
        results_dir=res_dir,
    )
    assert code == 0
    data = json.loads((res_dir / "false_triggers.json").read_text(encoding="utf-8"))
    assert data["false_triggers"] == 0


def test_run_ablations_exports_variants(tmp_path: Path) -> None:
    """Ablation script evaluates full, no_standard_scaler, and no_neutral_class variants."""
    csv_path = tmp_path / "gestures.csv"
    rng = np.random.default_rng(11)
    for sid in ("s1", "s2", "s3", "s4"):
        rec = GestureRecorder(csv_path=csv_path, session_id=sid)
        rec.save_batch("open_palm", rng.normal(0.0, 0.2, size=(15, FEATURE_DIM)).astype(np.float32))
        rec.save_batch("point", 3.0 + rng.normal(0.0, 0.2, size=(15, FEATURE_DIM)).astype(np.float32))
        rec.save_batch("neutral", -3.0 + rng.normal(0.0, 0.2, size=(15, FEATURE_DIM)).astype(np.float32))

    res_dir = tmp_path / "results"
    rows = run_ablations(csv_path=csv_path, results_dir=res_dir)
    variants = {r["variant"] for r in rows}
    assert variants == {"full_pipeline", "no_standard_scaler", "no_neutral_class"}
    assert (res_dir / "ablations.json").is_file()
    assert (res_dir / "ablations.csv").is_file()
