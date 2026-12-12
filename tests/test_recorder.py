"""
Unit tests for GestureRecorder, CSV schema validation, summaries, and label deletion.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.features import FEATURE_DIM
from src.recorder import (
    CSV_COLUMNS,
    GestureRecorder,
    delete_gesture_samples,
    load_dataset,
    load_dataset_if_exists,
    summarize_dataset,
    validate_label,
)


def test_validate_label_rules() -> None:
    """Labels must reject empty strings or spaces and normalize to lowercase."""
    assert validate_label(" Open_Palm ") == "open_palm"
    assert validate_label("slide2") == "slide2"

    with pytest.raises(ValueError, match="empty"):
        validate_label("   ")
    with pytest.raises(ValueError, match="spaces"):
        validate_label("open palm")
    with pytest.raises(ValueError, match="spaces"):
        validate_label("bad-label!")


def test_save_sample_and_batch_schema(tmp_path: Path) -> None:
    """Saved CSV must match exact schema (label, session_id, f0..f62)."""
    csv_path = tmp_path / "gestures.csv"
    rec1 = GestureRecorder(csv_path=csv_path, session_id="sess_1")
    rec1.save_sample("open_palm", np.ones(FEATURE_DIM, dtype=np.float32))

    rec2 = GestureRecorder(csv_path=csv_path, session_id="sess_2")
    added = rec2.save_batch(
        "fist",
        [np.zeros(FEATURE_DIM, dtype=np.float32) for _ in range(5)],
    )
    assert added == 5

    df = load_dataset(csv_path)
    assert tuple(df.columns) == CSV_COLUMNS
    assert len(df) == 6
    assert set(df["session_id"].unique()) == {"sess_1", "sess_2"}


def test_save_sample_rejects_wrong_dim_or_nan(tmp_path: Path) -> None:
    """Wrong feature length or NaN values must raise ValueError."""
    rec = GestureRecorder(csv_path=tmp_path / "gestures.csv")
    with pytest.raises(ValueError, match="length 63"):
        rec.save_sample("fist", np.zeros(10, dtype=np.float32))

    bad = np.zeros(FEATURE_DIM, dtype=np.float32)
    bad[5] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        rec.save_sample("fist", bad)


def test_load_dataset_validation_errors(tmp_path: Path) -> None:
    """Missing file or missing columns must raise clear errors."""
    missing = tmp_path / "missing.csv"
    assert load_dataset_if_exists(missing) is None
    with pytest.raises(FileNotFoundError, match="Record gestures"):
        load_dataset(missing)

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("label,session_id,f0\nfist,s1,0.1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        load_dataset(bad_csv)


def test_summarize_and_delete_gesture_samples(tmp_path: Path) -> None:
    """Dataset summary should report counts, sessions, status, and support deleting labels."""
    csv_path = tmp_path / "gestures.csv"
    for s in ("s1", "s2", "s3"):
        rec = GestureRecorder(csv_path=csv_path, session_id=s)
        rec.save_batch("open_palm", [np.ones(FEATURE_DIM, dtype=np.float32)] * 40)
    rec_low = GestureRecorder(csv_path=csv_path, session_id="s4")
    rec_low.save_batch("fist", [np.zeros(FEATURE_DIM, dtype=np.float32)] * 20)

    df = load_dataset(csv_path)
    summaries = {item.label: item for item in summarize_dataset(df)}
    assert summaries["open_palm"].sample_count == 120
    assert summaries["open_palm"].session_count == 3
    assert summaries["open_palm"].status == "ready"
    assert summaries["fist"].status == "needs_data"

    removed = delete_gesture_samples("fist", csv_path=csv_path)
    assert removed == 20
    df_after = load_dataset(csv_path)
    assert "fist" not in set(df_after["label"].unique())
