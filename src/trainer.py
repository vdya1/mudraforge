"""
Classifier training, model comparison, evaluation export, and rollback module.
Trains KNN, RandomForest, SVM, and LogisticRegression pipelines with session-aware splitting.
"""
from __future__ import annotations

import json
import logging
import shutil
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    StratifiedGroupKFold,
    StratifiedKFold,
    StratifiedShuffleSplit,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.features import FEATURE_DIM
from src.recorder import DEFAULT_DATASET_PATH, FEATURE_COLUMNS, load_dataset
from src.settings import PROJECT_ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_MODELS_DIR: Path = PROJECT_ROOT / "models"
DEFAULT_ARCHIVE_DIR: Path = DEFAULT_MODELS_DIR / "archive"
DEFAULT_MODEL_PATH: Path = DEFAULT_MODELS_DIR / "best_model.joblib"
DEFAULT_RESULTS_DIR: Path = PROJECT_ROOT / "results"


@dataclass(frozen=True)
class ModelComparisonResult:
    """Evaluation metrics for one candidate classification pipeline."""

    model_name: str
    cv_macro_f1_mean: float
    cv_macro_f1_std: float
    holdout_accuracy: float
    holdout_macro_f1: float
    inference_ms_per_sample: float
    split_strategy: str
    is_best: bool = False


@dataclass(frozen=True)
class TrainingSummary:
    """Full summary returned after training and comparing all candidate models."""

    best_model_name: str
    model_path: Path
    comparison_csv_path: Path
    results: List[ModelComparisonResult]
    labels: List[str]
    warning: Optional[str]
    archived_previous_path: Optional[Path]


def build_candidate_pipelines(random_state: int = 42) -> Dict[str, Pipeline]:
    """Create the four standardized scikit-learn candidate pipelines."""
    return {
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=5, weights="distance")),
        ]),
        "RandomForest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=200, random_state=random_state)),
        ]),
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", probability=True, random_state=random_state)),
        ]),
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
        ]),
    }


def _split_train_test(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, str, Optional[str]]:
    """
    Split dataset by session_id using GroupShuffleSplit when >= 3 sessions support all classes.
    Falls back to StratifiedShuffleSplit with a clear optimistic-results warning otherwise.
    """
    unique_sessions = np.unique(groups)
    unique_classes = set(np.unique(y))

    if len(unique_sessions) >= 3:
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=random_state)
        train_idx, test_idx = next(splitter.split(X, y, groups))
        train_classes = set(np.unique(y[train_idx]))
        test_classes = set(np.unique(y[test_idx]))
        if train_classes == unique_classes and test_classes == unique_classes and len(test_idx) > 0:
            return train_idx, test_idx, "group_session", None

        min_sessions_per_class = min(
            int(np.unique(groups[y == c]).size) for c in unique_classes
        )
        if min_sessions_per_class >= 2:
            sgkf = StratifiedGroupKFold(
                n_splits=min(4, min_sessions_per_class),
                shuffle=True,
                random_state=random_state,
            )
            train_idx, test_idx = next(sgkf.split(X, y, groups))
            if (
                set(np.unique(y[train_idx])) == unique_classes
                and set(np.unique(y[test_idx])) == unique_classes
            ):
                return train_idx, test_idx, "group_session", None

        # Fall back to stratified split if session holdout cannot preserve all classes
        warning_msg = (
            "Session-based GroupShuffleSplit could not keep all gesture classes in training "
            "(record at least 3 independent sessions per gesture). Falling back to stratified split; "
            "results will be optimistic."
        )
    else:
        warning_msg = (
            f"Only {len(unique_sessions)} recording session(s) found (need at least 3). "
            "Falling back to stratified split; results will be optimistic."
        )

    logger.warning(warning_msg)
    strat = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=random_state)
    train_idx, test_idx = next(strat.split(X, y))
    return train_idx, test_idx, "stratified_fallback", warning_msg


def _cross_validate_pipeline(
    model_name: str,
    pipeline: Pipeline,
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    use_group_cv: bool,
) -> Tuple[float, float]:
    """Run StratifiedGroupKFold / GroupKFold (up to 5 folds) or StratifiedKFold fallback."""
    unique_groups = int(np.unique(groups_train).size)
    unique_classes_train = np.unique(y_train)
    min_sessions_per_class = (
        min(int(np.unique(groups_train[y_train == c]).size) for c in unique_classes_train)
        if unique_classes_train.size > 0
        else 0
    )

    if use_group_cv and min_sessions_per_class >= 2:
        n_splits = min(5, min_sessions_per_class)
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
        splits = list(cv.split(X_train, y_train, groups_train))
    elif use_group_cv and unique_groups >= 2:
        n_splits = min(5, unique_groups)
        cv = GroupKFold(n_splits=n_splits)
        splits = list(cv.split(X_train, y_train, groups_train))
    else:
        _, class_counts = np.unique(y_train, return_counts=True)
        min_count = int(np.min(class_counts))
        n_splits = max(2, min(5, min_count))
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        splits = list(cv.split(X_train, y_train))

    scores: List[float] = []
    for fold_train, fold_val in splits:
        if len(np.unique(y_train[fold_train])) < 2:
            continue
        est = build_candidate_pipelines()[model_name]
        est.fit(X_train[fold_train], y_train[fold_train])
        preds = est.predict(X_train[fold_val])
        present_labels = np.unique(y_train[fold_val])
        fold_f1 = float(
            f1_score(
                y_train[fold_val],
                preds,
                labels=present_labels,
                average="macro",
                zero_division=0,
            )
        )
        scores.append(fold_f1)

    if not scores:
        return 0.0, 0.0
    return float(np.mean(scores)), float(np.std(scores))


def _measure_inference_ms(pipeline: Pipeline, X_test: np.ndarray) -> float:
    """Measure average inference latency in milliseconds per sample."""
    n_samples = len(X_test)
    if n_samples == 0:
        return 0.0
    # Warm up once, then average over 5 passes for stable CPU timing
    _ = pipeline.predict(X_test[:1])
    repeats = 5
    start = time.perf_counter()
    for _ in range(repeats):
        _ = pipeline.predict(X_test)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return float(elapsed_ms / (n_samples * repeats))


def _save_confusion_matrix_png(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: List[str],
    model_name: str,
    accuracy: float,
    macro_f1: float,
    output_path: Path,
) -> None:
    """Render and save a Material-blue styled confusion matrix PNG."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 0.9), max(5, len(labels) * 0.8)))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=True,
        ax=ax,
    )
    ax.set_title(
        f"{model_name} Confusion Matrix\nAccuracy: {accuracy:.3f} | Macro-F1: {macro_f1:.3f}",
        fontsize=12,
        pad=12,
    )
    ax.set_xlabel("Predicted Gesture")
    ax.set_ylabel("True Gesture")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def archive_existing_model(
    model_path: Path = DEFAULT_MODEL_PATH,
    archive_dir: Path = DEFAULT_ARCHIVE_DIR,
) -> Optional[Path]:
    """Copy an existing best_model.joblib into models/archive/ with a timestamp."""
    if not model_path.exists():
        return None
    archive_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup_path = archive_dir / f"best_model_{stamp}.joblib"
    shutil.copy2(model_path, backup_path)
    logger.info("Archived previous model to %s.", backup_path)
    return backup_path


def list_archived_models(archive_dir: Path = DEFAULT_ARCHIVE_DIR) -> List[Path]:
    """List archived model backups sorted from newest to oldest."""
    if not archive_dir.exists():
        return []
    return sorted(archive_dir.glob("*.joblib"), reverse=True)


def rollback_model(
    archive_path: Optional[Path] = None,
    model_path: Path = DEFAULT_MODEL_PATH,
    archive_dir: Path = DEFAULT_ARCHIVE_DIR,
) -> Path:
    """
    Restore an archived model backup to models/best_model.joblib.

    If archive_path is None, restores the most recent archive entry.
    """
    archives = list_archived_models(archive_dir)
    if archive_path is None:
        if not archives:
            raise FileNotFoundError(
                f"No archived models found in {archive_dir} to roll back to."
            )
        source = archives[0]
    else:
        source = Path(archive_path)
        if not source.exists():
            raise FileNotFoundError(f"Archive model not found at {source}.")

    model_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, model_path)
    logger.info("Rolled back model from %s to %s.", source, model_path)
    return model_path


def train_and_compare(
    csv_path: Optional[Path] = None,
    models_dir: Optional[Path] = None,
    results_dir: Optional[Path] = None,
) -> TrainingSummary:
    """
    Train KNN, RandomForest, SVM, and LogisticRegression on gestures.csv,
    compare via CV macro-F1, export results, archive old model, and save best_model.joblib.
    """
    dataset_path = Path(csv_path) if csv_path is not None else DEFAULT_DATASET_PATH
    out_models_dir = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
    out_results_dir = Path(results_dir) if results_dir is not None else DEFAULT_RESULTS_DIR
    archive_dir = out_models_dir / "archive"
    best_model_path = out_models_dir / "best_model.joblib"

    df = load_dataset(dataset_path)
    labels = sorted(df["label"].unique().tolist())
    if len(labels) < 2:
        raise ValueError(
            f"Found only {len(labels)} gesture class ({labels}). "
            "Record at least 2 distinct gesture classes before training."
        )

    X = df[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy(dtype=str)
    groups = df["session_id"].to_numpy(dtype=str)

    train_idx, test_idx, split_strategy, warning_msg = _split_train_test(X, y, groups)
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    groups_train = groups[train_idx]
    use_group_cv = split_strategy == "group_session"

    out_results_dir.mkdir(parents=True, exist_ok=True)
    out_models_dir.mkdir(parents=True, exist_ok=True)

    candidates = build_candidate_pipelines()
    raw_results: List[ModelComparisonResult] = []
    reports_json: Dict[str, Any] = {}
    cms_json: Dict[str, Any] = {}

    for model_name, pipeline in candidates.items():
        cv_mean, cv_std = _cross_validate_pipeline(
            model_name, pipeline, X_train, y_train, groups_train, use_group_cv
        )

        # Fit on train split and evaluate on hold-out test split
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        holdout_acc = float(accuracy_score(y_test, y_pred))
        holdout_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        inf_ms = _measure_inference_ms(pipeline, X_test)

        cm_path = out_results_dir / f"confusion_matrix_{model_name.lower()}.png"
        _save_confusion_matrix_png(
            y_test, y_pred, labels, model_name, holdout_acc, holdout_f1, cm_path
        )
        cms_json[model_name] = {
            "labels": labels,
            "matrix": confusion_matrix(y_test, y_pred, labels=labels).tolist(),
        }

        report_text = classification_report(
            y_test, y_pred, labels=labels, zero_division=0
        )
        report_dict = classification_report(
            y_test, y_pred, labels=labels, zero_division=0, output_dict=True
        )
        reports_json[model_name] = report_dict
        (out_results_dir / f"classification_report_{model_name.lower()}.txt").write_text(
            f"Model: {model_name}\nSplit Strategy: {split_strategy}\n\n{report_text}\n",
            encoding="utf-8",
        )

        raw_results.append(
            ModelComparisonResult(
                model_name=model_name,
                cv_macro_f1_mean=cv_mean,
                cv_macro_f1_std=cv_std,
                holdout_accuracy=holdout_acc,
                holdout_macro_f1=holdout_f1,
                inference_ms_per_sample=inf_ms,
                split_strategy=split_strategy,
                is_best=False,
            )
        )

    # Choose best by highest CV macro-F1; tie-break by lower inference latency
    best_entry = min(
        raw_results,
        key=lambda r: (-round(r.cv_macro_f1_mean, 6), r.inference_ms_per_sample),
    )

    final_results = [
        ModelComparisonResult(
            **{**asdict(r), "is_best": r.model_name == best_entry.model_name}
        )
        for r in raw_results
    ]

    comparison_csv_path = out_results_dir / "model_comparison.csv"
    pd.DataFrame([asdict(r) for r in final_results]).to_csv(comparison_csv_path, index=False)
    (out_results_dir / "classification_reports.json").write_text(
        json.dumps(reports_json, indent=2) + "\n", encoding="utf-8"
    )
    (out_results_dir / "confusion_matrices.json").write_text(
        json.dumps(cms_json, indent=2) + "\n", encoding="utf-8"
    )

    # Refit winning pipeline on full dataset for production deployment
    winning_pipeline = build_candidate_pipelines()[best_entry.model_name]
    winning_pipeline.fit(X, y)

    archived_prev = archive_existing_model(best_model_path, archive_dir)
    artifact: Dict[str, Any] = {
        "pipeline": winning_pipeline,
        "labels": labels,
        "feature_dim": FEATURE_DIM,
        "model_name": best_entry.model_name,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "metrics": {
            "cv_macro_f1_mean": best_entry.cv_macro_f1_mean,
            "cv_macro_f1_std": best_entry.cv_macro_f1_std,
            "holdout_accuracy": best_entry.holdout_accuracy,
            "holdout_macro_f1": best_entry.holdout_macro_f1,
            "inference_ms_per_sample": best_entry.inference_ms_per_sample,
            "split_strategy": split_strategy,
            "num_samples": int(len(df)),
            "num_sessions": int(df["session_id"].nunique()),
        },
        "warning": warning_msg,
    }
    joblib.dump(artifact, best_model_path)
    logger.info("Saved best model (%s) to %s.", best_entry.model_name, best_model_path)

    return TrainingSummary(
        best_model_name=best_entry.model_name,
        model_path=best_model_path,
        comparison_csv_path=comparison_csv_path,
        results=final_results,
        labels=labels,
        warning=warning_msg,
        archived_previous_path=archived_prev,
    )


class GestureTrainer:
    """Object-oriented wrapper around train_and_compare and rollback operations."""

    def __init__(
        self,
        models_dir: Optional[Path] = None,
        results_dir: Optional[Path] = None,
    ) -> None:
        self.models_dir = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
        self.results_dir = Path(results_dir) if results_dir is not None else DEFAULT_RESULTS_DIR

    def train_model(self, dataset_path: Optional[Path | str] = None) -> Dict[str, Any]:
        """Train and compare all candidate models on the specified dataset CSV."""
        csv_p = Path(dataset_path) if dataset_path is not None else DEFAULT_DATASET_PATH
        summary = train_and_compare(
            csv_path=csv_p,
            models_dir=self.models_dir,
            results_dir=self.results_dir,
        )
        return {
            "best_model_name": summary.best_model_name,
            "model_path": str(summary.model_path),
            "comparison_csv_path": str(summary.comparison_csv_path),
            "labels": summary.labels,
            "warning": summary.warning,
            "results": [asdict(r) for r in summary.results],
        }
