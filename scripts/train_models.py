"""
CLI script to train and compare all candidate gesture classifiers or roll back a model.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.recorder import DEFAULT_DATASET_PATH
from src.trainer import (
    DEFAULT_ARCHIVE_DIR,
    DEFAULT_MODEL_PATH,
    DEFAULT_MODELS_DIR,
    DEFAULT_RESULTS_DIR,
    rollback_model,
    train_and_compare,
)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Train and compare MudraForge gesture classifiers."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help=f"Input dataset CSV path (default: {DEFAULT_DATASET_PATH}).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help=f"Output models directory (default: {DEFAULT_MODELS_DIR}).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help=f"Output results directory (default: {DEFAULT_RESULTS_DIR}).",
    )
    parser.add_argument(
        "--rollback",
        action="store_true",
        help="Restore the most recent archived model instead of training.",
    )
    args = parser.parse_args()

    if args.rollback:
        restored = rollback_model(
            model_path=args.models_dir / "best_model.joblib",
            archive_dir=args.models_dir / "archive",
        )
        print(f"Rolled back active model to: {restored}")
        return

    summary = train_and_compare(
        csv_path=args.csv,
        models_dir=args.models_dir,
        results_dir=args.results_dir,
    )

    if summary.warning:
        print(f"\nWARNING: {summary.warning}")

    print("\nModel Comparison:")
    print(f"{'Model':<20} {'CV F1 (mean±std)':>18} {'Test Acc':>10} {'Test F1':>10} {'Inf ms':>9}  Best")
    print("-" * 78)
    for res in summary.results:
        cv_str = f"{res.cv_macro_f1_mean:.3f}±{res.cv_macro_f1_std:.3f}"
        best_flag = "<-- BEST" if res.is_best else ""
        print(
            f"{res.model_name:<20} {cv_str:>18} {res.holdout_accuracy:>10.3f} "
            f"{res.holdout_macro_f1:>10.3f} {res.inference_ms_per_sample:>9.4f}  {best_flag}"
        )

    print(f"\nBest model saved to: {summary.model_path}")
    print(f"Comparison CSV saved to: {summary.comparison_csv_path}")
    if summary.archived_previous_path:
        print(f"Previous model archived to: {summary.archived_previous_path}")


if __name__ == "__main__":
    main()
