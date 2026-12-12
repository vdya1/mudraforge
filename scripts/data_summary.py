"""
CLI script to inspect data/gestures.csv counts, sessions, and dataset readiness.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.recorder import (
    DEFAULT_DATASET_PATH,
    DEFAULT_GESTURES,
    load_dataset_if_exists,
    summarize_dataset,
)


def print_summary(csv_path: Path) -> int:
    """Print dataset statistics and return 0 on success or 1 if empty/missing."""
    df = load_dataset_if_exists(csv_path)
    if df is None:
        print(f"No valid dataset found at {csv_path}.")
        print("Next step: Record gestures with 'python scripts/record_gestures.py --all-defaults --sessions 3'.")
        return 1

    summaries = summarize_dataset(df)
    total_samples = len(df)
    total_sessions = df["session_id"].nunique()
    labels_present = {s.label for s in summaries}

    print(f"Dataset: {csv_path}")
    print(f"Total samples: {total_samples} | Unique sessions: {total_sessions} | Classes: {len(summaries)}\n")
    print(f"{'Gesture':<18} {'Samples':>8} {'Sessions':>9}  Status")
    print("-" * 52)
    for item in summaries:
        print(f"{item.label:<18} {item.sample_count:>8} {item.session_count:>9}  {item.status}")

    if "neutral" not in labels_present:
        print("\nWARNING: 'neutral' class is missing! Record relaxed/in-between poses as 'neutral' to avoid false triggers.")

    missing_defaults = [g for g in DEFAULT_GESTURES if g not in labels_present]
    if missing_defaults:
        print(f"Missing default gestures: {', '.join(missing_defaults)}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize MudraForge gesture dataset.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help=f"Dataset CSV path (default: {DEFAULT_DATASET_PATH}).",
    )
    args = parser.parse_args()
    raise SystemExit(print_summary(args.csv))


if __name__ == "__main__":
    main()
