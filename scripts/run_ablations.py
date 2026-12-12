"""
Optional ablation study script for MudraForge.
Compares full normalized training vs removing neutral class or feature scaling on gestures.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.recorder import DEFAULT_DATASET_PATH, FEATURE_COLUMNS, load_dataset
from src.trainer import DEFAULT_RESULTS_DIR, _split_train_test


def run_ablations(
    csv_path: Path = DEFAULT_DATASET_PATH,
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> List[Dict[str, object]]:
    """Run controlled ablations on gestures.csv without overwriting best_model.joblib."""
    df = load_dataset(csv_path)
    X = df[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy(dtype=str)
    groups = df["session_id"].to_numpy(dtype=str)

    results: List[Dict[str, object]] = []

    # 1. Full pipeline (StandardScaler + RandomForest, all classes)
    tr, te, strat, _ = _split_train_test(X, y, groups)
    full_pipe = Pipeline([("scaler", StandardScaler()), ("clf", RandomForestClassifier(200, random_state=42))])
    full_pipe.fit(X[tr], y[tr])
    preds = full_pipe.predict(X[te])
    results.append({
        "variant": "full_pipeline",
        "split_strategy": strat,
        "holdout_accuracy": float(accuracy_score(y[te], preds)),
        "holdout_macro_f1": float(f1_score(y[te], preds, average="macro", zero_division=0)),
    })

    # 2. Without StandardScaler
    raw_clf = RandomForestClassifier(200, random_state=42)
    raw_clf.fit(X[tr], y[tr])
    preds_ns = raw_clf.predict(X[te])
    results.append({
        "variant": "no_standard_scaler",
        "split_strategy": strat,
        "holdout_accuracy": float(accuracy_score(y[te], preds_ns)),
        "holdout_macro_f1": float(f1_score(y[te], preds_ns, average="macro", zero_division=0)),
    })

    # 3. Without 'neutral' class (if present and >=2 classes remain)
    no_neutral_df = df[df["label"] != "neutral"]
    if len(no_neutral_df) > 0 and no_neutral_df["label"].nunique() >= 2:
        X2 = no_neutral_df[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float32)
        y2 = no_neutral_df["label"].to_numpy(dtype=str)
        g2 = no_neutral_df["session_id"].to_numpy(dtype=str)
        tr2, te2, strat2, _ = _split_train_test(X2, y2, g2)
        p2 = Pipeline([("scaler", StandardScaler()), ("clf", RandomForestClassifier(200, random_state=42))])
        p2.fit(X2[tr2], y2[tr2])
        preds2 = p2.predict(X2[te2])
        results.append({
            "variant": "no_neutral_class",
            "split_strategy": strat2,
            "holdout_accuracy": float(accuracy_score(y2[te2], preds2)),
            "holdout_macro_f1": float(f1_score(y2[te2], preds2, average="macro", zero_division=0)),
        })

    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "ablations.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(results).to_csv(results_dir / "ablations.csv", index=False)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MudraForge Ablation Comparisons")
    parser.add_argument("--csv", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args()
    rows = run_ablations(args.csv, args.results_dir)
    for row in rows:
        print(f"{row['variant']:<20} acc={row['holdout_accuracy']:.3f} macro_f1={row['holdout_macro_f1']:.3f}")


if __name__ == "__main__":
    main()
