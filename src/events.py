"""
Event logging module for MudraForge.
Appends recognized gestures and executed/dry-run actions to results/events.csv.
"""
from __future__ import annotations

import csv
import logging
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.settings import PROJECT_ROOT

logger = logging.getLogger(__name__)

DEFAULT_EVENTS_PATH: Path = PROJECT_ROOT / "results" / "events.csv"
EVENT_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "gesture",
    "confidence",
    "action",
    "armed",
    "dry_run",
)


@dataclass(frozen=True)
class EventRecord:
    """Single logged recognition/action event."""

    timestamp: str
    gesture: str
    confidence: float
    action: str
    armed: bool
    dry_run: bool


def log_event(
    gesture: str,
    confidence: float,
    action: str,
    armed: bool,
    dry_run: bool,
    events_path: Optional[Path] = None,
) -> EventRecord:
    """Append one gesture/action event row to results/events.csv."""
    target = Path(events_path) if events_path is not None else DEFAULT_EVENTS_PATH
    target.parent.mkdir(parents=True, exist_ok=True)

    record = EventRecord(
        timestamp=datetime.now().isoformat(timespec="seconds"),
        gesture=str(gesture),
        confidence=round(float(confidence), 4),
        action=str(action),
        armed=bool(armed),
        dry_run=bool(dry_run),
    )

    write_header = not target.exists() or target.stat().st_size == 0
    with target.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(EVENT_COLUMNS)
        writer.writerow([
            record.timestamp,
            record.gesture,
            f"{record.confidence:.4f}",
            record.action,
            str(record.armed),
            str(record.dry_run),
        ])
    return record


def read_recent_events(
    limit: int = 20,
    events_path: Optional[Path] = None,
) -> List[EventRecord]:
    """Read up to `limit` most recent events (newest first) from results/events.csv."""
    target = Path(events_path) if events_path is not None else DEFAULT_EVENTS_PATH
    if not target.exists() or target.stat().st_size == 0:
        return []

    try:
        df = pd.read_csv(target)
    except Exception as exc:
        logger.warning("Could not read events from %s: %s", target, exc)
        return []

    if df.empty:
        return []

    tail = df.tail(max(1, limit)).iloc[::-1]
    records: List[EventRecord] = []
    for _, row in tail.iterrows():
        armed_val = str(row.get("armed", "False")).strip().lower() == "true"
        dry_val = str(row.get("dry_run", "True")).strip().lower() == "true"
        records.append(
            EventRecord(
                timestamp=str(row.get("timestamp", "")),
                gesture=str(row.get("gesture", "")),
                confidence=float(row.get("confidence", 0.0)),
                action=str(row.get("action", "")),
                armed=armed_val,
                dry_run=dry_val,
            )
        )
    return records


def compute_usage_analytics(events_path: Optional[Path] = None) -> Dict[str, Any]:
    """Compute usage statistics from results/events.csv without inventing metrics."""
    target = Path(events_path) if events_path is not None else DEFAULT_EVENTS_PATH
    if not target.exists() or target.stat().st_size == 0:
        return {
            "total_events": 0,
            "live_events": 0,
            "dry_run_events": 0,
            "mean_confidence": None,
            "top_gestures": {},
            "top_actions": {},
        }

    try:
        df = pd.read_csv(target)
    except Exception as exc:
        logger.warning("Could not parse analytics from %s: %s", target, exc)
        return {
            "total_events": 0,
            "live_events": 0,
            "dry_run_events": 0,
            "mean_confidence": None,
            "top_gestures": {},
            "top_actions": {},
        }

    if df.empty:
        return {
            "total_events": 0,
            "live_events": 0,
            "dry_run_events": 0,
            "mean_confidence": None,
            "top_gestures": {},
            "top_actions": {},
        }

    dry_flags = df["dry_run"].astype(str).str.strip().str.lower() == "true"
    dry_count = int(dry_flags.sum())
    live_count = int(len(df) - dry_count)

    confs = pd.to_numeric(df["confidence"], errors="coerce").dropna()
    mean_conf = float(confs.mean()) if not confs.empty else None

    ignored_gestures = {"hotkey_a", "no_hand"}
    gesture_counts = Counter(
        g for g in df["gesture"].astype(str) if g not in ignored_gestures
    )

    ignored_action_prefixes = ("ignored_disarmed:",)
    ignored_actions = {"arm", "disarm", "auto_disarm", "unmapped"}
    action_counts = Counter(
        a
        for a in df["action"].astype(str)
        if a not in ignored_actions and not a.startswith(ignored_action_prefixes)
    )

    return {
        "total_events": int(len(df)),
        "live_events": live_count,
        "dry_run_events": dry_count,
        "mean_confidence": mean_conf,
        "top_gestures": dict(gesture_counts.most_common(10)),
        "top_actions": dict(action_counts.most_common(10)),
    }
