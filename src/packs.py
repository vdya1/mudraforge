"""
Gesture pack export and import module.
Packages selected gestures (63-D CSV samples + action mappings) as portable .zip archives.
"""
from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from src.actions import (
    DEFAULT_MAPPING_PATH,
    load_mapping_config,
    save_mapping_config,
)
from src.recorder import (
    CSV_COLUMNS,
    DEFAULT_DATASET_PATH,
    GestureRecorder,
    load_dataset,
    validate_label,
)


@dataclass(frozen=True)
class PackImportResult:
    """Summary returned after importing a gesture pack .zip."""

    imported_samples: int
    imported_gestures: List[str]
    updated_mappings: List[str]


def export_gesture_pack(
    gestures: Optional[Sequence[str]] = None,
    *,
    pack_name: str = "mudraforge_pack",
    csv_path: Optional[Path] = None,
    mapping_path: Optional[Path] = None,
) -> bytes:
    """
    Export selected (or all) gestures and their action mappings into an in-memory .zip archive.
    """
    src_csv = Path(csv_path) if csv_path is not None else DEFAULT_DATASET_PATH
    src_map = Path(mapping_path) if mapping_path is not None else DEFAULT_MAPPING_PATH

    df = load_dataset(src_csv)
    if gestures:
        chosen = {validate_label(g) for g in gestures}
        df = df[df["label"].isin(chosen)]
        if df.empty:
            raise ValueError(f"None of the requested gestures ({sorted(chosen)}) exist in {src_csv}.")

    labels_included = sorted(df["label"].unique().tolist())
    mapping_cfg = load_mapping_config(src_map)
    default_map = mapping_cfg.get("profiles", {}).get("default", {}).get("mapping", {})
    pres_map = mapping_cfg.get("profiles", {}).get("presentation", {}).get("mapping", {})

    mapping_snippet = {
        "default": {g: default_map[g] for g in labels_included if g in default_map},
        "presentation": {g: pres_map[g] for g in labels_included if g in pres_map},
    }
    manifest: Dict[str, Any] = {
        "pack_name": pack_name,
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "gestures": labels_included,
        "sample_count": int(len(df)),
        "schema_version": 1,
    }

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, indent=2) + "\n")
        zf.writestr("mapping_snippet.json", json.dumps(mapping_snippet, indent=2) + "\n")
        zf.writestr("gestures.csv", df.to_csv(index=False))
    return buf.getvalue()


def import_gesture_pack(
    zip_bytes: bytes,
    *,
    csv_path: Optional[Path] = None,
    mapping_path: Optional[Path] = None,
) -> PackImportResult:
    """
    Validate and merge a .zip gesture pack into the active dataset and mapping.json.
    """
    dst_csv = Path(csv_path) if csv_path is not None else DEFAULT_DATASET_PATH
    dst_map = Path(mapping_path) if mapping_path is not None else DEFAULT_MAPPING_PATH

    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = set(zf.namelist())
        if "gestures.csv" not in names:
            raise ValueError("Invalid gesture pack: missing 'gestures.csv'.")

        pack_df = pd.read_csv(io.BytesIO(zf.read("gestures.csv")))
        missing = [col for col in CSV_COLUMNS if col not in pack_df.columns]
        if missing:
            raise ValueError(f"Invalid pack CSV: missing columns {missing[:5]}.")
        if pack_df.empty:
            raise ValueError("Gesture pack contains 0 samples.")

        snippet: Dict[str, Dict[str, str]] = {}
        if "mapping_snippet.json" in names:
            raw_snip = json.loads(zf.read("mapping_snippet.json").decode("utf-8"))
            if isinstance(raw_snip, dict):
                snippet = raw_snip

    imported_gestures: List[str] = []
    total_imported = 0

    for (raw_label, raw_sid), group in pack_df.groupby(["label", "session_id"]):
        clean_label = validate_label(str(raw_label))
        sid = f"pack_{str(raw_sid).strip()}"
        vecs = group[list(CSV_COLUMNS[2:])].to_numpy(dtype="float32")
        recorder = GestureRecorder(csv_path=dst_csv, session_id=sid)
        added = recorder.save_batch(clean_label, vecs, session_id=sid)
        total_imported += added
        if clean_label not in imported_gestures:
            imported_gestures.append(clean_label)

    updated_mappings: List[str] = []
    if snippet:
        cfg = load_mapping_config(dst_map)
        for prof_name in ("default", "presentation"):
            prof_map = cfg.setdefault("profiles", {}).setdefault(prof_name, {}).setdefault("mapping", {})
            for g, act in snippet.get(prof_name, {}).items():
                clean_g = validate_label(str(g))
                if clean_g not in prof_map:
                    prof_map[clean_g] = str(act)
                    if clean_g not in updated_mappings:
                        updated_mappings.append(clean_g)
        save_mapping_config(cfg, dst_map)

    return PackImportResult(
        imported_samples=total_imported,
        imported_gestures=sorted(imported_gestures),
        updated_mappings=sorted(updated_mappings),
    )
