"""
Per-user profile folder management for MudraForge.
Isolates each user's dataset, models, configs, and results under users/<username>/.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from src.actions import default_mapping_data, save_mapping_config
from src.settings import PROJECT_ROOT, Settings, save_settings

USERS_ROOT: Path = PROJECT_ROOT / "users"
ACTIVE_USER_FILE: Path = PROJECT_ROOT / "config" / "active_user.json"
DEFAULT_USER_NAME: str = "default"
_USER_PATTERN = re.compile(r"^[a-zA-Z0-9_-]+$")


@dataclass(frozen=True)
class UserPaths:
    """Resolved workspace paths for the active user profile."""

    username: str
    root: Path
    dataset_path: Path
    models_dir: Path
    model_path: Path
    archive_dir: Path
    results_dir: Path
    events_path: Path
    mapping_path: Path
    settings_path: Path
    screenshots_dir: Path


def validate_username(username: str) -> str:
    """Validate and normalize a user profile folder name."""
    cleaned = username.strip().lower()
    if not cleaned:
        raise ValueError("Username cannot be empty.")
    if not _USER_PATTERN.match(cleaned):
        raise ValueError(
            f"Invalid username '{username}'. Use letters, numbers, underscores, or hyphens only."
        )
    return cleaned


def get_active_user() -> str:
    """Return the currently selected user profile name ('default' if unset)."""
    if not ACTIVE_USER_FILE.exists():
        return DEFAULT_USER_NAME
    try:
        data = json.loads(ACTIVE_USER_FILE.read_text(encoding="utf-8"))
        name = str(data.get("active_user", DEFAULT_USER_NAME)).strip().lower()
        return name or DEFAULT_USER_NAME
    except Exception:
        return DEFAULT_USER_NAME


def list_users() -> List[str]:
    """List available user profiles, always starting with 'default'."""
    users = [DEFAULT_USER_NAME]
    if USERS_ROOT.exists():
        extra = sorted(
            p.name for p in USERS_ROOT.iterdir()
            if p.is_dir() and p.name != DEFAULT_USER_NAME
        )
        users.extend(extra)
    return users


def get_user_paths(username: Optional[str] = None) -> UserPaths:
    """Resolve all data/model/config/results paths for `username` (or active user)."""
    user = validate_username(username) if username is not None else get_active_user()
    if user == DEFAULT_USER_NAME:
        base = PROJECT_ROOT
    else:
        base = USERS_ROOT / user

    return UserPaths(
        username=user,
        root=base,
        dataset_path=base / "data" / "gestures.csv",
        models_dir=base / "models",
        model_path=base / "models" / "best_model.joblib",
        archive_dir=base / "models" / "archive",
        results_dir=base / "results",
        events_path=base / "results" / "events.csv",
        mapping_path=base / "config" / "mapping.json",
        settings_path=base / "config" / "settings.json",
        screenshots_dir=base / "screenshots",
    )


def create_user_profile(username: str) -> UserPaths:
    """Create a dedicated folder structure and default configs for `username`."""
    cleaned = validate_username(username)
    paths = get_user_paths(cleaned)
    if cleaned == DEFAULT_USER_NAME:
        return paths

    for folder in (
        paths.dataset_path.parent,
        paths.archive_dir,
        paths.results_dir,
        paths.mapping_path.parent,
        paths.screenshots_dir,
    ):
        folder.mkdir(parents=True, exist_ok=True)

    if not paths.mapping_path.exists():
        save_mapping_config(default_mapping_data(), paths.mapping_path)
    if not paths.settings_path.exists():
        save_settings(Settings(), paths.settings_path)
    return paths


def set_active_user(username: str) -> UserPaths:
    """Switch the active user profile, creating its folder if needed."""
    cleaned = validate_username(username)
    paths = create_user_profile(cleaned)
    ACTIVE_USER_FILE.parent.mkdir(parents=True, exist_ok=True)
    ACTIVE_USER_FILE.write_text(
        json.dumps({"active_user": cleaned}, indent=2) + "\n",
        encoding="utf-8",
    )
    return paths
