"""
Subprocess lifecycle helper for launching and stopping app.py from Streamlit.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import List, Optional

import streamlit as st

from src.settings import PROJECT_ROOT

_STATE_KEY = "mudraforge_live_process"
_META_KEY = "mudraforge_live_meta"


def build_app_command(
    *,
    live: bool = False,
    presentation: bool = False,
    camera_index: int = 0,
    profile: Optional[str] = None,
    username: Optional[str] = None,
) -> List[str]:
    """Build the command-line list to invoke app.py using the active Python interpreter."""
    cmd: List[str] = [sys.executable, str(PROJECT_ROOT / "app.py")]
    cmd.append("--live" if live else "--dry-run")
    if presentation:
        cmd.append("--presentation")
    elif profile:
        cmd.extend(["--profile", profile])
    if username and username != "default":
        cmd.extend(["--user", username])
    cmd.extend(["--camera", str(int(camera_index))])
    return cmd


def get_running_process() -> Optional[subprocess.Popen]:
    """Return the active Popen handle if still running, clearing finished handles."""
    proc: Optional[subprocess.Popen] = st.session_state.get(_STATE_KEY)
    if proc is None:
        return None
    if proc.poll() is not None:
        st.session_state[_STATE_KEY] = None
        st.session_state[_META_KEY] = None
        return None
    return proc


def get_process_meta() -> dict:
    """Return metadata for the currently running live process."""
    return dict(st.session_state.get(_META_KEY) or {})


def start_live_process(
    *,
    live: bool = False,
    presentation: bool = False,
    camera_index: int = 0,
    profile: Optional[str] = None,
    username: Optional[str] = None,
) -> subprocess.Popen:
    """Stop any stale process and launch app.py as a background subprocess."""
    stop_live_process()
    cmd = build_app_command(
        live=live,
        presentation=presentation,
        camera_index=camera_index,
        profile=profile,
        username=username,
    )
    proc = subprocess.Popen(cmd, cwd=str(PROJECT_ROOT))
    st.session_state[_STATE_KEY] = proc
    st.session_state[_META_KEY] = {
        "pid": proc.pid,
        "live": live,
        "presentation": presentation,
        "camera": camera_index,
    }
    return proc


def stop_live_process() -> bool:
    """Terminate the running app.py subprocess if active. Returns True if stopped."""
    proc = get_running_process()
    if proc is None:
        return False
    proc.terminate()
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        proc.kill()
    st.session_state[_STATE_KEY] = None
    st.session_state[_META_KEY] = None
    return True
