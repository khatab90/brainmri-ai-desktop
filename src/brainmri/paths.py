"""Filesystem locations: bundled read-only resources and the per-user data directory."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from brainmri import APP_ID


def resources_dir() -> Path:
    """Read-only resources, both from source checkouts and from PyInstaller bundles."""
    override = os.environ.get("BRAINMRI_RESOURCES_DIR")
    if override:
        return Path(override)
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)) / "brainmri" / "resources"
    return Path(__file__).resolve().parent / "resources"


def models_dir() -> Path:
    override = os.environ.get("BRAINMRI_MODELS_DIR")
    return Path(override) if override else resources_dir() / "models"


def evaluation_dir() -> Path:
    return resources_dir() / "evaluation"


def user_data_dir() -> Path:
    """Writable per-user directory (history database, saved analyses, logs)."""
    override = os.environ.get("BRAINMRI_DATA_DIR")
    if override:
        base = Path(override)
    elif sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / APP_ID
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support" / APP_ID
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / APP_ID.lower()
    base.mkdir(parents=True, exist_ok=True)
    return base


def licenses_dir() -> Path | None:
    """Folder with the licence texts: ``licenses`` next to the packaged executable, or the source checkout root."""
    if getattr(sys, "frozen", False):
        folder = Path(sys.executable).parent / "licenses"
    else:
        folder = Path(__file__).resolve().parents[2]
    return folder if (folder / "LICENSE").is_file() else None
