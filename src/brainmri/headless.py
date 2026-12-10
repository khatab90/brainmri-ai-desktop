"""Qt platform for runs without a user-visible window (self-test, automated tests).

Qt's ``offscreen`` platform finds no fonts on Windows, so PDF reports would contain no text and every text
metric would be wrong. On Windows the native ``windows`` platform is used instead (a QGuiApplication without
shown windows displays nothing); elsewhere ``offscreen``. Must be applied before Qt is imported.
"""
from __future__ import annotations

import os
import sys

HEADLESS_PLATFORM = "windows" if sys.platform == "win32" else "offscreen"


def use_headless_platform() -> None:
    """Select :data:`HEADLESS_PLATFORM` unless ``QT_QPA_PLATFORM`` is already set."""
    os.environ.setdefault("QT_QPA_PLATFORM", HEADLESS_PLATFORM)
