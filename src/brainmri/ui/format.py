"""Formatting helpers for numbers, times, sizes and hashes shown in the UI."""
from __future__ import annotations

import datetime as dt


def pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def num(value: float | None, digits: int = 4) -> str:
    return "undefined" if value is None else f"{value:.{digits}f}"


def ci(bounds) -> str:
    """'[lo, hi]' for a saved bootstrap interval, or an em dash when absent."""
    if not bounds or len(bounds) != 2:
        return "—"
    return f"{bounds[0]:.4f} – {bounds[1]:.4f}"


def local_time(iso: str, seconds: bool = False) -> str:
    try:
        t = dt.datetime.fromisoformat(iso)
    except ValueError:
        return iso
    if t.tzinfo is None:
        t = t.replace(tzinfo=dt.UTC)
    return t.astimezone().strftime("%Y-%m-%d %H:%M:%S" if seconds else "%Y-%m-%d %H:%M")


def human_bytes(n: int) -> str:
    size = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def short_hash(digest: str, n: int = 12) -> str:
    return digest[:n] + "…" if len(digest) > n else digest


def grouped_hash(digest: str, group: int = 16) -> str:
    """Split a long hex digest into space-separated groups so it can wrap."""
    return " ".join(digest[i:i + group] for i in range(0, len(digest), group))
