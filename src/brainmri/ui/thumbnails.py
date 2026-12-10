"""Thumbnails of saved analyses, made from the stored 256x256 model-input PNG (never the original file).

The original image is only referenced by path and may have been moved or deleted; the stored input image
belongs to the analysis, so a thumbnail can always be shown while the analysis exists.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap

from brainmri.core.visualization import read_png_gray
from brainmri.storage.history import HistoryRecord, HistoryStore
from brainmri.ui.widgets.image_view import to_qimage


@lru_cache(maxsize=256)
def _thumbnail(path: str, mtime_ns: int, size: int, dpr: float) -> QPixmap | None:
    try:
        gray = read_png_gray(Path(path).read_bytes())     # PNG decoder only, as when reopening the analysis
    except (OSError, ValueError, Image.DecompressionBombError):
        return None
    side = round(size * dpr)
    pix = QPixmap.fromImage(to_qimage(gray).scaled(side, side, Qt.AspectRatioMode.KeepAspectRatio,
                                                   Qt.TransformationMode.SmoothTransformation))
    pix.setDevicePixelRatio(dpr)
    return pix


def record_thumbnail(history: HistoryStore, record: HistoryRecord, size: int, dpr: float = 1.0) -> QPixmap | None:
    """A square-bounded thumbnail of the analysed image, or None if the stored file is missing or unreadable."""
    path = history.input_image_path(record)
    if path is None:
        return None
    try:
        mtime = path.stat().st_mtime_ns
    except OSError:
        return None
    return _thumbnail(str(path), mtime, size, max(1.0, dpr))


def stored_input(history: HistoryStore, record: HistoryRecord) -> np.ndarray | None:
    """The stored 256x256 grayscale model input of a saved analysis, or None if it is missing or unreadable."""
    path = history.input_image_path(record)
    if path is None:
        return None
    try:
        return read_png_gray(path.read_bytes())
    except (OSError, ValueError, Image.DecompressionBombError):
        return None


def original_available(record: HistoryRecord) -> bool:
    """True if the original image file still exists at the saved location (its content is not re-checked)."""
    if not record.image_path:
        return False
    try:
        return Path(record.image_path).is_file()
    except OSError:
        return False
