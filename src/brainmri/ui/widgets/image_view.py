"""Image display that scales with its container (aspect ratio kept, HiDPI-sharp), plus numpy conversion."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPixmap
from PySide6.QtWidgets import QSizePolicy, QWidget

from brainmri.ui.theme import Color, Radius


def to_qimage(arr: np.ndarray) -> QImage:
    """Copy a uint8 grayscale (H, W) or RGB (H, W, 3) array into a QImage."""
    a = np.ascontiguousarray(arr, dtype=np.uint8)
    if a.ndim == 2:
        h, w = a.shape
        return QImage(a.data, w, h, w, QImage.Format.Format_Grayscale8).copy()
    h, w, _ = a.shape
    return QImage(a.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


class ImageView(QWidget):
    """Draws an image centred on a dark canvas, scaled with ``KeepAspectRatio`` to the widget size.

    ``fill=True`` makes the view take whatever space its layout gives it (both directions), asking only for
    ``min_height``; otherwise its height follows its width within [min_height, max_height].
    """

    def __init__(self, placeholder: str = "No image", *, min_height: int = 200, max_height: int = 640,
                 fill: bool = False, parent: QWidget | None = None):
        super().__init__(parent)
        self._image: QImage | None = None
        self._cache: QPixmap | None = None
        self._placeholder = placeholder
        self._min_h, self._max_h = min_height, max_height
        self._fill = fill
        if fill:
            sp = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        else:
            sp = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
            sp.setHeightForWidth(True)
        self.setSizePolicy(sp)
        self.setMinimumWidth(160)

    def set_image(self, image: QImage | np.ndarray | None, placeholder: str | None = None) -> None:
        if isinstance(image, np.ndarray):
            image = to_qimage(image)
        self._image = image if image is not None and not image.isNull() else None
        if placeholder is not None:
            self._placeholder = placeholder
        self._cache = None
        self.setAccessibleDescription(
            f"Image {self._image.width()} x {self._image.height()} pixels" if self._image else self._placeholder)
        self.updateGeometry()
        self.update()

    def image(self) -> QImage | None:
        return self._image

    def _aspect(self) -> float:
        if self._image is None or self._image.width() == 0:
            return 1.0
        return self._image.height() / self._image.width()

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return not self._fill

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        if self._fill:
            return -1
        return int(max(self._min_h, min(self._max_h, width * self._aspect())))

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(360, self._min_h if self._fill else self.heightForWidth(360))

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(160, self._min_h)

    def resizeEvent(self, event) -> None:  # noqa: N802
        self._cache = None
        super().resizeEvent(event)

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        frame = QRectF(self.rect())
        clip = QPainterPath()
        clip.addRoundedRect(frame, Radius.M, Radius.M)
        p.fillPath(clip, QColor(Color.IMAGE_BG))
        p.setClipPath(clip)
        if self._image is None:
            p.setPen(QColor(Color.IMAGE_TEXT))
            p.drawText(frame, int(Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap), self._placeholder)
            p.end()
            return
        dpr = self.devicePixelRatioF()
        if self._cache is None:
            target = QSize(self.width(), self.height()) * dpr
            self._cache = QPixmap.fromImage(self._image.scaled(target, Qt.AspectRatioMode.KeepAspectRatio,
                                                               Qt.TransformationMode.SmoothTransformation))
            self._cache.setDevicePixelRatio(dpr)
        size = self._cache.deviceIndependentSize()
        x = (self.width() - size.width()) / 2
        y = (self.height() - size.height()) / 2
        p.drawPixmap(QRectF(x, y, size.width(), size.height()), self._cache, QRectF(self._cache.rect()))
        p.end()
