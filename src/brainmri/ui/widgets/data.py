"""Data display widgets: key/value grid, label table, probability bars and a colour legend."""
from __future__ import annotations

from collections.abc import Sequence

import matplotlib
from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QLinearGradient, QPainter, QPainterPath
from PySide6.QtWidgets import QGridLayout, QSizePolicy, QWidget

from brainmri.ui.theme import Color, FontSize, Space
from brainmri.ui.widgets.basic import clear_layout, label


class InfoGrid(QWidget):
    """Two-column key/value list; values word-wrap and can be selected."""

    def __init__(self, rows: Sequence[tuple[str, str]] = (), *, key_width: int = 0, parent: QWidget | None = None):
        super().__init__(parent)
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(Space.L)
        self._grid.setVerticalSpacing(Space.S)
        self._grid.setColumnStretch(1, 1)
        if key_width:
            self._grid.setColumnMinimumWidth(0, key_width)
        self.set_rows(rows)

    def set_rows(self, rows: Sequence[tuple[str, str]]) -> None:
        clear_layout(self._grid)
        for r, (key, value) in enumerate(rows):
            k = label(key, "key")
            k.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
            v = label(value, "value", selectable=True)
            self._grid.addWidget(k, r, 0, Qt.AlignmentFlag.AlignTop)
            self._grid.addWidget(v, r, 1)


class DataTable(QWidget):
    """Read-only table built from word-wrapping labels: grows with its content, never scrolls sideways."""

    def __init__(self, headers: Sequence[str], *, stretch: Sequence[int] | None = None,
                 numeric_from: int = 1, tooltips: dict[int, str] | None = None, wrap_cells: bool = True,
                 parent: QWidget | None = None):
        """``wrap_cells=False`` keeps each data cell on one line (for short values); headers always wrap."""
        super().__init__(parent)
        self._wrap_cells = wrap_cells
        self._headers = list(headers)
        self._tooltips = dict(tooltips or {})
        self._numeric_from = numeric_from
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setSpacing(0)
        for c, s in enumerate(stretch or [2] + [1] * (len(headers) - 1)):
            self._grid.setColumnStretch(c, s)
        self.set_rows([])

    def set_rows(self, rows: Sequence[Sequence[str]], strong_rows: Sequence[int] = ()) -> None:
        clear_layout(self._grid)
        for c, h in enumerate(self._headers):
            cell = label(h, "body")
            cell.setProperty("cell", "th")
            if c in self._tooltips:
                cell.setToolTip(self._tooltips[c])
            if c >= self._numeric_from:
                cell.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self._grid.addWidget(cell, 0, c)
        for r, row in enumerate(rows, start=1):
            for c, text in enumerate(row):
                cell = label(str(text), "body", selectable=True)
                cell.setWordWrap(self._wrap_cells)
                cell.setProperty("cell", "td")
                cell.setProperty("alt", r % 2 == 0)
                cell.setProperty("strong", (r - 1) in strong_rows)
                if c >= self._numeric_from:
                    cell.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                else:
                    cell.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
                self._grid.addWidget(cell, r, c)

    def cell_text(self, row: int, col: int) -> str:
        """Text of a data cell (row 0 = first data row); used by tests."""
        item = self._grid.itemAtPosition(row + 1, col)
        return item.widget().text() if item and item.widget() else ""


class ProbabilityBars(QWidget):
    """Horizontal bars for class probabilities; the highlighted (predicted) row uses the primary colour."""

    ROW_H = 30

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._rows: list[tuple[str, float]] = []
        self._highlight = -1
        sp = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setSizePolicy(sp)

    def set_values(self, rows: Sequence[tuple[str, float]], highlight: int) -> None:
        self._rows = [(n, float(v)) for n, v in rows]
        self._highlight = highlight
        self.setFixedHeight(max(1, len(self._rows)) * self.ROW_H)
        self.setAccessibleDescription("; ".join(f"{n}: {v:.1%}" for n, v in self._rows))
        self.update()

    def values(self) -> list[tuple[str, float]]:
        return list(self._rows)

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(420, max(1, len(self._rows)) * self.ROW_H)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(220, max(1, len(self._rows)) * self.ROW_H)

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        font = QFont(self.font())
        font.setPixelSize(FontSize.BODY)
        bold = QFont(font)
        bold.setWeight(QFont.Weight.DemiBold)
        fmb = QFontMetrics(bold)
        name_w = max((fmb.horizontalAdvance(n) for n, _ in self._rows), default=0) + Space.M
        val_w = fmb.horizontalAdvance("100.0%") + Space.S
        track_x = name_w
        track_w = max(10.0, self.width() - name_w - val_w)
        for i, (name, value) in enumerate(self._rows):
            y = i * self.ROW_H
            hi = i == self._highlight
            p.setFont(bold if hi else font)
            p.setPen(QColor(Color.TEXT if hi else Color.TEXT_SECONDARY))
            left = int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
            p.drawText(QRectF(0, y, name_w, self.ROW_H), left, name)
            bar = QRectF(track_x, y + self.ROW_H / 2 - 5, track_w, 10)
            path = QPainterPath()
            path.addRoundedRect(bar, 5, 5)
            p.fillPath(path, QColor(Color.TRACK))
            if value > 0:
                fill = QRectF(bar.x(), bar.y(), max(bar.height(), bar.width() * min(value, 1.0)), bar.height())
                fp = QPainterPath()
                fp.addRoundedRect(fill, 5, 5)
                p.fillPath(fp, QColor(Color.PRIMARY if hi else Color.NEUTRAL_BAR))
            p.drawText(QRectF(track_x + track_w, y, val_w, self.ROW_H),
                       int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight), f"{value:.1%}")
        p.end()


class ColorLegend(QWidget):
    """Horizontal gradient of a matplotlib colormap with low/high labels."""

    def __init__(self, cmap: str, low: str = "Low", high: str = "High", parent: QWidget | None = None):
        super().__init__(parent)
        self._cmap = matplotlib.colormaps[cmap]
        self._low, self._high = low, high
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(40)
        self.setMinimumWidth(160)
        self.setAccessibleDescription(f"Colour scale from {low} (blue) to {high} (red)")

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(320, 40)

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        bar = QRectF(0, 2, self.width(), 14)
        grad = QLinearGradient(bar.topLeft(), bar.topRight())
        for i in range(11):
            r, g, b, _ = self._cmap(i / 10)
            grad.setColorAt(i / 10, QColor.fromRgbF(r, g, b))
        path = QPainterPath()
        path.addRoundedRect(bar, 4, 4)
        p.fillPath(path, grad)
        font = QFont(self.font())
        font.setPixelSize(FontSize.CAPTION)
        p.setFont(font)
        p.setPen(QColor(Color.TEXT_MUTED))
        text_rect = QRectF(0, 20, self.width(), 18)
        p.drawText(text_rect, int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), self._low)
        p.drawText(text_rect, int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter), self._high)
        p.end()
