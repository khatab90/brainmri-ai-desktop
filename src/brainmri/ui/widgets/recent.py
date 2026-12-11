"""Compact list of recent saved analyses (thumbnail, result, file name, time) that never scrolls.

The list shows as many rows as fit in its height; the remaining analyses are one click away in History.
"""
from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from brainmri.core.labels import display_name
from brainmri.storage.history import HistoryRecord
from brainmri.ui.format import local_time, pct
from brainmri.ui.theme import CLASS_COLORS, Space
from brainmri.ui.widgets.basic import ElidedLabel, clear_layout

THUMB = 40


def class_dot(class_name: str, size: int = 10) -> QFrame:
    dot = QFrame()
    dot.setFixedSize(size, size)
    dot.setStyleSheet(f"background: {CLASS_COLORS[class_name]}; border-radius: {size // 2}px; border: none;")
    return dot


class RecentRow(QFrame):
    """One saved analysis: thumbnail, result and confidence, file name, time. Click to open."""

    clicked = Signal(int)

    def __init__(self, rec: HistoryRecord, thumb, parent: QWidget | None = None):
        super().__init__(parent)
        self.record_id = rec.id
        self.setProperty("row", True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(f"Open analysis #{rec.id}")
        self.setAccessibleName(f"Analysis {rec.id}: {display_name(rec.predicted_class)}")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(Space.S, Space.S, Space.M, Space.S)
        lay.setSpacing(Space.M)
        pic = QLabel()
        pic.setProperty("role", "thumb")
        pic.setFixedSize(THUMB, THUMB)
        pic.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if thumb is not None:
            pic.setPixmap(thumb)
        else:
            pic.setText("—")
            pic.setToolTip("The stored image of this analysis is missing")
        lay.addWidget(pic)
        text = QVBoxLayout()
        text.setSpacing(2)
        top = QHBoxLayout()
        top.setSpacing(Space.S)
        top.addWidget(class_dot(rec.predicted_class))
        top.addWidget(ElidedLabel(f"{display_name(rec.predicted_class)} · {pct(rec.confidence)}", "body"), 1)
        text.addLayout(top)
        text.addWidget(ElidedLabel(f"{local_time(rec.created_at)} · {rec.image_name}", "muted"))
        lay.addLayout(text, 1)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit(self.record_id)
        super().mouseReleaseEvent(event)


class RecentList(QWidget):
    """Rows of recent analyses; rows that do not fit the available height are hidden instead of scrolling."""

    opened = Signal(int)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._lay.setSpacing(Space.S)
        self._lay.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.rows: list[RecentRow] = []

    def set_records(self, records: Sequence[tuple[HistoryRecord, object]]) -> None:
        clear_layout(self._lay)
        self.rows = []
        for rec, thumb in records:
            row = RecentRow(rec, thumb)
            row.clicked.connect(self.opened)
            self._lay.addWidget(row)
            self.rows.append(row)
        self._fit()

    def visible_count(self) -> int:
        return sum(not r.isHidden() for r in self.rows)

    def _row_height(self) -> int:
        return self.rows[0].sizeHint().height() if self.rows else 0

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(160, self._row_height())

    def sizeHint(self) -> QSize:  # noqa: N802
        h = self._row_height()
        n = len(self.rows)
        return QSize(320, n * h + max(0, n - 1) * self._lay.spacing())

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._fit()

    def _fit(self) -> None:
        h, gap = self._row_height(), self._lay.spacing()
        fits = max(1, (self.height() + gap) // (h + gap)) if h else 0
        for i, row in enumerate(self.rows):
            row.setVisible(i < fits)
