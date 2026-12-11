"""Reflowing layouts: a responsive grid (column count follows the available width) and a flow layout.

Both report height-for-width, so a page inside a ``QScrollArea`` (widget resizable, horizontal
scrollbar off) grows vertically instead of ever needing horizontal scrolling.
"""
from __future__ import annotations

from PySide6.QtCore import QMargins, QPoint, QRect, QSize, Qt
from PySide6.QtWidgets import QLayout, QLayoutItem, QWidget


class _ItemListLayout(QLayout):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._items: list[QLayoutItem] = []
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item: QLayoutItem) -> None:  # noqa: N802 - Qt override
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int) -> QLayoutItem | None:  # noqa: N802
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int) -> QLayoutItem | None:  # noqa: N802
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        return self._arrange(QRect(0, 0, width, 0), apply=False)

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802
        super().setGeometry(rect)
        self._arrange(rect, apply=True)

    def _visible(self) -> list[QLayoutItem]:
        return [it for it in self._items if not it.isEmpty()]

    def _inner(self, rect: QRect) -> tuple[QRect, QMargins]:
        m = self.contentsMargins()
        return rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom()), m

    def _arrange(self, rect: QRect, apply: bool) -> int:
        raise NotImplementedError


class FlowLayout(_ItemListLayout):
    """Left-to-right flow that wraps onto new lines (toolbars, chips, action rows)."""

    def __init__(self, parent: QWidget | None = None, *, h_spacing: int = 8, v_spacing: int = 8,
                 align_right: bool = False):
        super().__init__(parent)
        self._h = h_spacing
        self._v = v_spacing
        self._right = align_right

    def expandingDirections(self) -> Qt.Orientation:  # noqa: N802
        return Qt.Orientation(0)

    def sizeHint(self) -> QSize:  # noqa: N802
        items = self._visible()
        w = sum(it.sizeHint().width() for it in items) + self._h * max(0, len(items) - 1)
        h = max((it.sizeHint().height() for it in items), default=0)
        m = self.contentsMargins()
        return QSize(w + m.left() + m.right(), h + m.top() + m.bottom())

    def minimumSize(self) -> QSize:  # noqa: N802
        size = QSize()
        for it in self._visible():
            size = size.expandedTo(it.minimumSize())
        m = self.contentsMargins()
        return size + QSize(m.left() + m.right(), m.top() + m.bottom())

    def _arrange(self, rect: QRect, apply: bool) -> int:
        inner, m = self._inner(rect)
        lines: list[list[tuple[QLayoutItem, QSize]]] = [[]]
        x = 0
        for it in self._visible():
            hint = it.sizeHint().boundedTo(QSize(inner.width(), 10_000)).expandedTo(it.minimumSize())
            if lines[-1] and x + hint.width() > inner.width():
                lines.append([])
                x = 0
            lines[-1].append((it, hint))
            x += hint.width() + self._h
        if not lines[0]:
            return m.top() + m.bottom()
        y = inner.y()
        for line in lines:
            if not line:
                continue
            line_h = max(h.height() for _, h in line)
            used = sum(h.width() for _, h in line) + self._h * (len(line) - 1)
            x = inner.x() + (inner.width() - used if self._right else 0)
            for it, hint in line:
                if apply:
                    it.setGeometry(QRect(QPoint(x, y + (line_h - hint.height()) // 2), hint))
                x += hint.width() + self._h
            y += line_h + self._v
        return y - self._v - rect.y() + m.bottom()
