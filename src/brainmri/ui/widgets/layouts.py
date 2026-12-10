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


class ResponsiveGridLayout(_ItemListLayout):
    """Equal-width columns; as many as fit with ``min_column_width`` (1..``max_columns``).

    Items of one row share the row's height (the tallest item's height for the column width).
    """

    def __init__(self, parent: QWidget | None = None, *, min_column_width: int = 320, max_columns: int = 3,
                 spacing: int = 24):
        super().__init__(parent)
        self._min_col = min_column_width
        self._max_cols = max_columns
        self._gap = spacing

    def expandingDirections(self) -> Qt.Orientation:  # noqa: N802
        return Qt.Orientation.Horizontal

    def columns_for(self, width: int) -> int:
        n = len(self._visible())
        fit = (width + self._gap) // (self._min_col + self._gap)
        return max(1, min(self._max_cols, fit, max(n, 1)))

    def sizeHint(self) -> QSize:  # noqa: N802
        n = max(1, min(self._max_cols, len(self._visible())))
        w = n * self._min_col + (n - 1) * self._gap
        m = self.contentsMargins()
        return QSize(w + m.left() + m.right(), self.heightForWidth(w + m.left() + m.right()))

    def minimumSize(self) -> QSize:  # noqa: N802
        widest = max((it.minimumSize().width() for it in self._visible()), default=0)
        w = max(self._min_col, widest)
        m = self.contentsMargins()
        return QSize(w + m.left() + m.right(), 0)

    @staticmethod
    def _height(item: QLayoutItem, width: int) -> int:
        h = item.heightForWidth(width) if item.hasHeightForWidth() else item.sizeHint().height()
        return max(item.minimumSize().height(), min(h, item.maximumSize().height()))

    def _arrange(self, rect: QRect, apply: bool) -> int:
        inner, m = self._inner(rect)
        items = self._visible()
        if not items:
            return m.top() + m.bottom()
        cols = self.columns_for(inner.width())
        col_w = (inner.width() - self._gap * (cols - 1)) / cols
        y = inner.y()
        for start in range(0, len(items), cols):
            row = items[start:start + cols]
            h = max(self._height(it, int(col_w)) for it in row)
            if apply:
                for j, it in enumerate(row):
                    x0 = inner.x() + round(j * (col_w + self._gap))
                    x1 = inner.x() + round(j * (col_w + self._gap) + col_w)
                    it.setGeometry(QRect(x0, y, x1 - x0, h))
            y += h + self._gap
        return y - self._gap - rect.y() + m.bottom()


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
