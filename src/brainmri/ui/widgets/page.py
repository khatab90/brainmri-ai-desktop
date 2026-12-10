"""Page scaffold: a fixed header bar above a body that fits the window.

The body is laid out to fill the space below the header; long content scrolls inside its own panels
(:class:`~brainmri.ui.widgets.basic.ScrollPanel`, tables, tabs). The body sits in a fallback scroll area
that only scrolls when the window is smaller than the page's minimum size, so nothing is ever clipped.
"""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QScrollArea, QScrollBar, QVBoxLayout, QWidget

from brainmri.ui.theme import CONTENT_MAX_WIDTH, Space
from brainmri.ui.widgets.basic import label


class FitLayout(QVBoxLayout):
    """Vertical layout that sizes its scroll area by minimum heights, not preferred heights.

    A box layout with word-wrapped labels reports height-for-width, and ``QScrollArea`` then sizes the
    content by the *preferred* heights of every item, which makes pages taller than the window. This layout
    hides height-for-width from the scroll area and reports the minimum height at the current width instead.
    """

    def hasHeightForWidth(self) -> bool:  # noqa: N802 - Qt override
        return False

    def minimumSize(self) -> QSize:  # noqa: N802
        # Summed here from the items: QBoxLayout's own minimumHeightForWidth() relies on heightForWidth(), which
        # returns early (leaving its cache unset) because hasHeightForWidth() is overridden above.
        base = super().minimumSize()
        parent = self.parentWidget()
        if parent is None:
            return base
        m = self.contentsMargins()
        width = max(base.width(), parent.width()) - m.left() - m.right()
        total, visible = 0, 0
        for i in range(self.count()):
            item = self.itemAt(i)
            if item.isEmpty():
                continue
            visible += 1
            total += item.minimumHeightForWidth(width) if item.hasHeightForWidth() else item.minimumSize().height()
        total += max(0, visible - 1) * self.spacing() + m.top() + m.bottom()
        return QSize(base.width(), max(base.height(), total))


class Page(QWidget):
    """Base class of every page. Subclasses add widgets to ``self.body`` (give the main area a stretch)."""

    navigate = Signal(str)
    key = ""

    def __init__(self, title: str, subtitle: str = "", parent: QWidget | None = None):
        super().__init__(parent)
        self.setProperty("page", True)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.header_bar = QFrame()
        self.header_bar.setObjectName("PageHeader")
        self._header = QHBoxLayout(self.header_bar)
        self._header.setContentsMargins(Space.XXL, Space.L, Space.XXL, Space.L)
        self._header.setSpacing(Space.L)
        titles = QVBoxLayout()
        titles.setSpacing(2)
        self.title_label = label(title, "h1")
        titles.addWidget(self.title_label)
        self.subtitle_label = label(subtitle, "subtitle")
        self.subtitle_label.setVisible(bool(subtitle))
        titles.addWidget(self.subtitle_label)
        self._header.addLayout(titles, 1)
        self.header_actions = QHBoxLayout()
        self.header_actions.setSpacing(Space.S)
        self._header.addLayout(self.header_actions)
        root.addWidget(self.header_bar)

        self.scroll_area = QScrollArea()
        self.scroll_area.setProperty("pagescroll", True)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        container = QWidget()
        container.setObjectName("PageBody")
        self._outer = FitLayout(container)
        self._outer.setContentsMargins(Space.XXL, Space.XL, Space.XXL, Space.XL)
        self._outer.setSpacing(0)
        self.body = QVBoxLayout()
        self.body.setSpacing(Space.L)
        self._outer.addLayout(self.body, 1)
        self.scroll_area.setWidget(container)
        root.addWidget(self.scroll_area, 1)

    def resizeEvent(self, event) -> None:  # noqa: N802
        """Cap the readable width on very large windows by growing the side margins (header and body)."""
        super().resizeEvent(event)
        side = max(Space.XXL, (self.width() - CONTENT_MAX_WIDTH) // 2)
        for lay in (self._outer, self._header):
            m = lay.contentsMargins()
            if m.left() != side:
                lay.setContentsMargins(side, m.top(), side, m.bottom())

    # -- layout checks (used by tests and the smoke run) -------------------------------------------
    def horizontalScrollBar(self) -> QScrollBar:  # noqa: N802 - mirrors QScrollArea
        return self.scroll_area.horizontalScrollBar()

    def content_overflows(self) -> bool:
        """True if the content would need more width than the viewport offers (would be clipped)."""
        w, vp = self.scroll_area.widget(), self.scroll_area.viewport()
        return w.minimumSizeHint().width() > vp.width() or w.width() > vp.width()

    def page_scrolls(self) -> bool:
        """True if the whole page body needs its fallback scroll bar (the window is smaller than the page)."""
        return self.scroll_area.verticalScrollBar().maximum() > 0

    def on_shown(self) -> None:
        """Called when the page becomes the current page (refresh hooks)."""
