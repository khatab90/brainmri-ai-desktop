"""Page scaffold: vertical scroll area (never horizontal) with a header and a width-capped, centred body."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QScrollArea, QVBoxLayout, QWidget

from brainmri.ui.theme import CONTENT_MAX_WIDTH, Space
from brainmri.ui.widgets.basic import SectionHeader, label


class Page(QScrollArea):
    """Base class of every page. Subclasses add widgets to ``self.body`` and call ``finish()``."""

    navigate = Signal(str)
    key = ""

    def __init__(self, title: str, subtitle: str = "", parent: QWidget | None = None):
        super().__init__(parent)
        self.setProperty("page", True)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        container = QWidget()
        container.setObjectName("PageBody")
        self._outer = QVBoxLayout(container)
        self._outer.setContentsMargins(Space.XXL, Space.XL, Space.XXL, Space.XXL)
        self._outer.setSpacing(Space.XL)

        header = QHBoxLayout()
        header.setSpacing(Space.L)
        titles = QVBoxLayout()
        titles.setSpacing(Space.XS)
        self.title_label = label(title, "h1")
        titles.addWidget(self.title_label)
        self.subtitle_label = label(subtitle, "subtitle")
        self.subtitle_label.setVisible(bool(subtitle))
        titles.addWidget(self.subtitle_label)
        header.addLayout(titles, 1)
        self.header_actions = QHBoxLayout()
        self.header_actions.setSpacing(Space.S)
        header.addLayout(self.header_actions)
        self._outer.addLayout(header)

        self.body = QVBoxLayout()
        self.body.setSpacing(Space.XL)
        self._outer.addLayout(self.body)
        self.setWidget(container)

    def section(self, title: str, subtitle: str = "") -> SectionHeader:
        s = SectionHeader(title, subtitle)
        self.body.addWidget(s)
        return s

    def finish(self) -> None:
        self._outer.addStretch(1)

    def resizeEvent(self, event) -> None:  # noqa: N802
        """Cap the readable width on very large windows by growing the side margins."""
        super().resizeEvent(event)
        width = self.viewport().width()
        side = max(Space.XXL, (width - CONTENT_MAX_WIDTH) // 2)
        m = self._outer.contentsMargins()
        if m.left() != side:
            self._outer.setContentsMargins(side, m.top(), side, m.bottom())

    def content_overflows(self) -> bool:
        """True if the content would need more width than the viewport offers (would be clipped)."""
        w = self.widget()
        return w.minimumSizeHint().width() > self.viewport().width() or w.width() > self.viewport().width()

    def on_shown(self) -> None:
        """Called when the page becomes the current page (refresh hooks)."""
