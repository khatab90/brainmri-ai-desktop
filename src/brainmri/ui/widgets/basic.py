"""Small themed building blocks: labels, cards, pills, KPI tiles, banners, empty states, segmented control,
internal scroll panels, collapsible sections and tabs."""
from __future__ import annotations

from collections.abc import Sequence
from html import escape

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from brainmri.ui import icons
from brainmri.ui.theme import Color, Space


def plain_tooltip(text: str) -> str:
    """Tooltip markup that shows ``text`` literally (Qt would otherwise render markup-like text as HTML)."""
    return f"<p>{escape(text)}</p>" if text else ""


def repolish(w: QWidget) -> None:
    """Re-apply the stylesheet after a dynamic property changed."""
    w.style().unpolish(w)
    w.style().polish(w)
    w.update()


def label(text: str = "", role: str = "body", *, wrap: bool = True, selectable: bool = False,
          rich: bool = False) -> QLabel:
    lbl = QLabel(text)
    lbl.setProperty("role", role)
    lbl.setWordWrap(wrap)
    lbl.setTextFormat(Qt.TextFormat.RichText if rich else Qt.TextFormat.PlainText)
    # Rich labels never open links; untrusted text (file names, error messages) is escaped by the caller.
    lbl.setOpenExternalLinks(False)
    if selectable:
        lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return lbl


def button(text: str, *, variant: str = "", icon_name: str | None = None, large: bool = False,
           tooltip: str = "") -> QPushButton:
    btn = QPushButton(text)
    if variant:
        btn.setProperty("variant", variant)
    if large:
        btn.setProperty("size", "large")
    if icon_name:
        color = "#FFFFFF" if variant == "primary" else (Color.DANGER if variant == "danger" else Color.TEXT_SECONDARY)
        btn.setIcon(icons.icon(icon_name, color))
        btn.setIconSize(QSize(16, 16))
    if tooltip:
        btn.setToolTip(tooltip)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    return btn


def link_button(text: str, tooltip: str = "") -> QPushButton:
    """A text-only button for secondary navigation ("Open Evaluation", "View all")."""
    btn = QPushButton(text)
    btn.setProperty("link", True)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    if tooltip:
        btn.setToolTip(tooltip)
    return btn


def clear_layout(layout: QLayout) -> None:
    """Remove and delete every item (widgets and nested layouts) of a layout."""
    while layout.count():
        item = layout.takeAt(0)
        w = item.widget()
        if w is not None:
            w.hide()
            w.deleteLater()
        elif item.layout() is not None:
            clear_layout(item.layout())


def divider() -> QFrame:
    line = QFrame()
    line.setProperty("role", "divider")
    line.setFixedHeight(1)
    return line


class Card(QFrame):
    """White rounded surface with an optional title row (title, subtitle, trailing widgets)."""

    def __init__(self, title: str | None = None, subtitle: str | None = None, *, padding: int = Space.XL,
                 spacing: int = Space.L, parent: QWidget | None = None):
        super().__init__(parent)
        self.setProperty("card", True)
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(padding, padding, padding, padding)
        self.body.setSpacing(spacing)
        self.title_label: QLabel | None = None
        self.subtitle_label: QLabel | None = None
        self.header: QHBoxLayout | None = None
        if title is not None:
            self.header = QHBoxLayout()
            self.header.setSpacing(Space.M)
            titles = QVBoxLayout()
            titles.setSpacing(2)
            self.title_label = label(title, "card-title")
            titles.addWidget(self.title_label)
            if subtitle is not None:
                self.subtitle_label = label(subtitle, "card-sub")
                self.subtitle_label.setVisible(bool(subtitle))
                titles.addWidget(self.subtitle_label)
            self.header.addLayout(titles, 1)
            self.body.addLayout(self.header)

    def set_subtitle(self, text: str) -> None:
        if self.subtitle_label is not None:
            self.subtitle_label.setText(text)
            self.subtitle_label.setVisible(bool(text))

    def add_header_widget(self, w: QWidget) -> None:
        if self.header is not None:
            self.header.addWidget(w, 0, Qt.AlignmentFlag.AlignTop)


class SectionHeader(QWidget):
    def __init__(self, title: str, subtitle: str = "", parent: QWidget | None = None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, Space.S, 0, 0)
        lay.setSpacing(Space.XS)
        lay.addWidget(label(title, "section"))
        self.subtitle = label(subtitle, "section-sub")
        self.subtitle.setVisible(bool(subtitle))
        lay.addWidget(self.subtitle)


class Pill(QLabel):
    """Rounded status chip; ``kind`` is success / warning / danger / info / neutral."""

    def __init__(self, text: str = "", kind: str = "neutral", parent: QWidget | None = None):
        super().__init__(text, parent)
        self.setProperty("pill", kind)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)

    def set_state(self, text: str, kind: str) -> None:
        self.setText(text)
        if self.property("pill") != kind:
            self.setProperty("pill", kind)
            repolish(self)


class KpiTile(QFrame):
    def __init__(self, caption: str, value: str = "—", detail: str = "", parent: QWidget | None = None):
        super().__init__(parent)
        self.setProperty("kpi", True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(Space.L, Space.L, Space.L, Space.L)
        lay.setSpacing(Space.XS)
        self.caption = label(caption.upper(), "caption")
        self.value = label(value, "kpi", wrap=False)
        self.detail = label(detail, "muted")
        self.detail.setVisible(bool(detail))
        lay.addWidget(self.caption)
        lay.addWidget(self.value)
        lay.addWidget(self.detail)
        lay.addStretch(1)

    def set_value(self, value: str, detail: str = "") -> None:
        self.value.setText(value)
        self.detail.setText(detail)
        self.detail.setVisible(bool(detail))


class Banner(QFrame):
    """Inline notice with an icon; ``kind`` is info / warning / danger / success."""

    _ICON = {"info": "about", "warning": "alert", "danger": "alert", "success": "check"}
    _COLOR = {"info": Color.PRIMARY_TEXT, "warning": Color.WARNING, "danger": Color.DANGER, "success": Color.SUCCESS}

    def __init__(self, text: str = "", kind: str = "info", parent: QWidget | None = None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(Space.L, Space.M, Space.L, Space.M)
        lay.setSpacing(Space.M)
        self._icon = QLabel()
        self._icon.setFixedSize(18, 18)
        lay.addWidget(self._icon, 0, Qt.AlignmentFlag.AlignTop)
        self.text = label(text, "body")
        self.text.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(self.text, 1)
        self.set_message(text, kind)

    def set_message(self, text: str, kind: str | None = None) -> None:
        kind = kind or self.property("banner") or "info"
        self.text.setText(text)
        if self.property("banner") != kind:
            self.setProperty("banner", kind)
            repolish(self)
            repolish(self.text)
        dpr = self.devicePixelRatioF() or 1.0
        self._icon.setPixmap(icons.pixmap(self._ICON[kind], self._COLOR[kind], 18, max(dpr, 2.0)))


class EmptyState(QFrame):
    """Centered placeholder with icon, title, explanation and an optional call to action."""

    def __init__(self, icon_name: str, title: str, text: str, action_text: str | None = None,
                 parent: QWidget | None = None):
        super().__init__(parent)
        self.setProperty("card", True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(Space.XXL, 48, Space.XXL, 48)
        lay.setSpacing(Space.M)
        ic = QLabel()
        ic.setPixmap(icons.pixmap(icon_name, Color.PRIMARY, 40, 2.0))
        ic.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(ic)
        t = label(title, "card-title")
        t.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(t)
        self.text = label(text, "secondary")
        self.text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.text)
        self.action: QPushButton | None = None
        if action_text:
            self.action = button(action_text, variant="primary")
            row = QHBoxLayout()
            row.addStretch(1)
            row.addWidget(self.action)
            row.addStretch(1)
            lay.addSpacing(Space.S)
            lay.addLayout(row)


class SegmentedControl(QWidget):
    """Exclusive set of buttons (used instead of sliders/tabs for small choices)."""

    changed = Signal(str)

    def __init__(self, options: Sequence[tuple[str, str]], current: str | None = None,
                 parent: QWidget | None = None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self.buttons: dict[str, QPushButton] = {}
        n = len(options)
        for i, (key, text) in enumerate(options):
            b = QPushButton(text)
            b.setCheckable(True)
            b.setProperty("segmented", True)
            b.setProperty("segment", "only" if n == 1 else "first" if i == 0 else "last" if i == n - 1 else "middle")
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setAccessibleName(text)
            self._group.addButton(b)
            self.buttons[key] = b
            lay.addWidget(b)
            b.toggled.connect(lambda on, k=key: on and self.changed.emit(k))
        lay.addStretch(1)
        self.set_current(current or options[0][0], emit=False)

    def current(self) -> str:
        return next((k for k, b in self.buttons.items() if b.isChecked()), "")

    def set_current(self, key: str, emit: bool = True) -> None:
        b = self.buttons.get(key)
        if b is None or b.isChecked():
            return
        if not emit:
            self.blockSignals(True)
        b.setChecked(True)
        self.blockSignals(False)

    def set_option_enabled(self, key: str, enabled: bool, tooltip: str = "") -> None:
        b = self.buttons[key]
        b.setEnabled(enabled)
        b.setToolTip(tooltip)


class ElidedLabel(QLabel):
    """Single-line label that elides (middle for paths, right otherwise) and shows the full text as tooltip."""

    def __init__(self, text: str = "", role: str = "body", mode: Qt.TextElideMode = Qt.TextElideMode.ElideRight,
                 parent: QWidget | None = None):
        super().__init__(parent)
        self._full = ""
        self._mode = mode
        self.setProperty("role", role)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setText(text)

    def setText(self, text: str) -> None:  # noqa: N802 - Qt override
        self._full = text
        self.setToolTip(plain_tooltip(text))
        super().setText(text)
        self.update()

    def full_text(self) -> str:
        return self._full

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(40, super().minimumSizeHint().height())

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setPen(self.palette().color(self.foregroundRole()))
        p.setFont(self.font())
        rect = self.contentsRect()
        elided = self.fontMetrics().elidedText(self._full, self._mode, rect.width())
        p.drawText(rect, int(self.alignment() | Qt.AlignmentFlag.AlignVCenter), elided)
        p.end()


class ScrollPanel(QScrollArea):
    """Vertical-only, frameless scroll area for long content inside a page that itself never scrolls.

    Add widgets to ``body``; they stack from the top. The panel asks for little height (it scrolls instead),
    but for the full minimum width of its content, so it never clips horizontally.
    """

    def __init__(self, *, spacing: int = Space.L, margins: tuple[int, int, int, int] = (0, 0, 0, 0),
                 parent: QWidget | None = None):
        super().__init__(parent)
        self.setProperty("scrollpanel", True)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        inner = QWidget()
        inner.setObjectName("ScrollPanelBody")
        outer = QVBoxLayout(inner)
        outer.setContentsMargins(*margins)
        outer.setSpacing(0)
        self.body = QVBoxLayout()
        self.body.setSpacing(spacing)
        outer.addLayout(self.body)
        outer.addStretch(1)
        self.setWidget(inner)
        self.viewport().setAutoFillBackground(False)

    def _scrollbar_width(self) -> int:
        return self.verticalScrollBar().sizeHint().width()

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(self.widget().minimumSizeHint().width() + self._scrollbar_width(), 96)

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(self.widget().sizeHint().width() + self._scrollbar_width(), 160)

    def scrolls(self) -> bool:
        return self.verticalScrollBar().maximum() > 0


class CollapsibleSection(QWidget):
    """A titled section whose content is shown or hidden with a disclosure button (collapsed by default)."""

    toggled = Signal(bool)

    def __init__(self, title: str, *, expanded: bool = False, spacing: int = Space.S,
                 parent: QWidget | None = None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(Space.XS)
        self.toggle = QPushButton(title)
        self.toggle.setProperty("disclosure", True)
        self.toggle.setCheckable(True)
        self.toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.toggle.setIconSize(QSize(16, 16))
        self.toggle.toggled.connect(self.set_expanded)
        lay.addWidget(self.toggle)
        self.content = QWidget()
        self.body = QVBoxLayout(self.content)
        self.body.setContentsMargins(0, 0, 0, 0)
        self.body.setSpacing(spacing)
        lay.addWidget(self.content)
        self._expanded: bool | None = None
        self.set_expanded(expanded)

    def is_expanded(self) -> bool:
        return bool(self._expanded)

    def set_expanded(self, expanded: bool) -> None:
        if expanded == self._expanded:
            return
        self._expanded = expanded
        self.toggle.blockSignals(True)
        self.toggle.setChecked(expanded)
        self.toggle.blockSignals(False)
        self.toggle.setIcon(icons.icon("chevron-down" if expanded else "chevron-right", Color.TEXT_SECONDARY))
        self.toggle.setAccessibleDescription("expanded" if expanded else "collapsed")
        self.content.setVisible(expanded)
        self.toggled.emit(expanded)


def tab_widget() -> QTabWidget:
    """Themed tabs: the bar never elides tab titles; it shows scroll buttons when the window is too narrow."""
    tabs = QTabWidget()
    bar = tabs.tabBar()
    bar.setExpanding(False)
    bar.setUsesScrollButtons(True)
    bar.setElideMode(Qt.TextElideMode.ElideNone)
    bar.setDrawBase(False)
    bar.setCursor(Qt.CursorShape.PointingHandCursor)
    tabs.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
    return tabs


def add_tab(tabs: QTabWidget, title: str, *, scroll: bool = True, spacing: int = Space.L) -> QVBoxLayout:
    """Append a tab and return the layout to fill. ``scroll`` puts the content in a :class:`ScrollPanel`."""
    if scroll:
        panel = ScrollPanel(spacing=spacing, margins=(0, Space.L, 0, Space.S))
        tabs.addTab(panel, title)
        return panel.body
    page = QWidget()
    lay = QVBoxLayout(page)
    lay.setContentsMargins(0, Space.L, 0, 0)
    lay.setSpacing(spacing)
    tabs.addTab(page, title)
    return lay


class StepList(QWidget):
    """A short vertical list of process steps, each pending / active / done / failed, with an icon."""

    _LOOK = {"pending": ("circle", Color.BORDER_STRONG, "muted"), "active": ("active", Color.PRIMARY, "body"),
             "done": ("check", Color.SUCCESS, "body"), "failed": ("x", Color.DANGER, "body")}

    def __init__(self, steps: Sequence[tuple[str, str]], parent: QWidget | None = None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(Space.S)
        self._rows: dict[str, tuple[QLabel, QLabel]] = {}
        self._state: dict[str, str] = {}
        for key, text in steps:
            row = QHBoxLayout()
            row.setSpacing(Space.S)
            ic = QLabel()
            ic.setFixedSize(18, 18)
            row.addWidget(ic, 0, Qt.AlignmentFlag.AlignTop)
            lbl = label(text, "muted")
            row.addWidget(lbl, 1)
            lay.addLayout(row)
            self._rows[key] = (ic, lbl)
            self.set_step(key, "pending")

    def state(self, key: str) -> str:
        return self._state[key]

    def set_step(self, key: str, state: str, text: str | None = None) -> None:
        ic, lbl = self._rows[key]
        if text is not None:
            lbl.setText(text)
        if self._state.get(key) == state:
            return
        self._state[key] = state
        name, color, role = self._LOOK[state]
        dpr = max(self.devicePixelRatioF() or 1.0, 2.0)
        ic.setPixmap(icons.pixmap(name, color, 18, dpr))
        lbl.setProperty("role", role)
        repolish(lbl)
        lbl.setAccessibleDescription(state)
