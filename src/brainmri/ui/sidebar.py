"""Left navigation sidebar: brand, the four main sections and a plain status footer."""
from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from brainmri import APP_NAME
from brainmri.ui import icons
from brainmri.ui.controller import AppController
from brainmri.ui.theme import SIDEBAR_WIDTH, Color, Space
from brainmri.ui.widgets.basic import label, plain_tooltip

# Status dot colours on the navy sidebar (all >= 3:1 against it).
_ENGINE = {"starting": ("Preparing…", "#F5C451"), "ready": ("Ready", "#4FD1A5"),
           "limited": ("Ready", "#4FD1A5"), "failed": ("Unavailable", "#FF8A94")}
_WORKING = ("Working…", "#3FBFC4")


class Sidebar(QFrame):
    navigate = Signal(str)

    def __init__(self, items: Sequence[tuple[str, str, str]], controller: AppController,
                 parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("Sidebar")
        self.setFixedWidth(SIDEBAR_WIDTH)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._controller = controller
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, Space.XL, 0, Space.L)
        lay.setSpacing(2)

        brand = QHBoxLayout()
        brand.setContentsMargins(Space.L, 0, Space.L, 0)
        brand.setSpacing(Space.M)
        logo = QLabel()
        logo.setPixmap(icons.app_icon().pixmap(QSize(34, 34)))
        logo.setFixedSize(34, 34)
        brand.addWidget(logo)
        names = QVBoxLayout()
        names.setSpacing(0)
        names.addWidget(label(APP_NAME, "brand", wrap=False))
        names.addWidget(label("Brain MRI analysis", "brand-sub", wrap=False))
        brand.addLayout(names, 1)
        lay.addLayout(brand)
        lay.addSpacing(Space.XXL)

        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self.buttons: dict[str, QPushButton] = {}
        for key, text, icon_name in items:
            b = QPushButton(text)
            b.setProperty("nav", True)
            b.setCheckable(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setIcon(icons.icon(icon_name, Color.SIDEBAR_TEXT, "#FFFFFF"))
            b.setIconSize(QSize(18, 18))
            b.setAccessibleName(text)
            b.clicked.connect(lambda _=False, k=key: self.navigate.emit(k))
            self._group.addButton(b)
            self.buttons[key] = b
            lay.addWidget(b)
        lay.addStretch(1)

        footer = QVBoxLayout()
        footer.setContentsMargins(Space.L, 0, Space.L, 0)
        footer.setSpacing(Space.XS)
        sep = QFrame()
        sep.setProperty("role", "side-sep")
        sep.setFixedHeight(1)
        footer.addWidget(sep)
        footer.addSpacing(Space.M)
        footer.addWidget(label("STATUS", "side-caption", wrap=False))
        row = QHBoxLayout()
        row.setSpacing(Space.S)
        self.dot = QLabel()
        self.dot.setFixedSize(8, 8)
        row.addWidget(self.dot, 0, Qt.AlignmentFlag.AlignVCenter)
        self.status_label = label("", "side-small", wrap=False)
        row.addWidget(self.status_label, 1)
        footer.addLayout(row)
        self.detail_label = label("", "side-small")
        footer.addWidget(self.detail_label)
        footer.addSpacing(Space.XS)
        # Indeterminate activity line while background work runs (analysis, heatmap, export); the space is kept
        # so the footer does not jump.
        self.busy_bar = QProgressBar()
        self.busy_bar.setRange(0, 0)
        self.busy_bar.setTextVisible(False)
        self.busy_bar.setAccessibleName("Working")
        policy = self.busy_bar.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self.busy_bar.setSizePolicy(policy)
        self.busy_bar.hide()
        footer.addWidget(self.busy_bar)
        lay.addLayout(footer)

        controller.modelsChanged.connect(self.refresh)
        controller.busyChanged.connect(self.refresh)
        self.refresh()

    def set_current(self, key: str) -> None:
        b = self.buttons.get(key)
        if b is not None:
            b.setChecked(True)

    def refresh(self, *_args) -> None:
        c = self._controller
        state = c.engine_state
        working = c.busy and state in ("ready", "limited")
        text, color = _WORKING if working else _ENGINE[state]
        self.busy_bar.setVisible(c.busy)
        self.status_label.setText(text)
        self.dot.setStyleSheet(f"background: {color}; border-radius: 4px;")
        if state == "limited":
            detail = "Second opinion unavailable"
        elif state == "failed":
            detail = "See Settings > Log file"
        elif c.device is not None:
            detail = f"Processing on {c.device.label}"
        else:
            detail = ""
        self.detail_label.setText(detail)
        self.detail_label.setVisible(bool(detail))
        self.setToolTip(plain_tooltip(c.device.note) if c.device is not None and c.device.note else "")
