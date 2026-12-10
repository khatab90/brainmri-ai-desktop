"""Left navigation sidebar with brand, page buttons and a footer showing device and model status."""
from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import QButtonGroup, QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from brainmri import APP_NAME, __version__
from brainmri.ui import icons
from brainmri.ui.controller import AppController, ModelState
from brainmri.ui.theme import SIDEBAR_WIDTH, Color, Space
from brainmri.ui.widgets.basic import label, plain_tooltip

_STATE_TEXT = {ModelState.PENDING: ("Waiting", "#8396B5"), ModelState.LOADING: ("Loading…", "#F5C451"),
               ModelState.LOADED: ("Ready", "#3FCF8E"), ModelState.FAILED: ("Failed", "#FF6B78")}


class _ModelRow(QWidget):
    def __init__(self, name: str, parent: QWidget | None = None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(Space.S)
        self.dot = QLabel()
        self.dot.setFixedSize(8, 8)
        lay.addWidget(self.dot, 0, Qt.AlignmentFlag.AlignVCenter)
        self.name = label(name, "side-small", wrap=False)
        lay.addWidget(self.name, 1)
        self.state = label("", "side-small", wrap=False)
        lay.addWidget(self.state)

    def set_state(self, state: ModelState, tooltip: str = "") -> None:
        text, color = _STATE_TEXT[state]
        self.state.setText(text)
        self.dot.setStyleSheet(f"background: {color}; border-radius: 4px;")
        self.setToolTip(tooltip)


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
        lay.setContentsMargins(Space.L, Space.XL, Space.L, Space.L)
        lay.setSpacing(Space.XS)

        brand = QHBoxLayout()
        brand.setSpacing(Space.M)
        logo = QLabel()
        logo.setPixmap(icons.app_icon().pixmap(QSize(36, 36)))
        logo.setFixedSize(36, 36)
        brand.addWidget(logo)
        names = QVBoxLayout()
        names.setSpacing(0)
        names.addWidget(label(APP_NAME, "brand", wrap=False))
        names.addWidget(label("Research use only", "brand-sub", wrap=False))
        brand.addLayout(names, 1)
        lay.addLayout(brand)
        lay.addSpacing(Space.XL)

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

        sep = QFrame()
        sep.setProperty("role", "side-sep")
        sep.setFixedHeight(1)
        lay.addWidget(sep)
        lay.addSpacing(Space.M)
        lay.addWidget(label("INFERENCE DEVICE", "side-caption", wrap=False))
        dev_row = QHBoxLayout()
        dev_row.setSpacing(Space.S)
        cpu = QLabel()
        cpu.setPixmap(icons.pixmap("cpu", Color.SIDEBAR_TEXT, 16, 2.0))
        cpu.setFixedSize(16, 16)
        dev_row.addWidget(cpu, 0, Qt.AlignmentFlag.AlignTop)
        self.device_label = label("Detecting…", "side-small")
        dev_row.addWidget(self.device_label, 1)
        lay.addLayout(dev_row)
        lay.addSpacing(Space.M)
        lay.addWidget(label("MODELS", "side-caption", wrap=False))
        self.rows = {key: _ModelRow(st.name) for key, st in controller.models.items()}
        for row in self.rows.values():
            lay.addWidget(row)
        lay.addSpacing(Space.M)
        lay.addWidget(label(f"Version {__version__}", "brand-sub", wrap=False))

        controller.modelsChanged.connect(self.refresh)
        self.refresh()

    def set_current(self, key: str) -> None:
        b = self.buttons.get(key)
        if b is not None:
            b.setChecked(True)

    def refresh(self) -> None:
        c = self._controller
        if c.device is not None:
            self.device_label.setText(c.device.label)
            self.device_label.setToolTip(plain_tooltip(c.device.note or c.device.label))
        elif c.models_loading:
            self.device_label.setText("Detecting…")
        for key, row in self.rows.items():
            st = c.models[key]
            row.set_state(st.state, st.error or "")
