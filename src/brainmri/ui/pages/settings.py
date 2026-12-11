"""Settings: processing device, data and storage, and the about/legal information."""
from __future__ import annotations

from html import escape

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QHBoxLayout, QWidget

from brainmri import APP_NAME, __version__
from brainmri.core.device import cuda_available
from brainmri.ui.controller import AppController, ModelState
from brainmri.ui.format import human_bytes
from brainmri.ui.theme import Space
from brainmri.ui.widgets.basic import (
    Banner,
    Card,
    ElidedLabel,
    ScrollPanel,
    SegmentedControl,
    button,
    label,
    plain_tooltip,
)
from brainmri.ui.widgets.data import InfoGrid
from brainmri.ui.widgets.layouts import FlowLayout
from brainmri.ui.widgets.page import Page

GPU_NOTE = ("The Windows installer includes processing on the CPU only. GPU processing requires running the "
            "application from source with GPU support installed.")


class SettingsPage(Page):
    key = "settings"
    aboutRequested = Signal()  # noqa: N815
    licencesRequested = Signal()  # noqa: N815

    def __init__(self, controller: AppController, parent: QWidget | None = None):
        super().__init__("Settings", "", parent)
        self.c = controller
        self._cuda = cuda_available()
        panel = ScrollPanel(spacing=Space.L)
        self.body.addWidget(panel, 1)

        device = Card("Processing", "Where images are analysed. Changing it restarts the analysis engine.")
        row = FlowLayout(h_spacing=Space.M, v_spacing=Space.S)
        self.device_select = SegmentedControl([("auto", "Automatic"), ("cpu", "CPU"), ("cuda", "GPU (NVIDIA)")],
                                              self.c.settings.device_preference)
        self.device_select.setAccessibleName("Processing device")
        self.device_select.changed.connect(lambda _k: self._update())
        row.addWidget(self.device_select)
        self.apply_button = button("Apply", variant="primary", icon_name="refresh")
        self.apply_button.clicked.connect(self.apply_device)
        row.addWidget(self.apply_button)
        device.body.addLayout(row)
        self.device_info = InfoGrid(key_width=150)
        device.body.addWidget(self.device_info)
        self.device_note = Banner("", "warning")
        self.device_note.hide()
        device.body.addWidget(self.device_note)
        device.body.addWidget(label(GPU_NOTE, "muted"))
        panel.body.addWidget(device)

        files = Card("Data and storage", "Everything stays on this computer. Original images are referenced by "
                     "their location, never copied.")
        self.log_dir = self.c.log_file.parent if self.c.log_file else self.c.data_dir
        entries = (("Data folder", str(self.c.data_dir), "Open folder", str(self.c.data_dir)),
                   ("Log file", str(self.c.log_file or "—"), "Open folder", str(self.log_dir)))
        self.paths: dict[str, ElidedLabel] = {}
        for caption, path, action, target in entries:
            line = QHBoxLayout()
            line.setSpacing(Space.L)
            key = label(caption, "key", wrap=False)
            key.setFixedWidth(130)
            line.addWidget(key)
            value = ElidedLabel(path, "value", mode=Qt.TextElideMode.ElideMiddle)
            self.paths[caption] = value
            line.addWidget(value, 1)
            b = button(action, icon_name="folder", tooltip=plain_tooltip(f"Open {target}"))
            b.clicked.connect(lambda _=False, t=target: self._open(t))
            line.addWidget(b)
            files.body.addLayout(line)
        self.storage = label("", "secondary")
        files.body.addWidget(self.storage)
        panel.body.addWidget(files)

        about = Card(f"About {APP_NAME}", f"Version {__version__} · research and education use only")
        links = FlowLayout(h_spacing=Space.S, v_spacing=Space.S)
        self.about_button = button(f"About {APP_NAME}", icon_name="about")
        self.about_button.clicked.connect(self.aboutRequested)
        links.addWidget(self.about_button)
        self.licence_button = button("Licences", icon_name="shield",
                                     tooltip="Open the folder with the licence texts")
        self.licence_button.clicked.connect(self.licencesRequested)
        links.addWidget(self.licence_button)
        about.body.addLayout(links)
        panel.body.addWidget(about)

        controller.modelsChanged.connect(self._update)
        controller.busyChanged.connect(self._update)
        controller.historyChanged.connect(self._update_storage)
        self._update()
        self._update_storage()

    def on_shown(self) -> None:
        self._update_storage()

    def _open(self, path: str) -> None:
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(path)):
            self.c.errorOccurred.emit("Open folder", f"The folder could not be opened: {path}")

    def apply_device(self) -> None:
        self.c.change_device(self.device_select.current())
        self._update()

    def _update_storage(self, *_args) -> None:
        h = self.c.history
        n = h.count()
        self.storage.setText(f"{n} saved analys{'is' if n == 1 else 'es'} · {human_bytes(h.storage_bytes())} used")

    def _update(self, *_args) -> None:
        changed = self.device_select.current() != self.c.settings.device_preference
        failed = any(st.state is ModelState.FAILED for st in self.c.models.values())
        self.apply_button.setEnabled(not self.c.busy and not self.c.models_loading and (changed or failed))
        dev = self.c.device
        self.device_info.set_rows([
            ("Currently using", dev.label if dev else ("starting…" if self.c.models_loading else "—")),
            ("NVIDIA GPU available", "Yes" if self._cuda else "No")])
        note = dev.note if dev else ""
        self.device_note.setVisible(bool(note))
        if note:
            self.device_note.set_message(escape(note), "warning")
