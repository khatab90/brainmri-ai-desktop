"""Settings: the inference device and the locations of the log, data and settings files."""
from __future__ import annotations

from html import escape

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QHBoxLayout, QWidget

from brainmri.core.device import cuda_available
from brainmri.ui.controller import AppController, ModelState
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
from brainmri.ui.widgets.page import Page

CUDA_NOTE = ("The packaged Windows build ships a CPU-only PyTorch, so it always runs on the CPU. To use an NVIDIA "
             "GPU, run the application from source with a CUDA build of PyTorch.")


class SettingsPage(Page):
    key = "settings"

    def __init__(self, controller: AppController, parent: QWidget | None = None):
        super().__init__("Settings", "Inference device and the files this application writes.", parent)
        self.c = controller
        self._cuda = cuda_available()
        panel = ScrollPanel(spacing=Space.L)
        self.body.addWidget(panel, 1)

        device = Card("Inference device", "Where the models run. Changing it reloads both models.")
        row = QHBoxLayout()
        row.setSpacing(Space.M)
        self.device_select = SegmentedControl([("auto", "Auto"), ("cpu", "CPU"), ("cuda", "CUDA")],
                                              self.c.settings.device_preference)
        self.device_select.setAccessibleName("Inference device")
        self.device_select.changed.connect(lambda _k: self._update())
        row.addWidget(self.device_select)
        self.apply_button = button("Apply and reload models", variant="primary", icon_name="refresh")
        self.apply_button.clicked.connect(self.apply_device)
        row.addWidget(self.apply_button)
        row.addStretch(1)
        device.body.addLayout(row)
        self.device_info = InfoGrid(key_width=150)
        device.body.addWidget(self.device_info)
        self.device_note = Banner("", "warning")
        self.device_note.hide()
        device.body.addWidget(self.device_note)
        device.body.addWidget(label(CUDA_NOTE, "muted"))
        panel.body.addWidget(device)

        files = Card("Files and folders", "Stored only on this computer")
        self.log_dir = self.c.log_file.parent if self.c.log_file else self.c.data_dir
        entries = (("Log file", str(self.c.log_file or "—"), "Open folder", str(self.log_dir)),
                   ("Data folder", str(self.c.data_dir), "Open folder", str(self.c.data_dir)),
                   ("Settings file", str(self.c.settings.path), None, None))
        self.paths: dict[str, ElidedLabel] = {}
        for caption, path, action, target in entries:
            line = QHBoxLayout()
            line.setSpacing(Space.L)
            key = label(caption, "key", wrap=False)
            key.setFixedWidth(110)
            line.addWidget(key)
            value = ElidedLabel(path, "value", mode=Qt.TextElideMode.ElideMiddle)
            self.paths[caption] = value
            line.addWidget(value, 1)
            if action:
                b = button(action, icon_name="folder", tooltip=plain_tooltip(f"Open {target}"))
                b.clicked.connect(lambda _=False, t=target: self._open(t))
                line.addWidget(b)
            files.body.addLayout(line)
        files.body.addWidget(label("The history database keeps results and small derived images (the 256 × 256 "
                                   "model input and Grad-CAM overlays). Original images are referenced by path, "
                                   "never copied.", "muted"))
        panel.body.addWidget(files)

        controller.modelsChanged.connect(self._update)
        controller.busyChanged.connect(self._update)
        self._update()

    def _open(self, path: str) -> None:
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(path)):
            self.c.errorOccurred.emit("Open folder", f"The folder could not be opened: {path}")

    def apply_device(self) -> None:
        self.c.change_device(self.device_select.current())
        self._update()

    def _update(self, *_args) -> None:
        changed = self.device_select.current() != self.c.settings.device_preference
        failed = any(st.state is ModelState.FAILED for st in self.c.models.values())
        self.apply_button.setEnabled(not self.c.busy and not self.c.models_loading and (changed or failed))
        dev = self.c.device
        self.device_info.set_rows([
            ("Saved preference", self.c.settings.device_preference.upper()),
            ("Active device", dev.label if dev else ("loading…" if self.c.models_loading else "—")),
            ("CUDA available", "Yes" if self._cuda else "No (CPU only)")])
        note = dev.note if dev else ""
        self.device_note.setVisible(bool(note))
        if note:
            self.device_note.set_message(escape(note), "warning")
