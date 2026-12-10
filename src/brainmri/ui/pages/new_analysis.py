"""New Analysis: choose an image (dialog or drag-and-drop), validate it in the background, analyse it."""
from __future__ import annotations

from html import escape
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QProgressBar, QVBoxLayout, QWidget

from brainmri.core.model_specs import MODEL_SPECS, PRIMARY_KEY
from brainmri.core.preprocessing import SUPPORTED_EXTENSIONS, LoadedImage
from brainmri.ui import dialogs, icons
from brainmri.ui.controller import AppController, ModelState, OpenedImage
from brainmri.ui.format import human_bytes, short_hash
from brainmri.ui.theme import Color, Space
from brainmri.ui.widgets.basic import Banner, Card, button, label, repolish
from brainmri.ui.widgets.data import InfoGrid
from brainmri.ui.widgets.image_view import ImageView
from brainmri.ui.widgets.layouts import ResponsiveGridLayout
from brainmri.ui.widgets.page import Page

NOT_A_DIAGNOSIS = ("This application cannot verify that an image is a brain MRI slice. Results are outputs of "
                   "research models for education and research — they are not diagnoses.")


class DropZone(QFrame):
    """Dashed drop target with a Browse button; shows the selected image once loaded."""

    fileDropped = Signal(str)  # noqa: N815
    browseRequested = Signal()  # noqa: N815

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setProperty("dropzone", True)
        self.setAcceptDrops(True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(Space.XL, Space.XL, Space.XL, Space.XL)
        lay.setSpacing(Space.M)
        self.preview = ImageView("", min_height=220, max_height=520)
        self.preview.hide()
        lay.addWidget(self.preview)
        self.icon = QLabel()
        self.icon.setPixmap(icons.pixmap("upload", Color.PRIMARY, 40, 2.0))
        self.icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.icon)
        self.title = label("Drag and drop an image here", "card-title")
        self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.title)
        exts = ", ".join(e.lstrip(".").upper() for e in SUPPORTED_EXTENSIONS)
        self.hint = label(f"{exts} · one 2-D slice per file", "muted")
        self.hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.hint)
        row = QHBoxLayout()
        row.addStretch(1)
        self.browse = button("Browse…", variant="primary", icon_name="folder")
        self.browse.setToolTip("Choose an image file (Ctrl+O)")
        self.browse.clicked.connect(self.browseRequested)
        row.addWidget(self.browse)
        row.addStretch(1)
        lay.addLayout(row)

    def show_preview(self, image) -> None:
        has = image is not None
        self.preview.set_image(image)
        self.preview.setVisible(has)
        self.icon.setVisible(not has)
        self.title.setText("Selected image" if has else "Drag and drop an image here")
        self.browse.setText("Choose another…" if has else "Browse…")

    def _set_active(self, active: bool) -> None:
        self.setProperty("active", active)
        repolish(self)

    @staticmethod
    def _local_file(event) -> str | None:
        urls = event.mimeData().urls() if event.mimeData().hasUrls() else []
        if len(urls) == 1 and urls[0].isLocalFile():
            return urls[0].toLocalFile()
        return None

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if self._local_file(event):
            event.acceptProposedAction()
            self._set_active(True)

    def dragLeaveEvent(self, event) -> None:  # noqa: N802
        self._set_active(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event) -> None:  # noqa: N802
        self._set_active(False)
        path = self._local_file(event)
        if path:
            event.acceptProposedAction()
            self.fileDropped.emit(path)


class NewAnalysisPage(Page):
    key = "new"

    def __init__(self, controller: AppController, parent: QWidget | None = None):
        super().__init__("New analysis", "Select one brain MRI slice. The file is read, never modified.", parent)
        self.c = controller
        self.image: LoadedImage | None = None
        self.loading_path: str | None = None
        self.body.addWidget(Banner(NOT_A_DIAGNOSIS, "warning"))

        grid = ResponsiveGridLayout(min_column_width=360, max_columns=2)
        self.drop = DropZone()
        self.drop.fileDropped.connect(self.load_file)
        self.drop.browseRequested.connect(self.browse)
        grid.addWidget(self.drop)

        info = Card("File information", "Checked before analysis")
        self.info = InfoGrid(key_width=96)
        info.body.addWidget(self.info)
        self.validation = Banner("No image selected yet.", "info")
        info.body.addWidget(self.validation)
        self.warnings = Banner("", "warning")
        self.warnings.hide()
        info.body.addWidget(self.warnings)
        info.body.addStretch(1)
        self.model_hint = label("", "muted")
        info.body.addWidget(self.model_hint)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.hide()
        info.body.addWidget(self.progress)
        actions = QHBoxLayout()
        self.analyze_button = button("Analyze", variant="primary", icon_name="scan", large=True)
        self.analyze_button.setToolTip("Classify the image with both models (Ctrl+Enter)")
        self.analyze_button.clicked.connect(self.analyze)
        actions.addWidget(self.analyze_button)
        actions.addStretch(1)
        info.body.addLayout(actions)
        grid.addWidget(info)
        self.body.addLayout(grid)
        self.finish()

        controller.modelsChanged.connect(self.update_state)
        controller.busyChanged.connect(self.update_state)
        self.update_state()

    # -- actions --------------------------------------------------------------------------------
    def browse(self) -> None:
        path = dialogs.open_image_path(self, self.c.settings.last_directory)
        if path:
            self.c.settings.last_directory = str(Path(path).parent)
            self.load_file(path)

    def load_file(self, path: str) -> None:
        """Validate ``path`` in the background and show its preview and information."""
        self.loading_path = path
        self.image = None
        self.validation.set_message(f"Reading <b>{escape(Path(path).name)}</b>…", "info")
        self.warnings.hide()
        self.update_state()
        self.c.open_image(path, lambda opened, p=path: self._loaded(p, opened),
                          lambda msg, p=path: self._failed(p, msg))

    def _loaded(self, path: str, opened: OpenedImage) -> None:
        if path != self.loading_path:
            return
        self.loading_path = None
        self.image = img = opened.image
        self.drop.show_preview(opened.preview if opened.preview is not None else img.gray256)
        colour = "colour (converted to grayscale)" if img.was_color else "grayscale"
        self.info.set_rows([("File name", img.file_name), ("File size", human_bytes(img.file_size)),
                            ("Dimensions", f"{img.width} × {img.height} px"), ("Format", f"{img.format} · {colour}"),
                            ("SHA-256", short_hash(img.file_sha256, 16))])
        self.validation.set_message("The image is readable and ready to analyse.", "success")
        self.warnings.setVisible(bool(img.warnings))
        if img.warnings:
            self.warnings.set_message("<br>".join(escape(w) for w in img.warnings), "warning")
        self.update_state()

    def _failed(self, path: str, message: str) -> None:
        if path != self.loading_path:
            return
        self.loading_path = None
        self.image = None
        self.drop.show_preview(None)
        self.info.set_rows([("File name", Path(path).name)])
        self.validation.set_message(f"<b>This file cannot be analysed.</b> {escape(message)}", "danger")
        self.update_state()

    def analyze(self) -> None:
        if self.image is not None and self.analyze_button.isEnabled() and self.c.analyze(self.image):
            self.update_state()

    def update_state(self, *_args) -> None:
        busy = self.c.busy
        primary = self.c.models[PRIMARY_KEY]
        name = MODEL_SPECS[PRIMARY_KEY].display_name
        if primary.state is ModelState.FAILED:
            hint = f"{name} could not be loaded, so analysis is unavailable. See the Dashboard for details."
        elif not self.c.primary_ready:
            hint = f"Waiting for {name} to finish loading…"
        elif busy:
            hint = "Working… please wait."
        elif self.image is None:
            hint = "Select a valid image to enable analysis."
        else:
            hint = f"Ready: {name} (primary) and the ResNet-50 baseline will classify this image."
        self.model_hint.setText(hint)
        self.progress.setVisible(busy or self.loading_path is not None)
        self.analyze_button.setEnabled(self.image is not None and self.c.primary_ready and not busy)
        self.drop.browse.setEnabled(not busy)
        self.drop.setAcceptDrops(not busy)
