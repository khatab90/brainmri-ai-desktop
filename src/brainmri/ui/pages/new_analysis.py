"""New Analysis: choose an image (dialog or drag-and-drop), validate it in the background, analyse it."""
from __future__ import annotations

from html import escape
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QProgressBar, QSizePolicy, QVBoxLayout, QWidget

from brainmri.core.model_specs import MODEL_SPECS, PRIMARY_KEY
from brainmri.core.preprocessing import SUPPORTED_EXTENSIONS, LoadedImage
from brainmri.ui import dialogs, icons
from brainmri.ui.controller import AppController, ModelState, OpenedImage
from brainmri.ui.format import human_bytes, short_hash
from brainmri.ui.theme import Color, Space
from brainmri.ui.widgets.basic import Banner, Card, ScrollPanel, StepList, button, divider, label, repolish
from brainmri.ui.widgets.data import InfoGrid
from brainmri.ui.widgets.image_view import ImageView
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
        self.preview = ImageView("", min_height=180, fill=True)
        self.preview.hide()
        lay.addWidget(self.preview, 1)
        self._top = QWidget()
        self._top.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        lay.addWidget(self._top)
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
        self._bottom = QWidget()     # keeps the placeholder centred while no image is shown
        self._bottom.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        lay.addWidget(self._bottom)

    def show_preview(self, image) -> None:
        has = image is not None
        self.preview.set_image(image)
        self.preview.setVisible(has)
        self.icon.setVisible(not has)
        self.hint.setVisible(not has)
        self._top.setVisible(not has)
        self._bottom.setVisible(not has)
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
        super().__init__("New analysis", "Select one brain MRI slice, check it, then analyse it. "
                         "The file is read, never modified.", parent)
        self.c = controller
        self.image: LoadedImage | None = None
        self.loading_path: str | None = None

        row = QHBoxLayout()
        row.setSpacing(Space.L)
        self.drop = DropZone()
        self.drop.fileDropped.connect(self.load_file)
        self.drop.browseRequested.connect(self.browse)
        row.addWidget(self.drop, 3)

        # Right column: file details scroll inside the card; status and the Analyze button stay visible.
        side = Card("Image check", "File details are checked before analysis", padding=Space.L, spacing=Space.M)
        details = ScrollPanel(spacing=Space.M)
        self.validation = Banner("No image selected yet.", "info")
        details.body.addWidget(self.validation)
        self.info = InfoGrid(key_width=96)
        details.body.addWidget(self.info)
        self.warnings = Banner("", "warning")
        self.warnings.hide()
        details.body.addWidget(self.warnings)
        details.body.addWidget(label(NOT_A_DIAGNOSIS, "muted"))
        side.body.addWidget(details, 1)
        side.body.addWidget(divider())
        self.steps = StepList([("select", "Image selected"), ("check", "File checked"),
                               ("models", "Models ready"), ("analyse", "Analysis")])
        side.body.addWidget(self.steps)
        self.model_hint = label("", "secondary")
        side.body.addWidget(self.model_hint)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.hide()
        side.body.addWidget(self.progress)
        self.analyze_button = button("Analyze image", variant="primary", icon_name="scan", large=True)
        self.analyze_button.setToolTip("Classify the image with both models (Ctrl+Enter)")
        self.analyze_button.clicked.connect(self.analyze)
        side.body.addWidget(self.analyze_button)
        row.addWidget(side, 2)
        self.body.addLayout(row, 1)

        controller.modelsChanged.connect(self.update_state)
        controller.busyChanged.connect(self.update_state)
        controller.resultChanged.connect(self.update_state)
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
        self.warnings.hide()
        self.update_state()

    def analyze(self) -> None:
        if self.image is not None and self.analyze_button.isEnabled() and self.c.analyze(self.image):
            self.update_state()

    def update_state(self, *_args) -> None:
        busy = self.c.busy
        primary = self.c.models[PRIMARY_KEY]
        name = MODEL_SPECS[PRIMARY_KEY].display_name
        failed_load = self.validation.property("banner") == "danger" and self.loading_path is None
        if primary.state is ModelState.FAILED:
            hint = f"{name} could not be loaded, so analysis is unavailable. See the Dashboard for details."
        elif not self.c.primary_ready:
            hint = f"Waiting for {name} to finish loading…"
        elif self.loading_path is not None:
            hint = "Checking the file…"
        elif busy:
            hint = "Analysing… this usually takes a few seconds."
        elif self.image is None:
            hint = "Choose a different file." if failed_load else "Select a valid image to enable analysis."
        else:
            hint = f"Ready: {name} (primary) and the ResNet-50 baseline will classify this image."
        self.model_hint.setText(hint)
        selected = self.image is not None or self.loading_path is not None or failed_load
        self.steps.set_step("select", "done" if selected else "active")
        self.steps.set_step("check", "active" if self.loading_path is not None else
                            "done" if self.image is not None else "failed" if failed_load else "pending")
        self.steps.set_step("models", "done" if self.c.primary_ready else
                            "failed" if primary.state is ModelState.FAILED else "active")
        analysing = busy and self.image is not None and self.loading_path is None and self.c.primary_ready
        r = self.c.result
        analysed = self.image is not None and r is not None and r.image.file_sha256 == self.image.file_sha256
        self.steps.set_step("analyse", "active" if analysing else "done" if analysed else "pending",
                            "Analysis — result shown in Results" if analysed and not analysing else "Analysis")
        self.progress.setVisible(busy or self.loading_path is not None)
        self.analyze_button.setEnabled(self.image is not None and self.c.primary_ready and not busy)
        self.drop.browse.setEnabled(not busy)
        self.drop.setAcceptDrops(not busy)
