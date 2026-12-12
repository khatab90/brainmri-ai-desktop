"""New Analysis (start screen): upload one MRI slice by drag-and-drop or Browse, check it, analyse it.

The right column lists the most recent saved analyses and the intended use. Everything fits the window.
"""
from __future__ import annotations

from html import escape
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from brainmri.core.model_specs import MODEL_KEYS, MODEL_SPECS, PRIMARY_KEY
from brainmri.core.preprocessing import MAX_FILE_BYTES, SUPPORTED_EXTENSIONS, LoadedImage
from brainmri.ui import dialogs, icons
from brainmri.ui.controller import AppController, OpenedImage
from brainmri.ui.format import human_bytes
from brainmri.ui.theme import Color, Space
from brainmri.ui.thumbnails import record_thumbnail
from brainmri.ui.widgets.basic import Banner, Card, ElidedLabel, button, label, link_button, repolish
from brainmri.ui.widgets.image_view import ImageView
from brainmri.ui.widgets.page import Page
from brainmri.ui.widgets.recent import THUMB, RecentList

RECENT_LIMIT = 8
FORMATS = ", ".join(e.lstrip(".").upper() for e in SUPPORTED_EXTENSIONS if e != ".jpeg")
SUPPORTED_TEXT = f"{FORMATS} · one 2-D slice per file · up to {MAX_FILE_BYTES // (1024 * 1024)} MB"
GUIDANCE = (
    ("image", "Use a single 2-D brain MRI slice (axial, coronal or sagittal)."),
    ("shield", "The file is only read. Nothing is uploaded; results stay on this computer."),
    ("alert", "Results support research and education. They are not a diagnosis."),
)


def model_choice_text(key: str) -> str:
    return MODEL_SPECS[key].display_name + (" (recommended)" if key == PRIMARY_KEY else "")


class DropZone(QFrame):
    """Dashed drop target with Browse Files; shows the selected image on a dark surface once loaded."""

    fileDropped = Signal(str)  # noqa: N815
    browseRequested = Signal()  # noqa: N815

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setProperty("dropzone", True)
        self.setAcceptDrops(True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(Space.L, Space.L, Space.L, Space.L)
        lay.setSpacing(Space.M)
        self.preview = ImageView("", min_height=160, fill=True)
        self.preview.hide()
        lay.addWidget(self.preview, 1)
        self._top = QWidget()
        self._top.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        lay.addWidget(self._top)
        self.icon = QLabel()
        self.icon.setPixmap(icons.pixmap("upload", Color.PRIMARY, 44, 2.0))
        self.icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.icon)
        self.title = label("Drag and drop an MRI image here", "section")
        self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.title)
        self.or_label = label("or", "secondary")
        self.or_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.or_label)
        row = QHBoxLayout()
        row.addStretch(1)
        self.browse = button("Browse Files", variant="primary", icon_name="folder", large=True)
        self.browse.setToolTip("Choose an image file (Ctrl+O)")
        self.browse.clicked.connect(self.browseRequested)
        row.addWidget(self.browse)
        row.addStretch(1)
        lay.addLayout(row)
        self.hint = label(f"Supported: {SUPPORTED_TEXT}", "muted")
        self.hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.hint)
        self._bottom = QWidget()     # keeps the placeholder centred while no image is shown
        self._bottom.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        lay.addWidget(self._bottom)

    def show_preview(self, image) -> None:
        has = image is not None
        self.preview.set_image(image)
        self.preview.setVisible(has)
        for w in (self.icon, self.title, self.or_label, self.hint, self._top, self._bottom, self.browse):
            w.setVisible(not has)
        self.setProperty("filled", has)
        repolish(self)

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
        super().__init__("Brain MRI Analysis", "Upload one MRI slice to analyse it.", parent)
        self.c = controller
        self.image: LoadedImage | None = None
        self.loading_path: str | None = None

        self.current_button = button("Current analysis", icon_name="results",
                                     tooltip="Return to the analysis you are working on")
        self.current_button.clicked.connect(lambda: self.navigate.emit("workspace"))
        self.header_actions.addWidget(self.current_button, 0, Qt.AlignmentFlag.AlignVCenter)
        # Optional model choice: the chosen model gives the result, the other one the second opinion.
        self.header_actions.addWidget(label("Model", "secondary", wrap=False), 0, Qt.AlignmentFlag.AlignVCenter)
        self.model_select = QComboBox()
        self.model_select.setAccessibleName("Model")
        self.model_select.setToolTip("The model that gives the result. The other model is shown as the second "
                                     "opinion. Optional: the recommended model is used unless you change it.")
        for key in MODEL_KEYS:
            self.model_select.addItem(model_choice_text(key), key)
        self.model_select.currentIndexChanged.connect(self._model_chosen)
        self.header_actions.addWidget(self.model_select, 0, Qt.AlignmentFlag.AlignVCenter)

        row = QHBoxLayout()
        row.setSpacing(Space.L)

        # Left: upload card — drop zone or preview, file summary, check result and the actions.
        upload = Card(padding=Space.L, spacing=Space.M)
        self.drop = DropZone()
        self.drop.fileDropped.connect(self.load_file)
        self.drop.browseRequested.connect(self.browse)
        upload.body.addWidget(self.drop, 1)
        self.file_strip = QWidget()
        strip = QHBoxLayout(self.file_strip)
        strip.setContentsMargins(0, 0, 0, 0)
        strip.setSpacing(Space.M)
        self.file_name = ElidedLabel("", "card-title")
        strip.addWidget(self.file_name, 1)
        self.file_meta = label("", "secondary", wrap=False)
        strip.addWidget(self.file_meta)
        self.file_strip.hide()
        upload.body.addWidget(self.file_strip)
        self.validation = Banner("", "info")
        self.validation.hide()
        upload.body.addWidget(self.validation)
        self.warnings = Banner("", "warning")
        self.warnings.hide()
        upload.body.addWidget(self.warnings)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.hide()
        upload.body.addWidget(self.progress)
        self.state_hint = label("", "secondary")
        upload.body.addWidget(self.state_hint)
        actions = QHBoxLayout()
        actions.setSpacing(Space.S)
        actions.addStretch(1)
        self.choose_button = button("Choose another…", icon_name="folder")
        self.choose_button.clicked.connect(self.browse)
        actions.addWidget(self.choose_button)
        self.analyze_button = button("Analyze image", variant="primary", icon_name="scan", large=True)
        self.analyze_button.setToolTip("Analyse the selected image (Ctrl+Enter)")
        self.analyze_button.clicked.connect(self.analyze)
        actions.addWidget(self.analyze_button)
        upload.body.addLayout(actions)
        row.addWidget(upload, 3)

        # Right: recent analyses (as many as fit) and the intended use.
        side = QVBoxLayout()
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(Space.L)
        recent = Card("Recent analyses", padding=Space.L, spacing=Space.M)
        self.view_all = link_button("View all")
        self.view_all.clicked.connect(lambda: self.navigate.emit("history"))
        recent.add_header_widget(self.view_all)
        self.recent = RecentList()
        self.recent.opened.connect(lambda rid: self.c.open_saved(rid, "workspace"))
        recent.body.addWidget(self.recent, 1)
        self.recent_empty = label("No analyses yet. Every analysis you run is saved here.", "secondary")
        self.recent_empty.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        recent.body.addWidget(self.recent_empty, 1)
        side.addWidget(recent, 1)
        guide = Card("Before you start", padding=Space.L, spacing=Space.S)
        for icon_name, text in GUIDANCE:
            line = QHBoxLayout()
            line.setSpacing(Space.S)
            ic = QLabel()
            ic.setPixmap(icons.pixmap(icon_name, Color.PRIMARY, 16, 2.0))
            ic.setFixedSize(16, 18)
            line.addWidget(ic, 0, Qt.AlignmentFlag.AlignTop)
            line.addWidget(label(text, "secondary"), 1)
            guide.body.addLayout(line)
        side.addWidget(guide)
        side_box = QWidget()
        side_box.setLayout(side)
        side_box.setMinimumWidth(280)
        row.addWidget(side_box, 2)
        self.body.addLayout(row, 1)

        controller.modelsChanged.connect(self.update_state)
        controller.busyChanged.connect(self.update_state)
        controller.resultChanged.connect(self.update_state)
        controller.historyChanged.connect(self.refresh_recent)
        controller.mainModelChanged.connect(self._sync_model)
        self._sync_model()
        self.update_state()
        self.refresh_recent()

    def on_shown(self) -> None:
        self.update_state()

    # -- model choice ---------------------------------------------------------------------------
    def _model_chosen(self, index: int) -> None:
        key = self.model_select.itemData(index)
        if key:
            self.c.set_main_model(key)

    def _sync_model(self) -> None:
        index = self.model_select.findData(self.c.settings.main_model)
        if index >= 0 and index != self.model_select.currentIndex():
            self.model_select.blockSignals(True)
            self.model_select.setCurrentIndex(index)
            self.model_select.blockSignals(False)

    # -- recent analyses ------------------------------------------------------------------------
    def refresh_recent(self) -> None:
        h = self.c.history
        dpr = self.devicePixelRatioF() or 1.0
        records = h.list(limit=RECENT_LIMIT)
        self.recent.set_records([(rec, record_thumbnail(h, rec, THUMB, dpr)) for rec in records])
        self.recent.setVisible(bool(records))
        self.recent_empty.setVisible(not records)
        self.view_all.setVisible(bool(records))

    # -- actions --------------------------------------------------------------------------------
    def browse(self) -> None:
        path = dialogs.open_image_path(self, self.c.settings.last_directory)
        if path:
            self.c.settings.last_directory = str(Path(path).parent)
            self.load_file(path)

    def load_file(self, path: str) -> None:
        """Validate ``path`` in the background and show its preview and summary."""
        self.loading_path = path
        self.image = None
        self.validation.set_message(f"Checking <b>{escape(Path(path).name)}</b>…", "info")
        self.validation.show()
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
        colour = "colour, analysed in grayscale" if img.was_color else "grayscale"
        self.file_name.setText(img.file_name)
        self.file_meta.setText(f"{img.width} × {img.height} px · {img.format} · {colour} · "
                               f"{human_bytes(img.file_size)}")
        self.file_strip.show()
        self.validation.set_message("The image was read successfully and is ready to analyse.", "success")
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
        self.file_name.setText(Path(path).name)
        self.file_meta.setText("")
        self.file_strip.show()
        self.validation.set_message(f"<b>This file cannot be analysed.</b> {escape(message)}", "danger")
        self.warnings.hide()
        self.update_state()

    def analyze(self) -> None:
        if self.image is not None and self.analyze_button.isEnabled() and self.c.analyze(self.image):
            self.update_state()

    def update_state(self, *_args) -> None:
        busy = self.c.busy
        engine = self.c.engine_state
        if engine == "failed":
            hint = "Analysis is unavailable: the analysis engine could not be started."
        elif engine == "starting":
            hint = "Preparing the analysis engine…"
        elif self.loading_path is not None:
            hint = "Checking the file…"
        elif busy and self.image is not None:
            hint = "Analysing… this usually takes a few seconds."
        elif self.image is None:
            hint = "Choose a different file." if self.validation.isVisibleTo(self) else ""
        else:
            hint = ""
        self.state_hint.setText(hint)
        self.state_hint.setVisible(bool(hint))
        has_selection = self.image is not None or self.loading_path is not None or self.validation.isVisibleTo(self)
        self.choose_button.setVisible(has_selection)
        self.progress.setVisible(busy and (self.loading_path is not None or self.image is not None))
        self.analyze_button.setEnabled(self.image is not None and self.c.analysis_ready and not busy)
        self.drop.browse.setEnabled(not busy)
        self.choose_button.setEnabled(not busy)
        self.model_select.setEnabled(not busy)
        for i in range(self.model_select.count()):
            key = self.model_select.itemData(i)
            failed = engine != "starting" and not self.c.model_ready(key)
            self.model_select.setItemText(i, model_choice_text(key) + ("  (unavailable)" if failed else ""))
        self.drop.setAcceptDrops(not busy)
        self.current_button.setVisible(self.c.result is not None)
