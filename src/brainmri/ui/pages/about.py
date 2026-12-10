"""About: purpose, models, training data, licences, the research disclaimer, and settings."""
from __future__ import annotations

from html import escape

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QHBoxLayout, QWidget

from brainmri import APP_NAME, __version__
from brainmri.core.device import cuda_available
from brainmri.core.model_specs import MODEL_SPECS
from brainmri.ui.controller import AppController, ModelState
from brainmri.ui.format import grouped_hash
from brainmri.ui.theme import Space
from brainmri.ui.widgets.basic import Banner, Card, ElidedLabel, SegmentedControl, button, label
from brainmri.ui.widgets.data import DataTable, InfoGrid
from brainmri.ui.widgets.layouts import FlowLayout, ResponsiveGridLayout
from brainmri.ui.widgets.page import Page

PURPOSE = ("BrainMRI AI classifies a single 2-D brain MRI slice into one of four classes — glioma, meningioma, "
           "no tumour or pituitary tumour — with a fine-tuned ConvNeXt V2 Tiny network, compares it with a "
           "ResNet-50 baseline, and visualises the evidence with Grad-CAM. It is intended for academic research "
           "and teaching about medical image classification and its limits.")

LICENSING = (
    "<p><b>Application code:</b> MIT License.</p>"
    "<p><b>ConvNeXt V2 Tiny weights:</b> fine-tuned from Meta's ConvNeXt V2 ImageNet weights, which are released "
    "under CC BY-NC 4.0; the fine-tuned weights are therefore distributed under <b>CC BY-NC 4.0 — "
    "non-commercial use only</b>.</p>"
    "<p><b>ResNet-50 weights:</b> fine-tuned from the torchvision ImageNet weights (BSD 3-Clause).</p>"
    "<p>Third-party libraries keep their own licences (see the licence notices shipped with the application).</p>")

DISCLAIMER = (
    "<ul style='margin-left:-24px'>"
    "<li>This software is <b>not a medical device</b> and has not been clinically validated or approved by any "
    "regulator.</li>"
    "<li>It is <b>not a substitute for radiological interpretation</b> by a qualified professional.</li>"
    "<li>Confidence values are softmax scores and are <b>not calibrated clinical probabilities</b>.</li>"
    "<li>The models may fail on images from other scanners, acquisition protocols, populations or "
    "preprocessing, and on images that are not brain MRI slices — the application cannot detect this.</li>"
    "<li>Results <b>must not be used for clinical decisions</b> about any patient.</li>"
    "<li>Grad-CAM maps show which regions raised a class score; they <b>do not prove the model's reasoning</b> or "
    "clinical validity.</li></ul>")

CUDA_NOTE = ("The packaged Windows build ships a CPU-only PyTorch, so it always runs on the CPU. To use an NVIDIA "
             "GPU, run the application from source with a CUDA build of PyTorch.")


class AboutPage(Page):
    key = "about"

    def __init__(self, controller: AppController, parent: QWidget | None = None):
        super().__init__(f"About {APP_NAME}", f"Version {__version__} · research and education use only", parent)
        self.c = controller
        self._cuda = cuda_available()
        self.body.addWidget(Banner("<b>Research use only.</b> Not a medical device. Results must not be used for "
                                   "clinical decisions.", "warning"))

        top = ResponsiveGridLayout(min_column_width=380, max_columns=2)
        purpose = Card("Purpose")
        purpose.body.addWidget(label(PURPOSE, "body"))
        purpose.body.addStretch(1)
        lic = Card("Licensing")
        lic.body.addWidget(label(LICENSING, "body", rich=True))
        top.addWidget(purpose)
        top.addWidget(lic)
        self.body.addLayout(top)

        models = Card("Models", "Both checkpoints come from one training run per model (seed 42)")
        self.model_table = DataTable(["Model", "Role", "Architecture (timm tag)", "Selected epoch", "Max epochs"],
                                     stretch=[3, 2, 5, 2, 2], numeric_from=3)
        models.body.addWidget(self.model_table)
        self.hashes = InfoGrid(key_width=170)
        models.body.addWidget(self.hashes)
        self.body.addWidget(models)

        data = ResponsiveGridLayout(min_column_width=380, max_columns=2)
        training = Card("Training summary", "From the original project's provenance record")
        self.training = InfoGrid(key_width=110)
        training.body.addWidget(self.training)
        datasets = Card("Datasets", "Public Kaggle collections, de-duplicated before splitting")
        self.datasets = DataTable(["Dataset", "Files", "Licence"], stretch=[5, 1, 3], numeric_from=1)
        datasets.body.addWidget(self.datasets)
        self.dataset_note = label("", "muted")
        datasets.body.addWidget(self.dataset_note)
        datasets.body.addStretch(1)
        data.addWidget(training)
        data.addWidget(datasets)
        self.body.addLayout(data)

        disclaimer = Card("Research disclaimer")
        disclaimer.body.addWidget(label(DISCLAIMER, "body", rich=True))
        self.body.addWidget(disclaimer)

        self._build_settings()
        self.finish()
        controller.modelsChanged.connect(self.refresh)
        controller.evaluationChanged.connect(self.refresh)
        controller.busyChanged.connect(self._update_settings)
        self.refresh()

    def _build_settings(self) -> None:
        card = Card("Settings")
        card.body.addWidget(label("INFERENCE DEVICE", "caption", wrap=False))
        row = QHBoxLayout()
        row.setSpacing(Space.M)
        self.device_select = SegmentedControl([("auto", "Auto"), ("cpu", "CPU"), ("cuda", "CUDA")],
                                              self.c.settings.device_preference)
        self.device_select.changed.connect(lambda _k: self._update_settings())
        row.addWidget(self.device_select)
        self.apply_button = button("Apply and reload models", variant="primary", icon_name="refresh")
        self.apply_button.clicked.connect(self.apply_device)
        row.addWidget(self.apply_button)
        row.addStretch(1)
        card.body.addLayout(row)
        self.device_info = InfoGrid(key_width=150)
        card.body.addWidget(self.device_info)
        self.device_note = Banner("", "warning")
        self.device_note.hide()
        card.body.addWidget(self.device_note)
        card.body.addWidget(label(CUDA_NOTE, "muted"))
        card.body.addSpacing(Space.S)
        card.body.addWidget(label("FILES", "caption", wrap=False))
        log_dir = self.c.log_file.parent if self.c.log_file else self.c.data_dir
        for caption, path in (("Log file", str(self.c.log_file or "—")), ("Data folder", str(self.c.data_dir)),
                              ("Settings file", str(self.c.settings.path))):
            line = QHBoxLayout()
            line.setSpacing(Space.L)
            key = label(caption, "key", wrap=False)
            key.setFixedWidth(150)
            line.addWidget(key)
            line.addWidget(ElidedLabel(path, "value"), 1)
            card.body.addLayout(line)
        actions = FlowLayout(h_spacing=Space.S)
        open_logs = button("Open log folder", icon_name="folder")
        open_logs.clicked.connect(lambda: self._open(str(log_dir)))
        open_data = button("Open data folder", icon_name="folder")
        open_data.clicked.connect(lambda: self._open(str(self.c.data_dir)))
        actions.addWidget(open_logs)
        actions.addWidget(open_data)
        card.body.addLayout(actions)
        self.body.addWidget(card)

    def _open(self, path: str) -> None:
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(path)):
            self.c.errorOccurred.emit("Open folder", f"The folder could not be opened: {path}")

    def apply_device(self) -> None:
        self.c.change_device(self.device_select.current())
        self._update_settings()

    def _update_settings(self, *_args) -> None:
        changed = self.device_select.current() != self.c.settings.device_preference
        self.apply_button.setEnabled(not self.c.busy and not self.c.models_loading and
                                     (changed or self.c.models[next(iter(self.c.models))].state is ModelState.FAILED))
        dev = self.c.device
        self.device_info.set_rows([
            ("Saved preference", self.c.settings.device_preference.upper()),
            ("Active device", dev.label if dev else ("loading…" if self.c.models_loading else "—")),
            ("CUDA available", "Yes" if self._cuda else "No (CPU only)")])
        note = dev.note if dev else ""
        self.device_note.setVisible(bool(note))
        if note:
            self.device_note.set_message(escape(note), "warning")

    def refresh(self) -> None:
        b = self.c.evaluation
        rows, hashes = [], []
        for key, st in self.c.models.items():
            spec = MODEL_SPECS[key]
            ev = b.models.get(key) if b else None
            epoch = str(ev.saved_metrics.get("best_epoch", "—")) if ev else "—"
            max_epochs = str(ev.train_config.get("epochs", "—")) if ev else "—"
            rows.append([spec.display_name, spec.role.capitalize(), spec.timm_name, epoch, max_epochs])
            if st.model is not None:
                hashes.append((f"{spec.display_name} SHA-256", grouped_hash(st.model.sha256) + "  (verified at load)"))
            else:
                state = "loading…" if st.state is ModelState.LOADING else (st.error or "not loaded")
                hashes.append((f"{spec.display_name} SHA-256", state))
        self.model_table.set_rows(rows)
        self.hashes.set_rows(hashes)
        if b is not None:
            prov = b.provenance
            self.training.set_rows([(k.replace("_", " ").capitalize(), str(v))
                                    for k, v in prov.get("training", {}).items()])
            self.datasets.set_rows([[d.get("kaggle", "?"), str(d.get("files", "?")), d.get("license", "?")]
                                    for d in prov.get("datasets", [])])
            self.dataset_note.setText(f"{prov.get('files_total', '?')} files in total; "
                                      f"{prov.get('unique_images', '?')} unique images after exact and "
                                      "near-duplicate removal.")
        self._update_settings()
