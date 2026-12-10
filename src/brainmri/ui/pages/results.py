"""Results: prediction of the primary model, class probabilities, timings, images and actions."""
from __future__ import annotations

from html import escape

from PySide6.QtWidgets import QStackedWidget, QVBoxLayout, QWidget

from brainmri.core.labels import display_name, display_names
from brainmri.core.model_specs import MODEL_SPECS, PRIMARY_KEY
from brainmri.ui import dialogs
from brainmri.ui.controller import AppController, CamView
from brainmri.ui.format import local_time, pct
from brainmri.ui.theme import Space
from brainmri.ui.widgets.basic import Banner, Card, EmptyState, Pill, button, label
from brainmri.ui.widgets.data import InfoGrid, ProbabilityBars
from brainmri.ui.widgets.image_view import ImageView
from brainmri.ui.widgets.layouts import FlowLayout, ResponsiveGridLayout
from brainmri.ui.widgets.page import Page

DISCLAIMER = ("Not a diagnosis. These are outputs of research models trained on public datasets. The confidence "
              "is a softmax score, not a calibrated clinical probability, and the models can be wrong — "
              "particularly on images from other scanners, protocols or populations, or on images that are not "
              "brain MRI slices.")


def report_file_name(image_name: str, record_id: int | None) -> str:
    stem = image_name.rsplit(".", 1)[0] or "analysis"
    return f"BrainMRI_report_{stem}{f'_{record_id}' if record_id else ''}.pdf"


class ResultsPage(Page):
    key = "results"

    def __init__(self, controller: AppController, parent: QWidget | None = None):
        super().__init__("Results", "Prediction for the current image (primary model: ConvNeXt V2 Tiny).", parent)
        self.c = controller
        self._cam_request = 0
        self.stack = QStackedWidget()
        self.empty = EmptyState("results", "No analysis yet",
                                "Run a new analysis or open a saved one from History to see results here.",
                                "New analysis")
        self.empty.action.clicked.connect(lambda: self.navigate.emit("new"))
        self.stack.addWidget(self.empty)
        content = QWidget()
        lay = QVBoxLayout(content)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(Space.XL)
        self.stack.addWidget(content)
        self.body.addWidget(self.stack)

        top = ResponsiveGridLayout(min_column_width=340, max_columns=2)
        hero = Card("Predicted class", "Primary model · ConvNeXt V2 Tiny")
        self.saved_pill = Pill()
        hero.add_header_widget(self.saved_pill)
        self.predicted = label("—", "display")
        hero.body.addWidget(self.predicted)
        self.confidence = label("", "subtitle")
        hero.body.addWidget(self.confidence)
        self.timing = InfoGrid(key_width=120)
        hero.body.addWidget(self.timing)
        hero.body.addStretch(1)
        top.addWidget(hero)
        probs = Card("Class probabilities", "Softmax output of ConvNeXt V2 Tiny for all four classes")
        self.bars = ProbabilityBars()
        probs.body.addWidget(self.bars)
        probs.body.addStretch(1)
        top.addWidget(probs)
        lay.addLayout(top)

        self.warnings = Banner("", "warning")
        lay.addWidget(self.warnings)

        actions = Card("Actions", padding=Space.L)
        flow = FlowLayout(h_spacing=Space.S, v_spacing=Space.S)
        self.save_button = button("Save to history", variant="primary", icon_name="save")
        self.save_button.setToolTip("Store this result locally (Ctrl+S)")
        self.save_button.clicked.connect(self.c.save_current)
        self.pdf_button = button("Export PDF report…", icon_name="download")
        self.pdf_button.setToolTip("Write a PDF report of this analysis (Ctrl+E)")
        self.pdf_button.clicked.connect(self.export_pdf)
        self.cam_button = button("View Grad-CAM", icon_name="explain")
        self.cam_button.clicked.connect(lambda: self.navigate.emit("explain"))
        self.compare_button = button("Compare models", icon_name="compare")
        self.compare_button.clicked.connect(lambda: self.navigate.emit("compare"))
        for b in (self.save_button, self.pdf_button, self.cam_button, self.compare_button):
            flow.addWidget(b)
        actions.body.addLayout(flow)
        lay.addWidget(actions)

        images = ResponsiveGridLayout(min_column_width=300, max_columns=2)
        in_card = Card("Model input", "Preprocessed 256 × 256 grayscale image (resized to 224 × 224 for the models)")
        self.input_view = ImageView("No image", max_height=420)
        in_card.body.addWidget(self.input_view)
        cam_card = Card("Grad-CAM", "Regions that raised the predicted class score (40% overlay)")
        self.cam_view = ImageView("Computing Grad-CAM…", max_height=420)
        cam_card.body.addWidget(self.cam_view)
        images.addWidget(in_card)
        images.addWidget(cam_card)
        lay.addLayout(images)

        lay.addWidget(Banner(DISCLAIMER, "info"))
        self.finish()

        controller.resultChanged.connect(self.refresh)
        controller.busyChanged.connect(self._update_buttons)
        controller.modelsChanged.connect(self._request_cam)
        self.refresh()

    def refresh(self) -> None:
        r = self.c.result
        self.stack.setCurrentIndex(0 if r is None else 1)
        if r is None:
            return
        p = r.primary
        self.predicted.setText(display_name(p.predicted_index))
        self.confidence.setText(f"{pct(p.confidence)} softmax confidence")
        self.timing.set_rows([
            ("Image", r.image.file_name), ("Analysed", local_time(r.created_at, seconds=True)),
            ("Inference time", f"{p.inference_ms:.0f} ms"), ("Preprocessing", f"{p.preprocess_ms:.0f} ms"),
            ("Device", r.device_label or p.device)])
        self.bars.set_values(list(zip(display_names(), p.probabilities, strict=True)), p.predicted_index)
        self.warnings.setVisible(bool(r.image.warnings))
        self.warnings.set_message("<b>Input warnings:</b> " + " ".join(escape(w) for w in r.image.warnings), "warning")
        self.input_view.set_image(r.image.gray256)
        if r.record_id is None:
            self.saved_pill.set_state("Not saved", "neutral")
        else:
            self.saved_pill.set_state(f"Saved · #{r.record_id}", "success")
        self.cam_view.set_image(None, "Computing Grad-CAM…")
        self._update_buttons()
        self._request_cam()

    def _request_cam(self) -> None:
        r = self.c.result
        if r is None:
            return
        target = r.primary.predicted_index
        self._cam_request += 1
        token = self._cam_request
        cached = r.gradcams.get((PRIMARY_KEY, target))
        if not self.c.model_ready(PRIMARY_KEY) and cached is None:
            self.cam_view.set_image(None, f"Grad-CAM is available once {MODEL_SPECS[PRIMARY_KEY].display_name} "
                                          "has loaded.")
            return
        self.c.render_cam(r, PRIMARY_KEY, target, 0.4, None, False,
                          lambda view, t=token, res=r: self._cam_ready(t, res, view),
                          lambda msg: self.cam_view.set_image(None, f"Grad-CAM unavailable: {msg}"))

    def _cam_ready(self, token: int, result, view: CamView) -> None:
        if token == self._cam_request and result is self.c.result:
            self.cam_view.set_image(view.overlay_input)

    def _update_buttons(self, *_args) -> None:
        r = self.c.result
        busy = self.c.busy
        saved = r is not None and r.record_id is not None
        self.save_button.setEnabled(r is not None and not saved and not busy and self.c.service is not None)
        self.save_button.setText(f"Saved as #{r.record_id}" if saved else "Save to history")
        self.pdf_button.setEnabled(r is not None and not busy and self.c.primary_ready)

    def export_pdf(self) -> None:
        r = self.c.result
        if r is None:
            return
        path = dialogs.save_path(self, "Export PDF report", report_file_name(r.image.file_name, r.record_id),
                                 "PDF (*.pdf)")
        if path:
            self.c.export_pdf(path)

    def probabilities(self) -> list[float]:
        """Displayed probabilities in class order (used by tests and the smoke run)."""
        return [v for _, v in self.bars.values()]

    def predicted_text(self) -> str:
        return self.predicted.text()

