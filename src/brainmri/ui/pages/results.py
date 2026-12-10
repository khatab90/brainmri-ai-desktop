"""Results: prediction of the primary model, class probabilities, timings, images and actions."""
from __future__ import annotations

from html import escape

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QStackedWidget, QVBoxLayout, QWidget

from brainmri.core.labels import display_name, display_names
from brainmri.core.model_specs import MODEL_SPECS, PRIMARY_KEY
from brainmri.ui import dialogs
from brainmri.ui.controller import AppController, CamView
from brainmri.ui.format import local_time, pct
from brainmri.ui.theme import Space
from brainmri.ui.widgets.basic import (
    Banner,
    Card,
    CollapsibleSection,
    EmptyState,
    Pill,
    ScrollPanel,
    SegmentedControl,
    button,
    divider,
    label,
)
from brainmri.ui.widgets.data import InfoGrid, ProbabilityBars
from brainmri.ui.widgets.image_view import ImageView
from brainmri.ui.widgets.layouts import FlowLayout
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
        super().__init__("Results", "Prediction of the primary model (ConvNeXt V2 Tiny) for the current image.",
                         parent)
        self.c = controller
        self._cam_request = 0
        self.save_button = button("Save to history", variant="primary", icon_name="save")
        self.save_button.setToolTip("Store this result locally (Ctrl+S)")
        self.save_button.clicked.connect(self.c.save_current)
        self.pdf_button = button("Export PDF…", icon_name="download")
        self.pdf_button.setToolTip("Write a PDF report of this analysis (Ctrl+E)")
        self.pdf_button.clicked.connect(self.export_pdf)
        for b in (self.pdf_button, self.save_button):
            self.header_actions.addWidget(b, 0, Qt.AlignmentFlag.AlignVCenter)

        self.stack = QStackedWidget()
        self.empty = EmptyState("results", "No analysis yet",
                                "Run a new analysis or open a saved one from History to see results here.",
                                "New analysis")
        self.empty.action.clicked.connect(lambda: self.navigate.emit("new"))
        empty_page = QWidget()
        empty_lay = QVBoxLayout(empty_page)
        empty_lay.setContentsMargins(0, 0, 0, 0)
        empty_lay.addWidget(self.empty)
        empty_lay.addStretch(1)
        self.stack.addWidget(empty_page)
        content = QWidget()
        row = QHBoxLayout(content)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(Space.L)
        self.stack.addWidget(content)
        self.body.addWidget(self.stack, 1)

        # Left: the image, as large as the window allows; MRI or Grad-CAM overlay.
        image_card = Card("Image", "", padding=Space.L, spacing=Space.M)
        self.image_card = image_card
        self.image_mode = SegmentedControl([("input", "MRI image"), ("cam", "Grad-CAM")], "input")
        self.image_mode.changed.connect(self._show_image_mode)
        image_card.add_header_widget(self.image_mode)
        self.views = QStackedWidget()
        self.input_view = ImageView("No image", min_height=220, fill=True)
        self.cam_view = ImageView("Computing Grad-CAM…", min_height=220, fill=True)
        self.views.addWidget(self.input_view)
        self.views.addWidget(self.cam_view)
        image_card.body.addWidget(self.views, 1)
        row.addWidget(image_card, 3)

        # Right: the prediction first; details scroll inside the panel.
        panel = ScrollPanel(spacing=Space.L)
        hero = Card("Predicted class", "ConvNeXt V2 Tiny (primary)", padding=Space.L, spacing=Space.S)
        self.saved_pill = Pill()
        hero.add_header_widget(self.saved_pill)
        self.predicted = label("—", "display")
        hero.body.addWidget(self.predicted)
        self.confidence = label("", "subtitle")
        hero.body.addWidget(self.confidence)
        hero.body.addWidget(Banner("<b>Not a diagnosis.</b> Research model output for education and research.",
                                   "warning"))
        panel.body.addWidget(hero)
        probs = Card("Class probabilities", "Softmax output for all four classes", padding=Space.L, spacing=Space.M)
        self.bars = ProbabilityBars()
        probs.body.addWidget(self.bars)
        panel.body.addWidget(probs)
        self.warnings = Banner("", "warning")
        panel.body.addWidget(self.warnings)
        more = Card("Explore", padding=Space.L, spacing=Space.M)
        flow = FlowLayout(h_spacing=Space.S, v_spacing=Space.S)
        self.cam_button = button("Explainability", icon_name="explain",
                                 tooltip="Grad-CAM for every class and both models")
        self.cam_button.clicked.connect(lambda: self.navigate.emit("explain"))
        self.compare_button = button("Compare models", icon_name="compare")
        self.compare_button.clicked.connect(lambda: self.navigate.emit("compare"))
        flow.addWidget(self.cam_button)
        flow.addWidget(self.compare_button)
        more.body.addLayout(flow)
        self.details = CollapsibleSection("Analysis details")
        self.timing = InfoGrid(key_width=110)
        self.details.body.addWidget(self.timing)
        more.body.addWidget(divider())
        more.body.addWidget(self.details)
        panel.body.addWidget(more)
        panel.body.addWidget(label(DISCLAIMER, "muted"))
        row.addWidget(panel, 2)

        controller.resultChanged.connect(self.refresh)
        controller.busyChanged.connect(self._update_buttons)
        controller.modelsChanged.connect(self._request_cam)
        self.refresh()

    def _show_image_mode(self, mode: str) -> None:
        self.views.setCurrentWidget(self.cam_view if mode == "cam" else self.input_view)
        self.image_card.set_subtitle(
            "Grad-CAM for the predicted class, 40% overlay — warmer colours raised the score more" if mode == "cam"
            else "Model input: the preprocessed 256 × 256 grayscale image")

    def refresh(self) -> None:
        r = self.c.result
        self.stack.setCurrentIndex(0 if r is None else 1)
        if r is None:
            self.subtitle_label.setText("Prediction of the primary model (ConvNeXt V2 Tiny) for the current image.")
            self._update_buttons()
            return
        p = r.primary
        saved = f" · saved as #{r.record_id}" if r.record_id is not None else ""
        self.subtitle_label.setText(f"{r.image.file_name} · analysed {local_time(r.created_at)}{saved}")
        self.predicted.setText(display_name(p.predicted_index))
        self.confidence.setText(f"{pct(p.confidence)} softmax confidence")
        self.timing.set_rows([
            ("Image", r.image.file_name), ("Analysed", local_time(r.created_at, seconds=True)),
            ("Inference time", f"{p.inference_ms:.0f} ms"), ("Preprocessing", f"{p.preprocess_ms:.0f} ms"),
            ("Device", r.device_label or p.device), ("Model", MODEL_SPECS[p.model_key].display_name)])
        self.bars.set_values(list(zip(display_names(), p.probabilities, strict=True)), p.predicted_index)
        self.warnings.setVisible(bool(r.image.warnings))
        self.warnings.set_message("<b>Input warnings:</b> " + " ".join(escape(w) for w in r.image.warnings), "warning")
        self.input_view.set_image(r.image.gray256)
        self._show_image_mode(self.image_mode.current())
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
        self.save_button.setVisible(r is not None)
        self.pdf_button.setVisible(r is not None)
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

