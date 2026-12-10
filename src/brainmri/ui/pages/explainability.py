"""Explainability: Grad-CAM for either model and any target class, over the original image when available."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QSpinBox, QStackedWidget, QVBoxLayout, QWidget

from brainmri.core.labels import CLASSES, display_name
from brainmri.core.model_specs import BASELINE_KEY, MODEL_SPECS, PRIMARY_KEY
from brainmri.ui import dialogs
from brainmri.ui.controller import AppController, CamView, OriginalImage
from brainmri.ui.theme import GRADCAM_COLORMAP, Space
from brainmri.ui.widgets.basic import (
    Banner,
    Card,
    CollapsibleSection,
    EmptyState,
    SegmentedControl,
    button,
    label,
)
from brainmri.ui.widgets.data import ColorLegend, InfoGrid
from brainmri.ui.widgets.image_view import ImageView
from brainmri.ui.widgets.layouts import FlowLayout
from brainmri.ui.widgets.page import Page

CAPTION = ("Grad-CAM shows the image regions whose features most increased the selected class score at the "
           "model's last convolutional stage (7 × 7 resolution, upsampled). It does not prove the model's "
           "reasoning or clinical validity, and a plausible-looking map does not mean the prediction is correct.")


def _field(title: str, widget: QWidget) -> QWidget:
    box = QWidget()
    lay = QVBoxLayout(box)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(Space.XS)
    lay.addWidget(label(title.upper(), "caption", wrap=False))
    lay.addWidget(widget)
    return box


class ExplainabilityPage(Page):
    key = "explain"
    viewUpdated = Signal()  # noqa: N815 - emitted after a new map/overlay is displayed

    def __init__(self, controller: AppController, parent: QWidget | None = None):
        super().__init__("Explainability (Grad-CAM)",
                         "Which image regions raised a class score, for either model.", parent)
        self.c = controller
        self._result = None
        self._original: OriginalImage | None = None
        self._request = 0
        self.view: CamView | None = None
        self.pending = False
        self._dirty = False
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(200)
        self._debounce.timeout.connect(self.request)

        self.save_button = button("Save visualization…", icon_name="download",
                                  tooltip="Save the input and overlay side by side as a PNG image")
        self.save_button.clicked.connect(self.save_visualization)
        self.header_actions.addWidget(self.save_button, 0, Qt.AlignmentFlag.AlignVCenter)

        self.stack = QStackedWidget()
        self.empty = EmptyState("explain", "Nothing to explain yet",
                                "Analyse an image first; its Grad-CAM maps will appear here.", "New analysis")
        self.empty.action.clicked.connect(lambda: self.navigate.emit("new"))
        empty_page = QWidget()
        empty_lay = QVBoxLayout(empty_page)
        empty_lay.setContentsMargins(0, 0, 0, 0)
        empty_lay.addWidget(self.empty)
        empty_lay.addStretch(1)
        self.stack.addWidget(empty_page)
        content = QWidget()
        lay = QVBoxLayout(content)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(Space.L)
        self.stack.addWidget(content)
        self.body.addWidget(self.stack, 1)

        # Toolbar: model, target class and opacity on one row (wraps on narrow windows), then the status.
        controls = Card(padding=Space.L, spacing=Space.S)
        flow = FlowLayout(h_spacing=Space.XL, v_spacing=Space.M)
        self.model_select = SegmentedControl([(PRIMARY_KEY, MODEL_SPECS[PRIMARY_KEY].display_name),
                                              (BASELINE_KEY, MODEL_SPECS[BASELINE_KEY].display_name)])
        self.model_select.changed.connect(self._model_changed)
        flow.addWidget(_field("Model", self.model_select))
        self.target = QComboBox()
        self.target.setMinimumContentsLength(16)
        self.target.setAccessibleName("Target class")
        self.target.currentIndexChanged.connect(lambda _i: self.request())
        flow.addWidget(_field("Target class", self.target))
        self.opacity = QSpinBox()
        self.opacity.setRange(0, 100)
        self.opacity.setSingleStep(10)
        self.opacity.setValue(40)
        self.opacity.setSuffix(" %")
        self.opacity.setAccessibleName("Overlay opacity")
        self.opacity.valueChanged.connect(lambda _v: self._debounce.start())
        flow.addWidget(_field("Overlay opacity", self.opacity))
        controls.body.addLayout(flow)
        self.status = label("", "muted")
        controls.body.addWidget(self.status)
        lay.addWidget(controls)

        # Original and overlay side by side, as large as the window allows (aspect ratio kept).
        views = QHBoxLayout()
        views.setSpacing(Space.L)
        self.orig_card = Card("Original image", "", padding=Space.L, spacing=Space.M)
        self.orig_view = ImageView("No image", min_height=120, fill=True)
        self.orig_card.body.addWidget(self.orig_view, 1)
        self.cam_card = Card("Grad-CAM overlay", "", padding=Space.L, spacing=Space.M)
        self.cam_view = ImageView("Computing Grad-CAM…", min_height=120, fill=True)
        self.cam_card.body.addWidget(self.cam_view, 1)
        views.addWidget(self.orig_card, 1)
        views.addWidget(self.cam_card, 1)
        lay.addLayout(views, 1)

        # Colour scale always visible; technical details on demand.
        bottom = Card(padding=Space.L, spacing=Space.S)
        scale = QHBoxLayout()
        scale.setSpacing(Space.L)
        scale.addWidget(label("Colour scale", "card-title", wrap=False))
        scale.addWidget(ColorLegend(GRADCAM_COLORMAP, "Low relevance (0)", "High relevance (1)"), 1)
        bottom.body.addLayout(scale)
        self.uniform = Banner("The map is uniform: no positive evidence for this class was found at the target "
                              "layer, so the overlay carries no spatial information.", "warning")
        self.uniform.hide()
        bottom.body.addWidget(self.uniform)
        self.details = CollapsibleSection("Details and how to read the map")
        self.info = InfoGrid(key_width=110)
        self.details.body.addWidget(self.info)
        self.details.body.addWidget(label(CAPTION, "muted"))
        bottom.body.addWidget(self.details)
        lay.addWidget(bottom)

        controller.resultChanged.connect(self._result_changed)
        controller.modelsChanged.connect(self._models_changed)
        controller.busyChanged.connect(self._update_enabled)
        self._result_changed()

    # -- state changes ----------------------------------------------------------------------------
    def _result_changed(self) -> None:
        r = self.c.result
        self.stack.setCurrentIndex(0 if r is None else 1)
        if r is self._result:
            self._update_enabled()
            return
        self._result, self._original, self.view = r, None, None
        if r is None:
            self._update_enabled()
            return
        self.model_select.set_current(PRIMARY_KEY, emit=False)
        self._fill_targets(r.primary.predicted_index)
        self._models_changed()

    def _models_changed(self) -> None:
        ok = self.c.model_ready(BASELINE_KEY)
        self.model_select.set_option_enabled(
            BASELINE_KEY, ok, "" if ok else "The ResNet-50 baseline is not loaded, so its Grad-CAM is unavailable.")
        if not ok and self.model_select.current() == BASELINE_KEY:
            self.model_select.set_current(PRIMARY_KEY, emit=False)
        if self._result is not None:
            self.request()

    def _model_changed(self, key: str) -> None:
        r = self._result
        if r is None:
            return
        pred = r.predictions.get(key)
        if pred is not None:
            self._fill_targets(pred.predicted_index)
        self.request()

    def _fill_targets(self, predicted: int) -> None:
        self.target.blockSignals(True)
        self.target.clear()
        for i, c in enumerate(CLASSES):
            self.target.addItem(display_name(c) + ("  (predicted)" if i == predicted else ""), i)
        self.target.setCurrentIndex(predicted)
        self.target.blockSignals(False)

    def _update_enabled(self, *_args) -> None:
        self.save_button.setEnabled(self.view is not None and not self.c.busy)
        self.save_button.setVisible(self._result is not None)

    # -- rendering --------------------------------------------------------------------------------
    def set_target(self, index: int) -> None:
        self.target.setCurrentIndex(index)

    def on_shown(self) -> None:
        if self._dirty:
            self.request()

    def request(self) -> None:
        """Compute/redraw the map for the current settings (deferred while the page is hidden)."""
        r = self._result
        if r is None or self.target.count() == 0:
            return
        if not self.isVisible():
            self._dirty = True
            return
        self._dirty = False
        model_key = self.model_select.current()
        target = int(self.target.currentData())
        self._request += 1
        token = self._request
        started = self.c.render_cam(r, model_key, target, self.opacity.value() / 100, self._original, True,
                                    lambda v, t=token, res=r: self._ready(t, res, v),
                                    lambda msg, t=token: self._failed(t, msg))
        if not started:
            self.pending = False
            self.status.setText(f"{MODEL_SPECS[model_key].display_name} is not loaded yet; the map will appear "
                                "when it is ready.")
            return
        self.pending = True
        self.status.setText(f"Computing Grad-CAM for {display_name(target)}…")
        self._update_enabled()

    def _ready(self, token: int, result, view: CamView) -> None:
        if token != self._request or result is not self._result:
            return
        self.pending = False
        self.view = view
        self._original = view.original
        cam = view.cam
        model_name = MODEL_SPECS[cam.model_key].display_name
        orig = view.original
        if orig is not None and orig.gray is not None and view.overlay_original is not None:
            scaled = " (shown downscaled)" if orig.downscaled else ""
            self.orig_card.set_subtitle(f"Original file, {orig.width} × {orig.height} px{scaled}")
            self.cam_card.set_subtitle(f"Overlay on the original image · {view.alpha:.0%} opacity")
            self.orig_view.set_image(orig.gray)
            self.cam_view.set_image(view.overlay_original)
        else:
            self.orig_card.set_subtitle("256 × 256 model input (the original file is not available or has changed)")
            self.cam_card.set_subtitle(f"Overlay on the 256 × 256 model input · {view.alpha:.0%} opacity")
            self.orig_view.set_image(result.image.gray256)
            self.cam_view.set_image(view.overlay_input)
        self.cam_card.title_label.setText(f"Grad-CAM overlay — {display_name(cam.target_index)}")
        self.info.set_rows([
            ("Model", model_name), ("Predicted class", f"{display_name(cam.predicted_index)} "
                                                      f"({cam.probabilities[cam.predicted_index]:.1%})"),
            ("Target class", f"{display_name(cam.target_index)} ({cam.probabilities[cam.target_index]:.1%})"),
            ("Target layer", cam.layer), ("Activations", " × ".join(str(d) for d in cam.activation_shape[1:]))])
        self.uniform.setVisible(cam.is_uniform)
        self.status.setText(f"Showing {model_name}, target class {display_name(cam.target_index)}.")
        self._update_enabled()
        self.viewUpdated.emit()

    def _failed(self, token: int, message: str) -> None:
        if token != self._request:
            return
        self.pending = False
        self.status.setText(f"Grad-CAM could not be computed: {message}")
        self.cam_view.set_image(None, "Grad-CAM unavailable")
        self._update_enabled()

    # -- export -----------------------------------------------------------------------------------
    def save_visualization(self) -> None:
        if self.view is None or self._result is None:
            return
        stem = Path(self._result.image.file_name).stem or "image"
        suggested = f"gradcam_{stem}_{self.view.cam.model_key}_{CLASSES[self.view.cam.target_index]}.png"
        path = dialogs.save_path(self, "Save Grad-CAM visualization", suggested, "PNG image (*.png)")
        if path:
            self.save_visualization_to(path)

    def save_visualization_to(self, path: str, on_done: Callable[[Path], None] | None = None) -> bool:
        if self.view is None or self._result is None:
            return False
        return self.c.export_gradcam_png(path, self._result, self.view.cam, on_done)
