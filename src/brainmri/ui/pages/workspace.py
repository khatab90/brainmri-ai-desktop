"""Analysis workspace: one screen for the image, the result, the heatmap, the second opinion and the export.

Left: the MRI on a dark surface (image, heatmap or both side by side, over the original file when it is still
available). Right: the result, the scores for all four groups, the second opinion and the case details.
"""
from __future__ import annotations

from collections.abc import Callable
from html import escape
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QSpinBox, QStackedWidget, QVBoxLayout, QWidget

from brainmri.core.labels import CLASSES, display_name, display_names
from brainmri.core.model_specs import MODEL_SPECS, PRIMARY_KEY
from brainmri.ui import dialogs, icons
from brainmri.ui.controller import AppController, CamView, OriginalImage
from brainmri.ui.format import human_bytes, local_time, pct
from brainmri.ui.text import (
    CONFIDENCE_NOTE,
    DISCLAIMER,
    HEATMAP_NOTE,
    SECOND_OPINION_NOTE,
    report_file_name,
)
from brainmri.ui.theme import GRADCAM_COLORMAP, Color, Space
from brainmri.ui.widgets.basic import (
    Banner,
    Card,
    CollapsibleSection,
    EmptyState,
    Pill,
    ScrollPanel,
    SegmentedControl,
    button,
    label,
    link_button,
    plain_tooltip,
)
from brainmri.ui.widgets.data import ColorLegend, InfoGrid, ProbabilityBars
from brainmri.ui.widgets.image_view import ImageView
from brainmri.ui.widgets.layouts import FlowLayout
from brainmri.ui.widgets.page import Page

VIEW_MODES = (("image", "Image"), ("heatmap", "Heatmap"), ("side", "Side by side"))


def _field(title: str, widget: QWidget) -> QWidget:
    box = QWidget()
    lay = QHBoxLayout(box)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(Space.S)
    lay.addWidget(label(title, "secondary", wrap=False))
    lay.addWidget(widget)
    return box


class WorkspacePage(Page):
    key = "workspace"
    viewUpdated = Signal()  # noqa: N815 - emitted after a new heatmap is displayed

    def __init__(self, controller: AppController, parent: QWidget | None = None):
        super().__init__("Analysis result", "", parent)
        self.c = controller
        self._result = None
        self._original: OriginalImage | None = None
        self._source = PRIMARY_KEY
        self._main_key = PRIMARY_KEY
        self._request = 0
        self._dirty = False
        self.view: CamView | None = None
        self.pending = False
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(200)
        self._debounce.timeout.connect(self.request)

        self.new_button = button("New analysis", icon_name="new", tooltip="Analyse another image")
        self.new_button.clicked.connect(lambda: self.navigate.emit("new"))
        self.save_button = button("Save to history", icon_name="save")
        self.save_button.setToolTip("Keep this analysis on this computer (Ctrl+S)")
        self.save_button.clicked.connect(self.c.save_current)
        self.pdf_button = button("Export report", variant="primary", icon_name="download")
        self.pdf_button.setToolTip("Write a PDF report of this analysis (Ctrl+E)")
        self.pdf_button.clicked.connect(self.export_pdf)
        for b in (self.new_button, self.save_button, self.pdf_button):
            self.header_actions.addWidget(b, 0, Qt.AlignmentFlag.AlignVCenter)

        self.stack = QStackedWidget()
        self.empty = EmptyState("results", "No analysis open",
                                "Analyse an image, or open a saved analysis from Analysis History.", "New analysis")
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

        row.addWidget(self._build_viewer(), 5)
        row.addWidget(self._build_panel(), 4)

        controller.resultChanged.connect(self._result_changed)
        controller.modelsChanged.connect(self._models_changed)
        controller.busyChanged.connect(self._update_buttons)
        self._result_changed()

    # -- layout -----------------------------------------------------------------------------------
    def _build_viewer(self) -> QWidget:
        card = Card(padding=Space.L, spacing=Space.M)
        self.image_card = card
        top = QHBoxLayout()
        top.setSpacing(Space.M)
        self.image_mode = SegmentedControl(VIEW_MODES, "image")
        self.image_mode.setAccessibleName("View")
        self.image_mode.changed.connect(self._show_mode)
        top.addWidget(self.image_mode)
        top.addStretch(1)
        card.body.addLayout(top)
        self.heatmap_tools = QWidget()
        tools = FlowLayout(self.heatmap_tools, h_spacing=Space.L, v_spacing=Space.S)
        self.target = QComboBox()
        self.target.setMinimumContentsLength(14)
        self.target.setAccessibleName("Heatmap for")
        self.target.setToolTip("Show which regions influenced the score of this group")
        self.target.currentIndexChanged.connect(lambda _i: self.request())
        tools.addWidget(_field("Heatmap for", self.target))
        self.opacity = QSpinBox()
        self.opacity.setRange(0, 100)
        self.opacity.setSingleStep(10)
        self.opacity.setValue(40)
        self.opacity.setSuffix(" %")
        self.opacity.setAccessibleName("Heatmap opacity")
        self.opacity.valueChanged.connect(lambda _v: self._debounce.start())
        tools.addWidget(_field("Opacity", self.opacity))
        self.image_button = button("Save image…", icon_name="download",
                                   tooltip="Save the image and its heatmap side by side as a PNG file")
        self.image_button.clicked.connect(self.save_visualization)
        tools.addWidget(self.image_button)
        card.body.addWidget(self.heatmap_tools)

        views = QHBoxLayout()
        views.setSpacing(Space.S)
        self.orig_view = ImageView("No image", min_height=160, fill=True)
        self.orig_view.setAccessibleName("MRI image")
        self.cam_view = ImageView("Preparing the heatmap…", min_height=160, fill=True)
        self.cam_view.setAccessibleName("Heatmap")
        views.addWidget(self.orig_view, 1)
        views.addWidget(self.cam_view, 1)
        card.body.addLayout(views, 1)

        bottom = QHBoxLayout()
        bottom.setSpacing(Space.L)
        self.view_caption = label("", "muted")
        bottom.addWidget(self.view_caption, 1)
        self.legend = ColorLegend(GRADCAM_COLORMAP, "Less influence", "More influence")
        self.legend.setMaximumWidth(320)
        bottom.addWidget(self.legend, 1)
        card.body.addLayout(bottom)
        self.uniform = Banner("This heatmap is blank: no region stood out for the selected group, so it carries "
                              "no location information.", "warning")
        self.uniform.hide()
        card.body.addWidget(self.uniform)
        self.status = label("", "muted")
        self.status.hide()
        card.body.addWidget(self.status)
        return card

    def _build_panel(self) -> QWidget:
        panel = ScrollPanel(spacing=Space.M)
        panel.setMinimumWidth(320)

        hero = Card(padding=Space.L, spacing=2)
        top = QHBoxLayout()
        self.result_caption = label("RESULT", "caption", wrap=False)
        top.addWidget(self.result_caption)
        top.addStretch(1)
        self.saved_pill = Pill()
        top.addWidget(self.saved_pill)
        hero.body.addLayout(top)
        self.predicted = label("—", "display")
        hero.body.addWidget(self.predicted)
        self.confidence = label("", "subtitle")
        self.confidence.setToolTip(plain_tooltip(CONFIDENCE_NOTE))
        hero.body.addWidget(self.confidence)
        hero.body.addSpacing(Space.S)
        hero.body.addWidget(Banner("<b>Not a diagnosis.</b> Must be reviewed by a qualified professional.",
                                   "warning"))
        panel.body.addWidget(hero)

        scores = Card("Scores for all groups", padding=Space.L, spacing=Space.S)
        self.bars = ProbabilityBars()
        scores.body.addWidget(self.bars)
        panel.body.addWidget(scores)

        second = Card("Second opinion", padding=Space.L, spacing=Space.S)
        self.agree_pill = Pill()
        second.add_header_widget(self.agree_pill)
        line = QHBoxLayout()
        line.setSpacing(Space.S)
        self.agree_icon = QLabel()
        self.agree_icon.setFixedSize(18, 18)
        line.addWidget(self.agree_icon, 0, Qt.AlignmentFlag.AlignTop)
        self.agree_text = label("", "body")
        line.addWidget(self.agree_text, 1)
        second.body.addLayout(line)
        links = QHBoxLayout()
        links.setSpacing(Space.L)
        self.source_link = link_button("Show its heatmap", SECOND_OPINION_NOTE)
        self.source_link.clicked.connect(self._toggle_source)
        links.addWidget(self.source_link)
        self.swap_link = link_button("Use as main result", "Show this model's result as the main result. Your "
                                     "choice is kept for the next analyses (also in New Analysis).")
        self.swap_link.clicked.connect(self._swap_main)
        links.addWidget(self.swap_link)
        links.addStretch(1)
        second.body.addLayout(links)
        self.second_card = second
        panel.body.addWidget(second)

        self.warnings = Banner("", "warning")
        self.warnings.hide()
        panel.body.addWidget(self.warnings)

        details = Card(padding=Space.M, spacing=Space.S)
        self.details = CollapsibleSection("Case details and limitations")
        self.case_info = InfoGrid(key_width=110)
        self.details.body.addWidget(self.case_info)
        self.details.body.addWidget(label(DISCLAIMER, "muted"))
        details.body.addWidget(self.details)
        panel.body.addWidget(details)
        return panel

    # -- state ------------------------------------------------------------------------------------
    def _result_changed(self) -> None:
        r = self.c.result
        self.stack.setCurrentIndex(0 if r is None else 1)
        if r is None:
            self._result, self.view = None, None
            self.subtitle_label.hide()
            self._update_buttons()
            return
        new = r is not self._result
        switched = not new and r.main_key != self._main_key      # the user chose the other model as main
        self._fill_result(r)
        if new or switched:
            if new:
                self._result, self._original = r, None
                self.orig_view.set_image(r.image.gray256)
            self.view = None
            self._main_key = self._source = r.main_key
            self.cam_view.set_image(None, "Preparing the heatmap…")
            self._fill_targets(r.main.predicted_index)
            self._update_second_opinion()
            self._show_mode(self.image_mode.current())
            self.request()
        self._update_buttons()

    def _fill_result(self, r) -> None:
        p = r.main
        self.result_caption.setText(f"RESULT · {MODEL_SPECS[r.main_key].display_name}")
        saved = f" · saved as #{r.record_id}" if r.record_id is not None else ""
        self.subtitle_label.setText(f"{r.image.file_name} · analysed {local_time(r.created_at)}{saved}")
        self.subtitle_label.show()
        self.predicted.setText(display_name(p.predicted_index))
        self.confidence.setText(f"Confidence {pct(p.confidence)}")
        self.bars.set_values(list(zip(display_names(), p.probabilities, strict=True)), p.predicted_index)
        if r.record_id is None:
            self.saved_pill.set_state("Not saved", "neutral")
        else:
            self.saved_pill.set_state(f"Saved · #{r.record_id}", "success")
        self.warnings.setVisible(bool(r.image.warnings))
        self.warnings.set_message("<b>Image note:</b> " + " ".join(escape(w) for w in r.image.warnings), "warning")
        img = r.image
        rows = [("File", img.file_name), ("Image size", f"{img.width} × {img.height} px"),
                ("Analysed", local_time(r.created_at, seconds=True)),
                ("Processing time", f"{(p.inference_ms + p.preprocess_ms) / 1000:.1f} s")]
        if img.file_size:
            rows.insert(2, ("File size", human_bytes(img.file_size)))
        rows.append(("Saved", f"Analysis #{r.record_id}" if r.record_id is not None else "Not saved"))
        self.case_info.set_rows(rows)

    def _update_second_opinion(self) -> None:
        r = self._result
        if r is None:
            return
        b = r.second
        name = MODEL_SPECS[r.second_key].display_name
        self.second_card.set_title(f"Second opinion · {name}")
        if b is None:
            self.agree_pill.set_state("Not available", "neutral")
            self.agree_text.setText("The second opinion was not available for this analysis.")
            icon_name, color = "circle", Color.TEXT_MUTED
        elif r.models_agree:
            self.agree_pill.set_state("Agrees", "success")
            self.agree_text.setText(f"The second model, {name}, also indicates "
                                    f"{display_name(b.predicted_index)} ({pct(b.confidence)} confidence).")
            icon_name, color = "check", Color.SUCCESS
        else:
            self.agree_pill.set_state("Differs", "warning")
            self.agree_text.setText(f"The second model, {name}, indicates {display_name(b.predicted_index)} "
                                    f"({pct(b.confidence)} confidence) instead. Treat this result with extra "
                                    "caution.")
            icon_name, color = "alert", Color.WARNING
        self.agree_icon.setPixmap(icons.pixmap(icon_name, color, 18, 2.0))
        self.second_card.setToolTip(plain_tooltip(SECOND_OPINION_NOTE))
        self._update_source_link()

    def _update_source_link(self) -> None:
        r = self._result
        available = r is not None and r.second is not None and self.c.model_ready(r.second_key)
        self.source_link.setVisible(available)
        self.swap_link.setVisible(r is not None and r.second is not None)
        on_second = r is not None and self._source == r.second_key
        self.source_link.setText("Back to the main heatmap" if on_second else "Show its heatmap")

    def _models_changed(self) -> None:
        r = self._result
        if r is not None and self._source == r.second_key and not self.c.model_ready(r.second_key):
            self._set_source(r.main_key)
        self._update_source_link()
        if self._result is not None and self.view is None:
            self.request()
        self._update_buttons()

    def _swap_main(self) -> None:
        r = self._result
        if r is not None and r.second is not None:
            self.c.set_main_model(r.second_key)

    def _toggle_source(self) -> None:
        r = self._result
        if r is None:
            return
        self._set_source(r.main_key if self._source == r.second_key else r.second_key)
        if self.image_mode.current() == "image":
            self.image_mode.set_current("heatmap")
        self.request()

    def _set_source(self, key: str) -> None:
        self._source = key
        r = self._result
        pred = r.predictions.get(key) if r is not None else None
        if pred is not None:
            self._fill_targets(pred.predicted_index)
        self._update_source_link()

    def _fill_targets(self, predicted: int) -> None:
        self.target.blockSignals(True)
        self.target.clear()
        for i, c in enumerate(CLASSES):
            self.target.addItem(display_name(c) + ("  (result)" if i == predicted else ""), i)
        self.target.setCurrentIndex(predicted)
        self.target.blockSignals(False)

    def _show_mode(self, mode: str) -> None:
        heat = mode in ("heatmap", "side")
        self.orig_view.setVisible(mode in ("image", "side"))
        self.cam_view.setVisible(heat)
        self.heatmap_tools.setVisible(heat)
        self.legend.setVisible(heat)
        self.uniform.setVisible(heat and self.view is not None and self.view.cam.is_uniform)
        self._update_caption()

    def _update_caption(self) -> None:
        mode = self.image_mode.current()
        v, r = self.view, self._result
        if r is None:
            return
        orig = v.original if v is not None else None
        on_original = orig is not None and orig.gray is not None and v is not None and v.overlay_original is not None
        if on_original:
            scaled = ", shown reduced" if orig.downscaled else ""
            where = f"Original image, {orig.width} × {orig.height} px{scaled}"
        else:
            where = "Analysed image, 256 × 256 px"
            if v is not None and r.image.path is not None:
                where += " (the original file has moved or changed)"
        if mode == "image":
            self.view_caption.setText(where)
            self.view_caption.setToolTip("")
            return
        source = f" · {MODEL_SPECS[v.cam.model_key].display_name}" if v is not None else ""
        target = display_name(v.cam.target_index) if v is not None else ""
        self.view_caption.setText(f"{where} · heatmap for {target}{source}" if target else where)
        self.view_caption.setToolTip(plain_tooltip(HEATMAP_NOTE))

    def _update_buttons(self, *_args) -> None:
        r = self.c.result
        busy = self.c.busy
        saved = r is not None and r.record_id is not None
        for b in (self.save_button, self.pdf_button, self.new_button):
            b.setVisible(r is not None)
        self.save_button.setEnabled(r is not None and not saved and not busy and self.c.service is not None)
        self.save_button.setText(f"Saved as #{r.record_id}" if saved else "Save to history")
        self.pdf_button.setEnabled(r is not None and not busy and self.c.analysis_ready)
        self.image_button.setEnabled(self.view is not None and not busy)

    # -- heatmap ----------------------------------------------------------------------------------
    def set_target(self, index: int) -> None:
        self.target.setCurrentIndex(index)

    def on_shown(self) -> None:
        if self._dirty:
            self.request()

    def request(self) -> None:
        """Compute/redraw the heatmap for the current settings (deferred while the page is hidden)."""
        r = self._result
        if r is None or self.target.count() == 0:
            return
        if not self.isVisible():
            self._dirty = True
            return
        self._dirty = False
        target = int(self.target.currentData())
        self._request += 1
        token = self._request
        started = self.c.render_cam(r, self._source, target, self.opacity.value() / 100, self._original, True,
                                    lambda v, t=token, res=r: self._ready(t, res, v),
                                    lambda msg, t=token: self._failed(t, msg))
        if not started:
            self.pending = False
            self.cam_view.set_image(None, "The heatmap appears when the analysis engine is ready.")
            return
        self.pending = True
        self._update_buttons()

    def _ready(self, token: int, result, view: CamView) -> None:
        if token != self._request or result is not self._result:
            return
        self.pending = False
        self.view = view
        self._original = view.original
        orig = view.original
        if orig is not None and orig.gray is not None and view.overlay_original is not None:
            self.orig_view.set_image(orig.gray)
            self.cam_view.set_image(view.overlay_original)
        else:
            self.orig_view.set_image(result.image.gray256)
            self.cam_view.set_image(view.overlay_input)
        self.status.hide()
        self._show_mode(self.image_mode.current())
        self._update_buttons()
        self.viewUpdated.emit()

    def _failed(self, token: int, message: str) -> None:
        if token != self._request:
            return
        self.pending = False
        self.status.setText(f"The heatmap could not be prepared: {message}")
        self.status.show()
        self.cam_view.set_image(None, "Heatmap unavailable")
        self._update_buttons()

    # -- export -----------------------------------------------------------------------------------
    def export_pdf(self) -> None:
        r = self.c.result
        if r is None:
            return
        path = dialogs.save_path(self, "Export report", report_file_name(r.image.file_name, r.record_id),
                                 "PDF (*.pdf)")
        if path:
            self.c.export_pdf(path)

    def save_visualization(self) -> None:
        if self.view is None or self._result is None:
            return
        stem = Path(self._result.image.file_name).stem or "image"
        suggested = f"heatmap_{stem}_{CLASSES[self.view.cam.target_index]}.png"
        path = dialogs.save_path(self, "Save heatmap image", suggested, "PNG image (*.png)")
        if path:
            self.save_visualization_to(path)

    def save_visualization_to(self, path: str, on_done: Callable[[Path], None] | None = None) -> bool:
        if self.view is None or self._result is None:
            return False
        return self.c.export_gradcam_png(path, self._result, self.view.cam, on_done)

    # -- read-outs (tests and the smoke run) -------------------------------------------------------
    def probabilities(self) -> list[float]:
        return [v for _, v in self.bars.values()]

    def predicted_text(self) -> str:
        return self.predicted.text()
