"""Dashboard: model status, dataset-level evaluation summary, and the most recent saved analyses."""
from __future__ import annotations

from html import escape

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QProgressBar, QVBoxLayout, QWidget

from brainmri.core.labels import display_name, display_names
from brainmri.core.model_specs import MODEL_SPECS, PRIMARY_KEY
from brainmri.storage.history import HistoryRecord
from brainmri.ui.controller import AppController, ModelState, ModelStatus
from brainmri.ui.format import local_time, num, pct, short_hash
from brainmri.ui.theme import CLASS_COLORS, MODEL_COLORS, Space
from brainmri.ui.widgets.basic import Banner, Card, ElidedLabel, EmptyState, KpiTile, Pill, button, clear_layout, label
from brainmri.ui.widgets.charts import ChartCanvas, draw_confusion, draw_grouped_bars, metric_axis_floor
from brainmri.ui.widgets.data import InfoGrid
from brainmri.ui.widgets.layouts import ResponsiveGridLayout
from brainmri.ui.widgets.page import Page

_STATE_PILL = {ModelState.PENDING: ("Waiting", "neutral"), ModelState.LOADING: ("Loading…", "info"),
               ModelState.LOADED: ("Loaded", "success"), ModelState.FAILED: ("Failed", "danger")}


class ModelCard(Card):
    def __init__(self, key: str, parent: QWidget | None = None):
        spec = MODEL_SPECS[key]
        super().__init__(spec.display_name, "Primary model" if spec.role == "primary" else "Baseline model",
                         parent=parent)
        self.pill = Pill()
        self.add_header_widget(self.pill)
        self.info = InfoGrid(key_width=110)
        self.body.addWidget(self.info)
        self.error = Banner("", "danger")
        self.error.hide()
        self.body.addWidget(self.error)

    def update_status(self, st: ModelStatus, device_label: str) -> None:
        text, kind = _STATE_PILL[st.state]
        self.pill.set_state(text, kind)
        m = st.model
        rows = [("Architecture", MODEL_SPECS[st.key].timm_name), ("Device", device_label or "—")]
        if m is not None:
            rows += [("Load time", f"{m.load_seconds:.2f} s"), ("Selected epoch", str(m.metadata.get("epoch", "—"))),
                     ("Weights SHA-256", short_hash(m.sha256, 16) + " (verified)")]
        self.info.set_rows(rows)
        self.error.setVisible(st.state is ModelState.FAILED)
        if st.error:
            self.error.set_message(escape(st.error), "danger")


class RecentRow(QFrame):
    clicked = Signal(int)

    def __init__(self, rec: HistoryRecord, parent: QWidget | None = None):
        super().__init__(parent)
        self.record_id = rec.id
        self.setProperty("row", True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(f"Open analysis #{rec.id}")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(Space.L, Space.M, Space.L, Space.M)
        lay.setSpacing(Space.M)
        dot = QFrame()
        dot.setFixedSize(10, 10)
        dot.setStyleSheet(f"background: {CLASS_COLORS[rec.predicted_class]}; border-radius: 5px; border: none;")
        lay.addWidget(dot)
        text = QVBoxLayout()
        text.setSpacing(2)
        text.addWidget(label(f"{display_name(rec.predicted_class)} · {pct(rec.confidence)}", "body", wrap=False))
        text.addWidget(ElidedLabel(rec.image_name, "muted"))
        lay.addLayout(text, 1)
        lay.addWidget(label(f"#{rec.id} · {local_time(rec.created_at)}", "muted", wrap=False))

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit(self.record_id)
        super().mouseReleaseEvent(event)


class DashboardPage(Page):
    key = "dashboard"

    def __init__(self, controller: AppController, parent: QWidget | None = None):
        super().__init__("BrainMRI AI",
                         "Research and teaching tool for four-class brain MRI tumour classification (glioma, "
                         "meningioma, no tumour, pituitary) with a ConvNeXt V2 Tiny model, a ResNet-50 baseline "
                         "and Grad-CAM explanations.", parent)
        self.c = controller
        new_btn = button("New analysis", variant="primary", icon_name="new")
        new_btn.clicked.connect(lambda: self.navigate.emit("new"))
        self.header_actions.addWidget(new_btn, 0, Qt.AlignmentFlag.AlignTop)

        self.section("Models", "Trained checkpoints bundled with the application, verified by SHA-256 at load time.")
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress_text = label("", "muted")
        self.body.addWidget(self.progress_text)
        self.body.addWidget(self.progress)
        # Wide enough for "convnextv2_tiny.fcmae_ft_in22k_in1k" on one line; narrower windows stack the cards.
        grid = ResponsiveGridLayout(min_column_width=440, max_columns=2)
        self.model_cards = {k: ModelCard(k) for k in controller.models}
        for card in self.model_cards.values():
            grid.addWidget(card)
        self.body.addLayout(grid)

        self.section("Dataset-level evaluation — held-out test set",
                     "How each model performed on the original untouched test split. These figures are about the "
                     "models, not about any image you analyse.")
        self.eval_banner = Banner("Loading the saved evaluation…", "info")
        self.body.addWidget(self.eval_banner)
        self.kpi_grid = ResponsiveGridLayout(min_column_width=340, max_columns=2)
        self.kpi_cards: dict[str, tuple[Card, list[KpiTile]]] = {}
        for key in controller.models:
            card = Card(MODEL_SPECS[key].display_name, padding=Space.L)
            tiles_layout = ResponsiveGridLayout(min_column_width=130, max_columns=3, spacing=Space.M)
            tiles = [KpiTile("Accuracy"), KpiTile("Macro F1"), KpiTile("ROC-AUC")]
            for t in tiles:
                tiles_layout.addWidget(t)
            card.body.addLayout(tiles_layout)
            self.kpi_cards[key] = (card, tiles)
            self.kpi_grid.addWidget(card)
        self.body.addLayout(self.kpi_grid)
        charts = ResponsiveGridLayout(min_column_width=380, max_columns=2)
        cm_card = Card("Confusion matrix — ConvNeXt V2 Tiny", "Rows: true class · columns: predicted class")
        self.cm_chart = ChartCanvas(aspect=0.8, max_height=480)
        cm_card.body.addWidget(self.cm_chart)
        cmp_card = Card("Model comparison", "Test-set scores of both models")
        self.cmp_chart = ChartCanvas(aspect=0.8, max_height=480)
        cmp_card.body.addWidget(self.cmp_chart)
        self.cmp_note = label("", "muted")
        cmp_card.body.addWidget(self.cmp_note)
        charts.addWidget(cm_card)
        charts.addWidget(cmp_card)
        self.body.addLayout(charts)

        self.section("Recent analyses — your new predictions",
                     "The last five analyses saved on this computer. Click one to open it.")
        self.recent_box = QVBoxLayout()
        self.recent_box.setSpacing(Space.S)
        self.body.addLayout(self.recent_box)
        self.finish()

        controller.modelsChanged.connect(self.refresh_models)
        controller.modelProgress.connect(self._on_progress)
        controller.evaluationChanged.connect(self.refresh_evaluation)
        controller.historyChanged.connect(self.refresh_recent)
        self.refresh_models()
        self.refresh_evaluation()
        self.refresh_recent()

    def _on_progress(self, step: int, total: int, text: str) -> None:
        self.progress.setRange(0, total)
        self.progress.setValue(step)
        self.progress_text.setText(text)

    def refresh_models(self) -> None:
        loading = self.c.models_loading
        self.progress.setVisible(loading)
        self.progress_text.setVisible(loading)
        if loading:
            self.progress.setRange(0, 0)
            self.progress_text.setText("Loading models in the background…")
        device = self.c.device.label if self.c.device and not loading else ""
        for key, card in self.model_cards.items():
            card.update_status(self.c.models[key], device)

    def refresh_evaluation(self) -> None:
        b = self.c.evaluation
        if b is None:
            if self.c.evaluation_error:
                error = escape(self.c.evaluation_error)
                self.eval_banner.set_message(f"The saved evaluation could not be loaded: {error}", "danger")
                for chart in (self.cm_chart, self.cmp_chart):
                    chart.show_message("Evaluation unavailable")
            return
        checks = [ok for ev in b.models.values() for ok in ev.consistency.values()]
        n_ok = sum(checks)
        consistent = n_ok == len(checks)
        status = (f"<b>{n_ok} of {len(checks)} consistency checks passed</b> (recomputed values equal the saved "
                  "values)." if consistent else
                  f"<b>Warning: only {n_ok} of {len(checks)} consistency checks passed</b> — see Evaluation Metrics.")
        split = escape(str(b.provenance.get("evaluation_split", "test")))
        self.eval_banner.set_message(
            f"Saved historical evaluation — recomputed from per-image predictions. Split: <b>{split}</b>, "
            f"n = <b>{b.n_test}</b> images. {status}", "success" if consistent else "danger")
        for key, (_card, tiles) in self.kpi_cards.items():
            m = b.models[key].metrics
            ci = b.models[key].saved_metrics.get("test", {}).get("ci95_bootstrap", {})
            vals = [m.accuracy, m.macro_f1, m.roc_auc_ovr_macro]
            names = ["accuracy", "macro_f1", "roc_auc_ovr_macro"]
            for tile, v, n in zip(tiles, vals, names, strict=True):
                bounds = ci.get(n)
                detail = f"95% CI {bounds[0]:.4f}–{bounds[1]:.4f}" if bounds else ""
                tile.set_value(num(v), detail)
        primary = b.models[PRIMARY_KEY].metrics
        draw_confusion(self.cm_chart, primary.confusion, display_names())
        metric_names = ["Accuracy", "Macro F1", "ROC-AUC"]
        series = []
        all_vals: list[float] = []
        for key, ev in b.models.items():
            vals = [ev.metrics.accuracy, ev.metrics.macro_f1, ev.metrics.roc_auc_ovr_macro or 0.0]
            all_vals += vals
            series.append((MODEL_SPECS[key].display_name, vals, MODEL_COLORS[key]))
        floor = metric_axis_floor(all_vals)
        draw_grouped_bars(self.cmp_chart, metric_names, series, ymin=floor, ymax=1.0, ylabel="Score")
        self.cmp_note.setText(f"The y-axis starts at {floor:.2f} to make the small differences visible. "
                              f"McNemar exact test p = {b.mcnemar.p_value:.3g}.")

    def refresh_recent(self) -> None:
        clear_layout(self.recent_box)
        records = self.c.history.list(limit=5)
        if not records:
            empty = EmptyState("history", "No saved analyses yet",
                               "Analyse an image and choose “Save to history” to keep it here.", "Start a new analysis")
            empty.action.clicked.connect(lambda: self.navigate.emit("new"))
            self.recent_box.addWidget(empty)
            return
        for rec in records:
            row = RecentRow(rec)
            row.clicked.connect(lambda rid: self.c.open_saved(rid, "results"))
            self.recent_box.addWidget(row)

    def on_shown(self) -> None:
        self.refresh_recent()

