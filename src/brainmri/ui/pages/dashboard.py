"""Dashboard: a short overview — saved analyses, last analysis, model readiness and recent activity.

Training details, checksums, load times and the full evaluation live on the Evaluation and About pages.
"""
from __future__ import annotations

from html import escape

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QProgressBar, QVBoxLayout, QWidget

from brainmri.core.labels import CLASSES, display_name
from brainmri.core.model_specs import MODEL_SPECS, PRIMARY_KEY
from brainmri.storage.history import HistoryRecord
from brainmri.ui.controller import AppController, ModelState
from brainmri.ui.format import local_time, pct
from brainmri.ui.theme import CLASS_COLORS, Space
from brainmri.ui.thumbnails import record_thumbnail
from brainmri.ui.widgets.basic import (
    Banner,
    Card,
    ElidedLabel,
    EmptyState,
    KpiTile,
    Pill,
    ScrollPanel,
    button,
    clear_layout,
    label,
    link_button,
)
from brainmri.ui.widgets.page import Page

_STATE_PILL = {ModelState.PENDING: ("Waiting", "neutral"), ModelState.LOADING: ("Loading…", "info"),
               ModelState.LOADED: ("Ready", "success"), ModelState.FAILED: ("Failed", "danger")}
RECENT_LIMIT = 8
THUMB = 44


def class_dot(class_name: str, size: int = 10) -> QFrame:
    dot = QFrame()
    dot.setFixedSize(size, size)
    dot.setStyleSheet(f"background: {CLASS_COLORS[class_name]}; border-radius: {size // 2}px; border: none;")
    return dot


class RecentRow(QFrame):
    """One saved analysis: thumbnail, predicted class and confidence, file name, time. Click to open."""

    clicked = Signal(int)

    def __init__(self, rec: HistoryRecord, thumb, parent: QWidget | None = None):
        super().__init__(parent)
        self.record_id = rec.id
        self.setProperty("row", True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(f"Open analysis #{rec.id}")
        self.setAccessibleName(f"Analysis {rec.id}: {display_name(rec.predicted_class)}")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(Space.M, Space.S, Space.L, Space.S)
        lay.setSpacing(Space.M)
        pic = QLabel()
        pic.setProperty("role", "thumb")
        pic.setFixedSize(THUMB, THUMB)
        pic.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if thumb is not None:
            pic.setPixmap(thumb)
        else:
            pic.setText("—")
            pic.setToolTip("The stored image of this analysis is missing")
        lay.addWidget(pic)
        text = QVBoxLayout()
        text.setSpacing(2)
        top = QHBoxLayout()
        top.setSpacing(Space.S)
        top.addWidget(class_dot(rec.predicted_class))
        top.addWidget(label(f"{display_name(rec.predicted_class)} · {pct(rec.confidence)}", "body", wrap=False))
        top.addStretch(1)
        text.addLayout(top)
        text.addWidget(ElidedLabel(rec.image_name, "muted"))
        lay.addLayout(text, 1)
        lay.addWidget(label(f"#{rec.id} · {local_time(rec.created_at)}", "muted", wrap=False))

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit(self.record_id)
        super().mouseReleaseEvent(event)


class _ModelRow(QWidget):
    def __init__(self, key: str, parent: QWidget | None = None):
        super().__init__(parent)
        spec = MODEL_SPECS[key]
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(Space.M)
        names = QVBoxLayout()
        names.setSpacing(0)
        names.addWidget(label(spec.display_name, "body", wrap=False))
        names.addWidget(label("Primary model" if spec.role == "primary" else "Baseline model", "muted", wrap=False))
        lay.addLayout(names, 1)
        self.pill = Pill()
        lay.addWidget(self.pill, 0, Qt.AlignmentFlag.AlignVCenter)


class DashboardPage(Page):
    key = "dashboard"

    def __init__(self, controller: AppController, parent: QWidget | None = None):
        super().__init__("Dashboard", "Overview of the analyses and models on this computer.", parent)
        self.c = controller
        self.new_button = button("New analysis", variant="primary", icon_name="new", large=True)
        self.new_button.clicked.connect(lambda: self.navigate.emit("new"))
        self.header_actions.addWidget(self.new_button, 0, Qt.AlignmentFlag.AlignVCenter)

        # -- summary tiles --------------------------------------------------------------------------
        tiles = QHBoxLayout()
        tiles.setSpacing(Space.L)
        self.tile_count = KpiTile("Saved analyses")
        self.tile_last = KpiTile("Last analysis")
        self.tile_last.value.setProperty("role", "kpi-sm")
        self.tile_models = KpiTile("Models ready")
        self.tile_accuracy = KpiTile("Test accuracy")
        for t in (self.tile_count, self.tile_last, self.tile_models, self.tile_accuracy):
            tiles.addWidget(t, 1)
        self.body.addLayout(tiles)

        # -- recent activity (left) and status (right) -------------------------------------------------
        row = QHBoxLayout()
        row.setSpacing(Space.L)
        recent = Card("Recent analyses", "Saved on this computer · click one to open it", padding=Space.L,
                      spacing=Space.M)
        self.view_all = link_button("View all in History")
        self.view_all.clicked.connect(lambda: self.navigate.emit("history"))
        recent.add_header_widget(self.view_all)
        self.recent_panel = ScrollPanel(spacing=Space.S)
        recent.body.addWidget(self.recent_panel, 1)
        row.addWidget(recent, 3)

        side_panel = ScrollPanel(spacing=Space.L)     # scrolls only if the window is very short
        side = side_panel.body
        models = Card("Models", padding=Space.L, spacing=Space.M)
        self.details_link = link_button("Evaluation details")
        self.details_link.clicked.connect(lambda: self.navigate.emit("metrics"))
        models.add_header_widget(self.details_link)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress_text = label("", "muted")
        models.body.addWidget(self.progress_text)
        models.body.addWidget(self.progress)
        self.model_rows = {k: _ModelRow(k) for k in controller.models}
        for r in self.model_rows.values():
            models.body.addWidget(r)
        self.model_error = Banner("", "danger")
        self.model_error.hide()
        models.body.addWidget(self.model_error)
        side.addWidget(models)

        classes = Card("Saved analyses by result", "Predicted class of each saved analysis", padding=Space.L,
                       spacing=Space.S)
        self.class_counts: dict[str, QLabel] = {}
        for cls in CLASSES:
            line = QHBoxLayout()
            line.setSpacing(Space.S)
            line.addWidget(class_dot(cls))
            line.addWidget(label(display_name(cls), "body", wrap=False), 1)
            n = label("0", "body", wrap=False)
            n.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.class_counts[cls] = n
            line.addWidget(n)
            classes.body.addLayout(line)
        side.addWidget(classes)
        row.addWidget(side_panel, 2)
        self.body.addLayout(row, 1)

        controller.modelsChanged.connect(self.refresh_models)
        controller.modelProgress.connect(self._on_progress)
        controller.evaluationChanged.connect(self.refresh_evaluation)
        controller.historyChanged.connect(self.refresh_history)
        self.refresh_models()
        self.refresh_evaluation()
        self.refresh_history()

    def _on_progress(self, step: int, total: int, text: str) -> None:
        self.progress.setRange(0, total)
        self.progress.setValue(step)
        self.progress_text.setText(text)

    def refresh_models(self) -> None:
        c = self.c
        loading = c.models_loading
        self.progress.setVisible(loading)
        self.progress_text.setVisible(loading)
        if loading:
            self.progress.setRange(0, 0)
            self.progress_text.setText("Loading models in the background…")
        errors = []
        for key, row in self.model_rows.items():
            st = c.models[key]
            row.pill.set_state(*_STATE_PILL[st.state])
            if st.error:
                errors.append(f"<b>{escape(st.name)}</b>: {escape(st.error)}")
        self.model_error.setVisible(bool(errors))
        if errors:
            self.model_error.set_message("<br>".join(errors), "danger")
        ready = sum(st.state is ModelState.LOADED for st in c.models.values())
        detail = "Loading…" if loading else (c.device.label if c.device else "")
        self.tile_models.set_value(f"{ready} of {len(c.models)}", detail)

    def refresh_evaluation(self) -> None:
        b = self.c.evaluation
        if b is None:
            self.tile_accuracy.set_value("—", "Evaluation unavailable" if self.c.evaluation_error else "Loading…")
            return
        m = b.models[PRIMARY_KEY].metrics
        self.tile_accuracy.set_value(f"{m.accuracy:.2%}", f"{MODEL_SPECS[PRIMARY_KEY].display_name}, "
                                     f"n = {b.n_test} test images")

    def refresh_history(self) -> None:
        h = self.c.history
        records = h.list(limit=RECENT_LIMIT)
        total = h.count()
        self.tile_count.set_value(str(total), "on this computer")
        if records:
            last = records[0]
            self.tile_last.set_value(display_name(last.predicted_class),
                                     f"{pct(last.confidence)} · {local_time(last.created_at)}")
        else:
            self.tile_last.set_value("None yet", "Analyse an image to begin")
        counts = h.class_counts()
        for cls, lab in self.class_counts.items():
            lab.setText(str(counts.get(cls, 0)))
        self.view_all.setVisible(total > 0)

        body = self.recent_panel.body
        clear_layout(body)
        if not records:
            empty = EmptyState("history", "No saved analyses yet",
                               "Analyse an image and choose “Save to history” to keep it here.", "Start a new analysis")
            empty.action.clicked.connect(lambda: self.navigate.emit("new"))
            body.addWidget(empty)
            return
        dpr = self.devicePixelRatioF() or 1.0
        for rec in records:
            row = RecentRow(rec, record_thumbnail(h, rec, THUMB, dpr))
            row.clicked.connect(lambda rid: self.c.open_saved(rid, "results"))
            body.addWidget(row)

    def on_shown(self) -> None:
        self.refresh_history()
