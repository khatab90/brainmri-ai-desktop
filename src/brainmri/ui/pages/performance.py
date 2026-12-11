"""Model Performance: how the analysis performed on images it had never seen, in plain language.

Every figure comes from the bundled evaluation: recomputed by the application from the saved per-image outputs
and checked against the saved values. Nothing here is typed in by hand. A switch in the header shows either model
(it starts on, and follows, the main model). Technical metrics (ROC, F1, training curves, the paired test) are in
the developer diagnostics window.
"""
from __future__ import annotations

from html import escape

import numpy as np
from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QWidget

from brainmri.core.labels import CLASSES, display_name, display_names
from brainmri.core.model_specs import MODEL_KEYS, MODEL_SPECS
from brainmri.ui import icons
from brainmri.ui.controller import AppController
from brainmri.ui.theme import Color, Space
from brainmri.ui.widgets.basic import (
    Banner,
    Card,
    CollapsibleSection,
    KpiTile,
    SegmentedControl,
    clear_layout,
    label,
)
from brainmri.ui.widgets.charts import NARROW_CHART, ChartCanvas, draw_confusion
from brainmri.ui.widgets.data import DataTable
from brainmri.ui.widgets.page import Page

LIMITATIONS = (
    "Tested on public research images only; other hospitals, scanners and protocols were not tested.",
    "Slices of one patient may be among both the building and the test images, so figures may be optimistic.",
    "Groups come from the image collections' own labels, without a new clinical review.",
    "These figures describe many images, not how reliable one particular result is.",
)


def _count(n: int) -> str:
    return f"{n:,}"


class PerformancePage(Page):
    key = "performance"

    def __init__(self, controller: AppController, parent: QWidget | None = None):
        super().__init__("Model Performance", "", parent)
        self.c = controller
        self.body.setSpacing(Space.M)
        self.model_select = SegmentedControl([(k, MODEL_SPECS[k].display_name) for k in MODEL_KEYS],
                                             controller.main_key)
        self.model_select.setAccessibleName("Model shown")
        self.model_select.setToolTip("Show the test results of either model")
        self.model_select.changed.connect(self.refresh)
        self.header_actions.addWidget(self.model_select, 0, Qt.AlignmentFlag.AlignVCenter)

        self.banner = Banner("", "danger")
        self.banner.hide()
        self.body.addWidget(self.banner)

        kpis = QHBoxLayout()
        kpis.setSpacing(Space.M)
        self.kpi = {"accuracy": KpiTile("Overall accuracy"), "correct": KpiTile("Correct results"),
                    "balanced": KpiTile("Average across groups")}
        for t in self.kpi.values():
            kpis.addWidget(t, 1)
        self.body.addLayout(kpis)

        row = QHBoxLayout()
        row.setSpacing(Space.M)
        table_card = Card("Results by group", "Recognised: the group's images found · Reliable: results naming "
                          "the group that were right", padding=Space.L, spacing=Space.S)
        # One-word headers stay on one line even in the smallest window; the subtitle and tooltips explain them.
        self.class_table = DataTable(["Group", "Images", "Recognised", "Reliable"],
                                     stretch=[3, 2, 3, 3], wrap_cells=False, tooltips={
                                         2: "Share of the images of this group that got the right result",
                                         3: "Share of the results naming this group that were right"})
        table_card.body.addWidget(self.class_table)
        table_card.body.addStretch(1)
        row.addWidget(table_card, 1)
        cm_card = Card("Where mistakes happened", "Rows: actual group · diagonal: correct results",
                       padding=Space.L, spacing=Space.S)
        self.cm_chart = ChartCanvas(min_height=140, fill=True)
        self._cm: np.ndarray | None = None
        self._cm_narrow: bool | None = None
        self.cm_chart.installEventFilter(self)
        cm_card.body.addWidget(self.cm_chart, 1)
        row.addWidget(cm_card, 1)
        self.body.addLayout(row, 1)

        # What the figures do and do not show: collapsed by default, plain lines (no warning icons).
        notes = Card(padding=Space.M, spacing=Space.S)
        top = QHBoxLayout()
        top.setSpacing(Space.L)
        self.notes = CollapsibleSection("What these figures mean")
        grid = QGridLayout()
        grid.setHorizontalSpacing(Space.XL)
        grid.setVerticalSpacing(Space.XS)
        for i, text in enumerate(LIMITATIONS):
            grid.addWidget(label(f"•  {text}", "muted"), i // 2, i % 2)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        self.notes.body.addLayout(grid)
        top.addWidget(self.notes, 1)
        # The start-up check sits on the same row as the section title, to keep the page short.
        self.verified = QHBoxLayout()
        self.verified.setContentsMargins(0, 0, 0, 0)
        top.addLayout(self.verified)
        top.setAlignment(self.verified, Qt.AlignmentFlag.AlignTop)
        notes.body.addLayout(top)
        self.body.addWidget(notes)

        controller.evaluationChanged.connect(self.refresh)
        controller.mainModelChanged.connect(self._main_model_changed)
        controller.modelsChanged.connect(self.refresh)
        self.refresh()

    def _main_model_changed(self, *_args) -> None:
        self.model_select.set_current(self.c.main_key, emit=False)
        self.refresh()

    @staticmethod
    def _bullet(icon_name: str, color: str, text: str, role: str = "secondary") -> QHBoxLayout:
        line = QHBoxLayout()
        line.setSpacing(Space.S)
        ic = QLabel()
        ic.setPixmap(icons.pixmap(icon_name, color, 16, 2.0))
        ic.setFixedSize(16, 18)
        line.addWidget(ic, 0, Qt.AlignmentFlag.AlignTop)
        line.addWidget(label(text, role), 1)
        return line

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802
        if (obj is self.cm_chart and event.type() == QEvent.Type.Resize and self._cm is not None
                and (self.cm_chart.width() < NARROW_CHART) != self._cm_narrow):
            self._draw_confusion()
        return super().eventFilter(obj, event)

    def _draw_confusion(self) -> None:
        # Two-word group names go on two lines so the cells stay large; in a narrow chart the column names are
        # angled so they do not run into each other.
        names = display_names()
        wrapped = [n.replace(" ", "\n") for n in names]
        self._cm_narrow = self.cm_chart.width() < NARROW_CHART
        draw_confusion(self.cm_chart, self._cm, wrapped, xlabel="Analysis result", ylabel="Actual group",
                       colorbar=False, square=False, xrotation=30 if self._cm_narrow else 0,
                       xticklabels=names if self._cm_narrow else wrapped)

    def refresh(self, *_args) -> None:
        b = self.c.evaluation
        if b is None:
            if self.c.evaluation_error:
                self.banner.set_message("The performance figures could not be loaded: "
                                        f"{escape(self.c.evaluation_error)}", "danger")
                self.banner.show()
                self.cm_chart.show_message("Performance figures unavailable")
            return
        key = self.model_select.current() or self.c.main_key
        ev = b.models[key]
        m = ev.metrics
        cm = np.asarray(m.confusion)
        correct = int(np.trace(cm))
        self.subtitle_label.setText(f"{MODEL_SPECS[key].display_name} on {_count(m.n)} test images it "
                                    "had never seen — not about any image you analyse.")
        self.subtitle_label.show()
        self.banner.hide()
        ci = ev.saved_metrics.get("test", {}).get("ci95_bootstrap", {}).get("accuracy")
        self.kpi["accuracy"].set_value(f"{m.accuracy:.1%}",
                                       f"95% range {ci[0]:.1%} to {ci[1]:.1%}" if ci else "of all test images")
        self.kpi["correct"].set_value(f"{_count(correct)} of {_count(m.n)}", "test images")
        self.kpi["balanced"].set_value(f"{m.macro_recall:.1%}", "four groups weighted equally")
        self.class_table.set_rows([
            [display_name(c), _count(m.support[i]), f"{m.recall[i]:.1%}", f"{m.precision[i]:.1%}"]
            for i, c in enumerate(CLASSES)])
        self._cm = cm
        self._draw_confusion()
        clear_layout(self.verified)
        if ev.consistent:
            line = self._bullet("check", Color.SUCCESS, "Verified at start-up against the stored test results",
                                "secondary")
        else:
            line = self._bullet("x", Color.DANGER, "Check failed: the figures differ from the stored results (see "
                                "the log file)", "secondary")
        line.itemAt(1).widget().setWordWrap(False)     # a short line in the card header: never squeezed
        self.verified.addLayout(line)
