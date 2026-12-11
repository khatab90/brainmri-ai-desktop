"""Model Comparison: the two analysis models side by side — on the current image and on the held-out test set.

A presentation screen: the model cards show which model gives the result (switchable here, in New Analysis and in
the analysis workspace), the chart compares both models' scores for the current image, and the table and the
paired test compare them on the same 1,042 test images. All figures are recomputed from the stored per-image
results (never typed in), exactly as on Model Performance.
"""
from __future__ import annotations

from html import escape

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import QHBoxLayout, QWidget

from brainmri.core.labels import display_name, display_names
from brainmri.core.metrics import SIGNIFICANCE_LEVEL
from brainmri.core.model_specs import MODEL_KEYS, MODEL_SPECS, PRIMARY_KEY
from brainmri.ui.controller import AppController
from brainmri.ui.format import pct
from brainmri.ui.theme import MODEL_COLORS, Color, Space
from brainmri.ui.widgets.basic import Banner, Card, Pill, button, label
from brainmri.ui.widgets.charts import NARROW_CHART, ChartCanvas, draw_grouped_bars
from brainmri.ui.widgets.data import DataTable
from brainmri.ui.widgets.page import Page

ROLE_TEXT = {PRIMARY_KEY: "Recommended"}


class ModelCard(Card):
    """One model: its role, its result for the current image, its test accuracy and a "use as main" button."""

    def __init__(self, key: str, controller: AppController):
        super().__init__(MODEL_SPECS[key].display_name, padding=Space.L, spacing=Space.S)
        self.key, self.c = key, controller
        # Header right: "Main result" on the main model, a "Use as main model" button on the other one.
        self.role = Pill()
        self.add_header_widget(self.role)
        self.use_button = button("Use as main model", icon_name="check",
                                 tooltip="This model gives the result; the other one becomes the second opinion.")
        self.use_button.clicked.connect(lambda: self.c.set_main_model(self.key))
        self.add_header_widget(self.use_button)
        row = QHBoxLayout()
        row.setSpacing(Space.M)
        self.result = label("—", "kpi")
        row.addWidget(self.result, 0, Qt.AlignmentFlag.AlignBottom)
        self.confidence = label("", "secondary")
        row.addWidget(self.confidence, 1, Qt.AlignmentFlag.AlignBottom)
        self.body.addLayout(row)
        self.accuracy = label("", "muted")
        self.body.addWidget(self.accuracy)

    def refresh(self) -> None:
        main = self.key == self.c.main_key
        self.role.set_state("Main result", "success")
        self.role.setVisible(main)
        self.use_button.setVisible(not main)
        self.use_button.setEnabled(self.c.model_ready(self.key) and not self.c.busy)
        r = self.c.result
        p = r.predictions.get(self.key) if r is not None else None
        if r is None:
            self.result.setText("—")
            self.confidence.setText("no image analysed yet")
        elif p is None:
            self.result.setText("—")
            self.confidence.setText("not available for this image")
        else:
            self.result.setText(display_name(p.predicted_index))
            self.confidence.setText(f"{pct(p.confidence)} confidence")
        b = self.c.evaluation
        if b is not None and self.key in b.models:
            ev = b.models[self.key]
            ci = ev.saved_metrics.get("test", {}).get("ci95_bootstrap", {}).get("accuracy")
            ci_text = f" (95% range {pct(ci[0])}–{pct(ci[1])})" if ci else ""
            role = f"{ROLE_TEXT[self.key]} · " if self.key in ROLE_TEXT else ""
            self.accuracy.setText(f"{role}Test accuracy {pct(ev.metrics.accuracy)}{ci_text}")
        else:
            self.accuracy.setText("")


class ComparisonPage(Page):
    key = "comparison"

    def __init__(self, controller: AppController, parent: QWidget | None = None):
        super().__init__("Model Comparison", "The two analysis models side by side: on the current image and on "
                         "the same held-out test images.", parent)
        self.c = controller
        self.body.setSpacing(Space.M)

        self.banner = Banner("", "danger")
        self.banner.hide()
        self.body.addWidget(self.banner)

        cards = QHBoxLayout()
        cards.setSpacing(Space.M)
        self.cards = {k: ModelCard(k, controller) for k in MODEL_KEYS}
        for card in self.cards.values():
            cards.addWidget(card, 1)
        self.body.addLayout(cards)

        row = QHBoxLayout()
        row.setSpacing(Space.M)
        image_card = Card("Scores for the current image", "Confidence of each model for every group",
                          padding=Space.L, spacing=Space.S)
        self.chart = ChartCanvas(min_height=120, fill=True)
        self._chart_narrow: bool | None = None
        self.chart.installEventFilter(self)
        image_card.body.addWidget(self.chart, 1)
        row.addWidget(image_card, 3)
        test_card = Card("Test results", padding=Space.L, spacing=Space.S)
        self.test_card = test_card
        self.table = DataTable(["Measure", *(MODEL_SPECS[k].display_name for k in MODEL_KEYS)], stretch=[4, 3, 3],
                               wrap_cells=False, tooltips={0: "All values come from the same held-out test images"})
        test_card.body.addWidget(self.table)
        test_card.body.addStretch(1)
        row.addWidget(test_card, 2)
        self.body.addLayout(row, 1)

        verdict_card = Card("Is one model better?", padding=Space.M, spacing=Space.S)
        self.verdict = label("", "body", rich=True)
        verdict_card.body.addWidget(self.verdict)
        self.body.addWidget(verdict_card)

        controller.resultChanged.connect(self.refresh)
        controller.modelsChanged.connect(self.refresh)
        controller.mainModelChanged.connect(self.refresh)
        controller.busyChanged.connect(self.refresh)
        controller.evaluationChanged.connect(self.refresh_evaluation)
        self.refresh_evaluation()

    def refresh(self, *_args) -> None:
        for card in self.cards.values():
            card.refresh()
        self._draw_chart()

    def _draw_chart(self) -> None:
        r = self.c.result
        if r is None:
            self.chart.show_message("Analyse an image to compare both models on it.")
            return
        series = [(MODEL_SPECS[k].display_name, list(r.predictions[k].probabilities), MODEL_COLORS[k])
                  for k in MODEL_KEYS if k in r.predictions]
        self._chart_narrow = self.chart.width() < NARROW_CHART
        names = list(display_names())
        if not self._chart_narrow:
            names = [n.replace(" ", "\n") for n in names]               # two-word groups on two lines
        draw_grouped_bars(self.chart, names, series, ylabel="Confidence", value_fmt="{:.0%}",
                          label_size=7.0, percent_axis=True, xrotation=30 if self._chart_narrow else 0)

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802
        if (obj is self.chart and event.type() == QEvent.Type.Resize and self.c.result is not None
                and (self.chart.width() < NARROW_CHART) != self._chart_narrow):
            self._draw_chart()
        return super().eventFilter(obj, event)

    def refresh_evaluation(self) -> None:
        b = self.c.evaluation
        if b is None:
            if self.c.evaluation_error:
                self.banner.set_message("The test results could not be loaded: "
                                        f"{escape(self.c.evaluation_error)}", "danger")
                self.banner.show()
            self.refresh()
            return
        self.banner.hide()
        evs = [b.models[k] for k in MODEL_KEYS]
        ms = [ev.metrics for ev in evs]
        self.test_card.set_title(f"Test results · {b.n_test:,} images")
        self.test_card.setToolTip(f"The same {b.n_test:,} held-out images for both models, never used to build "
                                  "either of them")

        def row(name: str, values) -> list[str]:
            return [name, *values]

        rows = [
            row("Accuracy", [pct(m.accuracy) for m in ms]),
            row("Average across groups", [pct(m.macro_recall) for m in ms]),
            row("F1 score (average)", [pct(m.macro_f1) for m in ms]),
            row("ROC-AUC (average)", ["—" if m.roc_auc_ovr_macro is None else f"{m.roc_auc_ovr_macro:.3f}"
                                      for m in ms]),
        ]
        best = max(range(len(ms)), key=lambda i: ms[i].accuracy)
        self.table.set_rows(rows)
        mc = b.mcnemar
        a_name, b_name = (MODEL_SPECS[k].display_name for k in MODEL_KEYS)
        if mc.significant():
            verdict = (f"a statistically significant difference: {escape(MODEL_SPECS[MODEL_KEYS[best]].display_name)} "
                       "is more accurate")
        else:
            verdict = "<b>no statistically significant difference</b> — the two models perform equally well"
        self.verdict.setText(
            f"<b>{mc.only_a}</b> test images were right only with {escape(a_name)} and <b>{mc.only_b}</b> only "
            f"with {escape(b_name)}: {verdict}. <span style='color:{Color.TEXT_MUTED}'>(McNemar test, "
            f"p = {mc.p_value:.2g})</span>")
        self.verdict.setToolTip(f"Exact McNemar test on the paired results of the same {b.n_test:,} images: "
                                f"p = {mc.p_value:.3g} (significance level {SIGNIFICANCE_LEVEL}).")
        self.refresh()
