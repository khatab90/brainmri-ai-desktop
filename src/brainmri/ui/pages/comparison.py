"""Model Comparison: the two analysis models side by side on the current image.

A presentation screen: each model's result and confidence, which model gives the main result (switchable here, in
New Analysis and in the analysis workspace), whether the two agree, and both models' scores for every group.
Test-set figures are deliberately not repeated here; they live on Model Performance.
"""
from __future__ import annotations

from html import escape

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QWidget

from brainmri.core.labels import display_name, display_names
from brainmri.core.model_specs import MODEL_KEYS, MODEL_SPECS, PRIMARY_KEY
from brainmri.ui.controller import AppController
from brainmri.ui.format import pct
from brainmri.ui.theme import MODEL_COLORS, Space
from brainmri.ui.widgets.basic import Card, Pill, button, label
from brainmri.ui.widgets.charts import NARROW_CHART, ChartCanvas, draw_grouped_bars
from brainmri.ui.widgets.page import Page


class ModelCard(Card):
    """One model: its result and confidence for the current image and a "use as main model" button."""

    def __init__(self, key: str, controller: AppController):
        super().__init__(MODEL_SPECS[key].display_name, "Recommended model" if key == PRIMARY_KEY else
                         "Alternative model", padding=Space.L, spacing=Space.S)
        self.key, self.c = key, controller
        # Header right: "Main result" on the main model, a "Use as main model" button on the other one.
        self.role = Pill()
        self.add_header_widget(self.role)
        self.use_button = button("Use as main model", icon_name="check",
                                 tooltip="This model gives the result; the other one becomes the second opinion.")
        self.use_button.clicked.connect(lambda: self.c.set_main_model(self.key))
        self.add_header_widget(self.use_button)
        self.body.addSpacing(Space.XS)
        row = QHBoxLayout()
        row.setSpacing(Space.M)
        swatch = QFrame()                    # the model's colour in the chart below
        swatch.setFixedSize(6, 34)
        swatch.setStyleSheet(f"background: {MODEL_COLORS[key]}; border-radius: 3px;")
        row.addWidget(swatch, 0, Qt.AlignmentFlag.AlignVCenter)
        self.result = label("—", "kpi")
        row.addWidget(self.result, 0, Qt.AlignmentFlag.AlignBottom)
        self.confidence = label("", "secondary")
        row.addWidget(self.confidence, 1, Qt.AlignmentFlag.AlignBottom)
        self.body.addLayout(row)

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


class ComparisonPage(Page):
    key = "comparison"

    def __init__(self, controller: AppController, parent: QWidget | None = None):
        super().__init__("Model Comparison", "Both models analyse every image: their results for the current image, "
                         "side by side.", parent)
        self.c = controller
        self.body.setSpacing(Space.M)

        cards = QHBoxLayout()
        cards.setSpacing(Space.M)
        self.cards = {k: ModelCard(k, controller) for k in MODEL_KEYS}
        for card in self.cards.values():
            cards.addWidget(card, 1)
        self.body.addLayout(cards)

        chart_card = Card("Scores for the current image", "Confidence of each model for every group",
                          padding=Space.L, spacing=Space.S)
        self.agree_pill = Pill()
        chart_card.add_header_widget(self.agree_pill)
        self.chart = ChartCanvas(min_height=160, fill=True)
        self._chart_narrow: bool | None = None
        self.chart.installEventFilter(self)
        chart_card.body.addWidget(self.chart, 1)
        self.body.addWidget(chart_card, 1)

        controller.resultChanged.connect(self.refresh)
        controller.modelsChanged.connect(self.refresh)
        controller.mainModelChanged.connect(self.refresh)
        controller.busyChanged.connect(self.refresh)
        self.refresh()

    def refresh(self, *_args) -> None:
        for card in self.cards.values():
            card.refresh()
        r = self.c.result
        if r is None or r.second is None:
            self.agree_pill.hide()
        else:
            agree = r.models_agree
            self.agree_pill.set_state("Models agree" if agree else "Models differ", "success" if agree else "warning")
            names = {k: MODEL_SPECS[k].display_name for k in MODEL_KEYS}
            self.agree_pill.setToolTip(
                f"Both models indicate {escape(display_name(r.main.predicted_index))}." if agree else
                " · ".join(f"{escape(names[k])}: {escape(display_name(r.predictions[k].predicted_index))}"
                           for k in MODEL_KEYS))
            self.agree_pill.show()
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
                          label_size=7.5, percent_axis=True, xrotation=30 if self._chart_narrow else 0)

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802
        if (obj is self.chart and event.type() == QEvent.Type.Resize and self.c.result is not None
                and (self.chart.width() < NARROW_CHART) != self._chart_narrow):
            self._draw_chart()
        return super().eventFilter(obj, event)
