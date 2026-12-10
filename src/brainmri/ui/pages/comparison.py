"""Model Comparison: both models on the current image, then model-level comparison on the test set."""
from __future__ import annotations

from html import escape

from PySide6.QtWidgets import QHBoxLayout, QStackedWidget, QVBoxLayout, QWidget

from brainmri.core.labels import display_name, display_names
from brainmri.core.metrics import SIGNIFICANCE_LEVEL
from brainmri.core.model_specs import BASELINE_KEY, MODEL_SPECS, PRIMARY_KEY
from brainmri.ui.controller import AppController
from brainmri.ui.format import ci, num, pct
from brainmri.ui.theme import MODEL_COLORS, Space
from brainmri.ui.widgets.basic import Banner, Card, EmptyState, KpiTile, Pill, add_tab, label, tab_widget
from brainmri.ui.widgets.charts import ChartCanvas, draw_grouped_bars
from brainmri.ui.widgets.data import DataTable
from brainmri.ui.widgets.page import Page

AGREEMENT_CAVEAT = ("Agreement does not establish correctness, and one image cannot show which model is better — "
                    "the Test set tab compares the models on held-out data.")


class ComparisonPage(Page):
    key = "compare"

    def __init__(self, controller: AppController, parent: QWidget | None = None):
        super().__init__("Model comparison", "ConvNeXt V2 Tiny (primary) versus the ResNet-50 baseline.", parent)
        self.c = controller

        self.tabs = tab_widget()
        self.body.addWidget(self.tabs, 1)

        # Tab 1: both models on the current image.
        image_tab = add_tab(self.tabs, "This image", scroll=False)
        self.stack = QStackedWidget()
        self.empty = EmptyState("compare", "No analysis yet",
                                "Analyse an image to compare both models' predictions for it.", "New analysis")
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
        image_tab.addWidget(self.stack, 1)

        tiles = QHBoxLayout()
        tiles.setSpacing(Space.L)
        self.tiles = {PRIMARY_KEY: KpiTile(MODEL_SPECS[PRIMARY_KEY].display_name),
                      BASELINE_KEY: KpiTile(MODEL_SPECS[BASELINE_KEY].display_name)}
        for t in self.tiles.values():
            tiles.addWidget(t, 1)
        agree_card = Card("Agreement", padding=Space.L, spacing=Space.S)
        self.agree_pill = Pill()
        agree_card.add_header_widget(self.agree_pill)
        agree_card.body.addWidget(label(AGREEMENT_CAVEAT, "muted"))
        tiles.addWidget(agree_card, 1)
        lay.addLayout(tiles)
        self.baseline_missing = Banner("", "warning")
        lay.addWidget(self.baseline_missing)
        chart_card = Card("Class probabilities by model", "Softmax outputs for the current image", padding=Space.L,
                          spacing=Space.S)
        self.prob_chart = ChartCanvas(min_height=160, fill=True)
        chart_card.body.addWidget(self.prob_chart, 1)
        lay.addWidget(chart_card, 1)

        # Tab 2: model-level comparison on the held-out test set.
        test_tab = add_tab(self.tabs, "Test set")
        self.eval_banner = Banner("Loading the saved evaluation…", "info")
        test_tab.addWidget(self.eval_banner)
        table_card = Card("Test-set metrics", "Point estimates recomputed from the saved per-image predictions; "
                          "95% bootstrap confidence intervals taken from the saved evaluation files.")
        self.table = DataTable(["Metric", MODEL_SPECS[PRIMARY_KEY].display_name,
                                MODEL_SPECS[BASELINE_KEY].display_name], stretch=[3, 2, 2])
        table_card.body.addWidget(self.table)
        test_tab.addWidget(table_card)
        mc_card = Card("Paired significance test", "Exact McNemar test on the same test images")
        self.mcnemar = label("", "body", rich=True)
        mc_card.body.addWidget(self.mcnemar)
        test_tab.addWidget(mc_card)

        controller.resultChanged.connect(self.refresh_result)
        controller.evaluationChanged.connect(self.refresh_evaluation)
        controller.modelsChanged.connect(self.refresh_result)
        self.refresh_result()
        self.refresh_evaluation()

    def refresh_result(self) -> None:
        r = self.c.result
        self.stack.setCurrentIndex(0 if r is None else 1)
        if r is None:
            return
        for key, tile in self.tiles.items():
            p = r.predictions.get(key)
            if p is None:
                tile.set_value("Unavailable", "This model did not produce a prediction for this analysis.")
            else:
                tile.set_value(display_name(p.predicted_index), f"{pct(p.confidence)} softmax confidence")
        agree = r.models_agree
        if agree is None:
            self.agree_pill.set_state("Not available", "neutral")
        else:
            self.agree_pill.set_state("Models agree" if agree else "Models disagree", "success" if agree else "warning")
        base = r.baseline
        if base is None:
            st = self.c.models[BASELINE_KEY]
            reason = f" Reason: {escape(st.error)}" if st.error else ""
            self.baseline_missing.set_message("The ResNet-50 baseline was not available when this image was "
                                              f"analysed, so only the primary model is shown.{reason}", "warning")
        self.baseline_missing.setVisible(base is None)
        series = [(MODEL_SPECS[k].display_name, list(p.probabilities), MODEL_COLORS[k])
                  for k, p in r.predictions.items()]
        draw_grouped_bars(self.prob_chart, display_names(), series, ylabel="Softmax probability",
                          value_fmt="{:.2f}")

    def refresh_evaluation(self) -> None:
        b = self.c.evaluation
        if b is None:
            if self.c.evaluation_error:
                error = escape(self.c.evaluation_error)
                self.eval_banner.set_message(f"The saved evaluation could not be loaded: {error}", "danger")
            return
        self.eval_banner.set_message(
            f"Original untouched test split, n = <b>{b.n_test}</b> images, identical for both models. "
            "These numbers describe the models in general, not the current image.", "info")
        a, r = b.models[PRIMARY_KEY], b.models[BASELINE_KEY]

        def ci_of(ev, name):
            return ci(ev.saved_metrics.get("test", {}).get("ci95_bootstrap", {}).get(name))

        ma, mr = a.metrics, r.metrics
        rows = [
            ["Accuracy", num(ma.accuracy), num(mr.accuracy)],
            ["Macro precision", num(ma.macro_precision), num(mr.macro_precision)],
            ["Macro recall", num(ma.macro_recall), num(mr.macro_recall)],
            ["Macro F1", num(ma.macro_f1), num(mr.macro_f1)],
            ["ROC-AUC (one-vs-rest, macro)", num(ma.roc_auc_ovr_macro), num(mr.roc_auc_ovr_macro)],
            ["Accuracy — 95% bootstrap CI (saved)", ci_of(a, "accuracy"), ci_of(r, "accuracy")],
            ["Macro F1 — 95% bootstrap CI (saved)", ci_of(a, "macro_f1"), ci_of(r, "macro_f1")],
            ["ROC-AUC — 95% bootstrap CI (saved)", ci_of(a, "roc_auc_ovr_macro"), ci_of(r, "roc_auc_ovr_macro")],
        ]
        self.table.set_rows(rows)
        mc = b.mcnemar
        significant = mc.significant()
        verdict = ("a statistically significant difference" if significant else
                   "<b>no statistically significant difference</b>")
        self.mcnemar.setText(
            f"Of the {b.n_test} test images, <b>{mc.only_a}</b> were classified correctly only by "
            f"{MODEL_SPECS[PRIMARY_KEY].display_name} and <b>{mc.only_b}</b> only by "
            f"{MODEL_SPECS[BASELINE_KEY].display_name}. Two-sided exact McNemar test: p = {mc.p_value:.3g} "
            f"(α = {SIGNIFICANCE_LEVEL}) → {verdict} between the two models on this test set.")
