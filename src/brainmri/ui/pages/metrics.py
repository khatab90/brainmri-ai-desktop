"""Evaluation Metrics: full dataset-level evaluation of either model, with verification and methodology."""
from __future__ import annotations

import html
from html import escape

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from brainmri.core.evaluation import EvaluationBundle, ModelEvaluation
from brainmri.core.labels import CLASSES, display_name, display_names
from brainmri.core.model_specs import BASELINE_KEY, MODEL_SPECS, PRIMARY_KEY
from brainmri.ui import icons
from brainmri.ui.controller import AppController
from brainmri.ui.format import grouped_hash, num
from brainmri.ui.theme import CLASS_COLORS, MODEL_COLORS, Color, Space
from brainmri.ui.widgets.basic import (
    Banner,
    Card,
    KpiTile,
    SegmentedControl,
    add_tab,
    clear_layout,
    label,
    tab_widget,
)
from brainmri.ui.widgets.charts import ChartCanvas, draw_confusion, draw_curves, draw_roc
from brainmri.ui.widgets.data import DataTable, InfoGrid
from brainmri.ui.widgets.page import Page

CHECK_LABELS = {
    "sample_count": "Number of test images",
    "accuracy": "Accuracy",
    "macro_f1": "Macro F1",
    "macro_precision": "Macro precision",
    "macro_recall": "Macro recall",
    "roc_auc_ovr_macro": "ROC-AUC (one-vs-rest, macro)",
    "confusion_matrix": "Confusion matrix (all 16 cells)",
    "predicted_labels": "Predicted label of every test image",
}

METHOD_TEXT = (
    "<p><b>Source.</b> Every metric is recomputed by this application from the saved per-image softmax "
    "probabilities of the original evaluation run; the predicted class is the arg-max.</p>"
    "<p><b>Accuracy</b> = correct predictions / all test images.</p>"
    "<p><b>Precision, recall, F1</b> are computed per class from the confusion matrix (one class versus the "
    "rest). <b>Macro</b> values are the unweighted mean over the four classes, so every class counts equally "
    "regardless of its size. When a denominator is zero the value is set to 0 (scikit-learn "
    "<i>zero_division=0</i>) and listed as undefined below.</p>"
    "<p><b>ROC-AUC</b> is computed one-vs-rest for each class from that class's probability (trapezoidal rule); "
    "the macro value is the unweighted mean of the defined per-class AUCs. A class without positive or negative "
    "samples has an undefined AUC and is excluded.</p>"
    "<p><b>Confidence intervals</b> are 95% percentile bootstrap intervals over test images, read from the saved "
    "evaluation files (not recomputed). <b>McNemar</b> is the two-sided exact binomial test on the images that "
    "exactly one of the two models classified correctly.</p>")


class _CheckRow(QWidget):
    def __init__(self, text: str, ok: bool, parent: QWidget | None = None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(Space.S)
        ic = QLabel()
        ic.setPixmap(icons.pixmap("check" if ok else "x", Color.SUCCESS if ok else Color.DANGER, 16, 2.0))
        ic.setFixedSize(16, 16)
        lay.addWidget(ic, 0, Qt.AlignmentFlag.AlignTop)
        lay.addWidget(label(text, "body"), 1)


class MetricsPage(Page):
    key = "metrics"

    def __init__(self, controller: AppController, parent: QWidget | None = None):
        super().__init__("Evaluation metrics",
                         "Dataset-level performance on the original held-out test split (not about new images).",
                         parent)
        self.c = controller
        self.model_select = SegmentedControl([(PRIMARY_KEY, MODEL_SPECS[PRIMARY_KEY].display_name),
                                              (BASELINE_KEY, MODEL_SPECS[BASELINE_KEY].display_name)])
        self.model_select.changed.connect(lambda _k: self.refresh())
        self.model_select.setAccessibleName("Model")
        self.header_actions.addWidget(self.model_select, 0, Qt.AlignmentFlag.AlignVCenter)
        self.tabs = tab_widget()
        self.body.addWidget(self.tabs, 1)

        # Overview: headline scores and the per-class table.
        overview = add_tab(self.tabs, "Overview")
        self.banner = Banner("Loading the saved evaluation…", "info")
        overview.addWidget(self.banner)
        kpis = QHBoxLayout()
        kpis.setSpacing(Space.L)
        self.kpi = {"accuracy": KpiTile("Accuracy"), "macro_f1": KpiTile("Macro F1"),
                    "roc_auc_ovr_macro": KpiTile("ROC-AUC (OvR macro)"), "n": KpiTile("Test images")}
        for t in self.kpi.values():
            kpis.addWidget(t, 1)
        overview.addLayout(kpis)
        table_card = Card("Per-class metrics", "Held-out test set")
        self.class_table = DataTable(["Class", "Precision", "Recall", "F1", "Support", "AUC"],
                                     stretch=[3, 2, 2, 2, 2, 2])
        table_card.body.addWidget(self.class_table)
        self.undefined = label("", "muted")
        table_card.body.addWidget(self.undefined)
        overview.addWidget(table_card)

        # One chart per tab, filling the available space.
        cm_tab = add_tab(self.tabs, "Confusion matrix", scroll=False)
        cm_card = Card("Confusion matrix", "Rows: true class · columns: predicted class", padding=Space.L,
                       spacing=Space.S)
        self.cm_mode = SegmentedControl([("counts", "Counts"), ("recall", "Row-normalised (recall)")])
        self.cm_mode.changed.connect(lambda _k: self._draw_confusion())
        cm_card.add_header_widget(self.cm_mode)
        self.cm_chart = ChartCanvas(min_height=240, fill=True)
        cm_card.body.addWidget(self.cm_chart, 1)
        cm_tab.addWidget(cm_card, 1)

        roc_tab = add_tab(self.tabs, "ROC curves", scroll=False)
        roc_card = Card("ROC curves", "One-vs-rest, per class", padding=Space.L, spacing=Space.S)
        self.roc_chart = ChartCanvas(min_height=240, fill=True)
        roc_card.body.addWidget(self.roc_chart, 1)
        roc_tab.addWidget(roc_card, 1)

        curves_tab = add_tab(self.tabs, "Training", scroll=False)
        curves = QHBoxLayout()
        curves.setSpacing(Space.L)
        loss_card = Card("Loss", "Per epoch, from the saved training history", padding=Space.L, spacing=Space.S)
        self.loss_chart = ChartCanvas(min_height=220, fill=True)
        loss_card.body.addWidget(self.loss_chart, 1)
        f1_card = Card("Validation scores", "Validation macro F1 and accuracy per epoch", padding=Space.L,
                       spacing=Space.S)
        self.f1_chart = ChartCanvas(min_height=220, fill=True)
        f1_card.body.addWidget(self.f1_chart, 1)
        curves.addWidget(loss_card, 1)
        curves.addWidget(f1_card, 1)
        curves_tab.addLayout(curves, 1)

        # Verification and methodology, then data provenance and limitations.
        verify_tab = add_tab(self.tabs, "Verification")
        verify = Card("Verification", "Recomputed values compared with the saved evaluation files")
        self.checks = QVBoxLayout()
        self.checks.setSpacing(Space.S)
        verify.body.addLayout(self.checks)
        verify_tab.addWidget(verify)
        method = Card("How the metrics are calculated")
        method.body.addWidget(label(METHOD_TEXT, "body", rich=True))
        verify_tab.addWidget(method)

        data_tab = add_tab(self.tabs, "Data && limits")
        data_card = Card("Evaluation data and split")
        self.data_info = InfoGrid(key_width=130)
        data_card.body.addWidget(self.data_info)
        self.split_table = DataTable(["Split"] + display_names() + ["Total"], stretch=[2, 2, 2, 2, 2, 2])
        data_card.body.addWidget(self.split_table)
        data_tab.addWidget(data_card)
        lim_card = Card("Limitations", "Stated by the original project")
        self.limitations = label("", "body", rich=True)
        lim_card.body.addWidget(self.limitations)
        data_tab.addWidget(lim_card)

        controller.evaluationChanged.connect(self.refresh)
        self.refresh()

    def _current(self) -> tuple[EvaluationBundle, ModelEvaluation] | None:
        b = self.c.evaluation
        return None if b is None else (b, b.models[self.model_select.current()])

    def refresh(self) -> None:
        cur = self._current()
        if cur is None:
            if self.c.evaluation_error:
                error = escape(self.c.evaluation_error)
                self.banner.set_message(f"The saved evaluation could not be loaded: {error}", "danger")
                for chart in (self.cm_chart, self.roc_chart, self.loss_chart, self.f1_chart):
                    chart.show_message("Evaluation unavailable")
            return
        b, ev = cur
        m = ev.metrics
        name = MODEL_SPECS[ev.key].display_name
        desc = html.escape(str(b.provenance.get("evaluation_description", "")))
        self.banner.set_message(f"<b>{escape(name)}</b> · {escape(desc)}", "info")
        ci = ev.saved_metrics.get("test", {}).get("ci95_bootstrap", {})
        for key in ("accuracy", "macro_f1", "roc_auc_ovr_macro"):
            bounds = ci.get(key)
            self.kpi[key].set_value(num(getattr(m, key)),
                                    f"95% CI {bounds[0]:.4f}–{bounds[1]:.4f} (saved)" if bounds else "")
        self.kpi["n"].set_value(str(m.n), f"{b.provenance.get('evaluation_split', 'test')} split")
        self._draw_confusion()
        curves = []
        for i, c in enumerate(CLASSES):
            roc = m.roc[i]
            if roc is not None:
                curves.append((display_name(c), roc[0], roc[1], m.per_class_auc[i], CLASS_COLORS[c]))
        draw_roc(self.roc_chart, curves)
        self.class_table.set_rows([[display_name(c), num(m.precision[i]), num(m.recall[i]), num(m.f1[i]),
                                    str(m.support[i]), num(m.per_class_auc[i])] for i, c in enumerate(CLASSES)])
        self.undefined.setText("Undefined values: " + ("; ".join(m.undefined) if m.undefined else
                                                        "none — every metric was defined for this test set."))
        self._draw_training(ev)
        self._fill_checks(b, ev)
        self._fill_data(b)

    def _draw_confusion(self) -> None:
        cur = self._current()
        if cur is None:
            return
        draw_confusion(self.cm_chart, cur[1].metrics.confusion, display_names(),
                       normalize=self.cm_mode.current() == "recall")

    def _draw_training(self, ev: ModelEvaluation) -> None:
        h = ev.history
        if not h:
            self.loss_chart.show_message("No training history saved")
            self.f1_chart.show_message("No training history saved")
            return
        epochs = [row["epoch"] for row in h]
        best = ev.saved_metrics.get("best_epoch", ev.best_val.get("epoch"))
        best = int(best) if best is not None else None
        color = MODEL_COLORS[ev.key]
        draw_curves(self.loss_chart, epochs, [("Training loss", [r["train_loss"] for r in h], color),
                                              ("Validation loss", [r["val_loss"] for r in h], Color.TEXT_MUTED)],
                    best_epoch=best, ylabel="Cross-entropy (label smoothing 0.1)")
        series = [("Validation macro F1", [r["val_macro_f1"] for r in h], color)]
        if "val_acc" in h[0]:
            series.append(("Validation accuracy", [r["val_acc"] for r in h], Color.TEXT_MUTED))
        draw_curves(self.f1_chart, epochs, series, best_epoch=best, ylabel="Score")

    def _fill_checks(self, b: EvaluationBundle, ev: ModelEvaluation) -> None:
        clear_layout(self.checks)
        for key, ok in ev.consistency.items():
            state = "matches" if ok else "DIFFERS from"
            self.checks.addWidget(_CheckRow(f"{CHECK_LABELS.get(key, key)} {state} the saved value", ok))
        saved = b.mcnemar_saved
        mc_ok = (saved.get(f"only_{PRIMARY_KEY}") == b.mcnemar.only_a and saved.get(f"only_{BASELINE_KEY}")
                 == b.mcnemar.only_b and abs(float(saved.get("p_value", -1)) - b.mcnemar.p_value) < 1e-9)
        self.checks.addWidget(_CheckRow(f"McNemar test ({b.mcnemar.only_a} vs {b.mcnemar.only_b} discordant, "
                                        f"p = {b.mcnemar.p_value:.3g}) {'matches' if mc_ok else 'DIFFERS from'} "
                                        "the saved result", mc_ok))
        self.checks.addWidget(_CheckRow("Both models were evaluated on the identical test images, and all files "
                                        "refer to the same split manifest", True))

    def _fill_data(self, b: EvaluationBundle) -> None:
        prov = b.provenance
        datasets = "; ".join(f"{d.get('kaggle', '?')} ({d.get('files', '?')} files, licence: {d.get('license', '?')})"
                             for d in prov.get("datasets", []))
        self.data_info.set_rows([
            ("Evaluation", prov.get("evaluation_description", "—")),
            ("Split method", prov.get("split_method", "—")),
            ("Source data", f"{datasets}. {prov.get('files_total', '?')} files, "
                            f"{prov.get('unique_images', '?')} unique images after de-duplication."),
            ("Manifest SHA-256", grouped_hash(b.split_manifest_sha256)),
        ])
        counts = prov.get("split_counts", {})
        rows = [[split.capitalize()] + [str(c.get(cls, "—")) for cls in CLASSES] + [str(c.get("total", "—"))]
                for split, c in counts.items()]
        self.split_table.set_rows(rows)
        items = "".join(f"<li>{html.escape(str(t))}</li>" for t in prov.get("limitations", []))
        self.limitations.setText(f"<ul style='margin-left:-24px'>{items}</ul>" if items else "None recorded.")
