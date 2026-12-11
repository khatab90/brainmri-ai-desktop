"""Developer diagnostics window (hidden shortcut Ctrl+Shift+D; not in any menu).

Everything the ordinary screens deliberately leave out lives here: model architectures and roles, checkpoint
hashes, training summaries, dataset provenance, the full evaluation of both models and their comparison.
"""
from __future__ import annotations

from PySide6.QtCore import QSize
from PySide6.QtWidgets import QDialog, QVBoxLayout, QWidget

from brainmri.core.model_specs import MODEL_SPECS
from brainmri.ui.controller import AppController, ModelState
from brainmri.ui.format import grouped_hash
from brainmri.ui.pages.comparison import ComparisonPage
from brainmri.ui.pages.metrics import MetricsPage
from brainmri.ui.theme import Space
from brainmri.ui.widgets.basic import Banner, Card, add_tab, label, tab_widget
from brainmri.ui.widgets.data import DataTable, InfoGrid


class ModelInfoPanel(QWidget):
    """Models, checksums, training summary and datasets (from the bundled provenance record)."""

    def __init__(self, controller: AppController, parent: QWidget | None = None):
        super().__init__(parent)
        self.c = controller
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        tabs = tab_widget()
        lay.addWidget(tabs)
        body = add_tab(tabs, "Models and data")
        models = Card("Models", "Both checkpoints come from one training run per model (seed 42)")
        self.model_table = DataTable(["Model", "Role", "Architecture (timm tag)", "Selected epoch", "Max epochs",
                                      "State"], stretch=[3, 2, 5, 2, 2, 2], numeric_from=3)
        models.body.addWidget(self.model_table)
        self.hashes = InfoGrid(key_width=190)
        models.body.addWidget(self.hashes)
        body.addWidget(models)
        training = Card("Training summary", "From the original project's provenance record")
        self.training = InfoGrid(key_width=130)
        training.body.addWidget(self.training)
        body.addWidget(training)
        datasets = Card("Datasets", "Public Kaggle collections, de-duplicated before splitting")
        self.datasets = DataTable(["Dataset", "Files", "Licence"], stretch=[5, 1, 3], numeric_from=1)
        datasets.body.addWidget(self.datasets)
        self.dataset_note = label("", "muted")
        datasets.body.addWidget(self.dataset_note)
        body.addWidget(datasets)
        controller.modelsChanged.connect(self.refresh)
        controller.evaluationChanged.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        b = self.c.evaluation
        rows, hashes = [], []
        for key, st in self.c.models.items():
            spec = MODEL_SPECS[key]
            ev = b.models.get(key) if b else None
            epoch = str(ev.saved_metrics.get("best_epoch", "—")) if ev else "—"
            max_epochs = str(ev.train_config.get("epochs", "—")) if ev else "—"
            rows.append([spec.display_name, spec.role.capitalize(), spec.timm_name, epoch, max_epochs, st.state])
            if st.model is not None:
                hashes.append((f"{spec.display_name} SHA-256", grouped_hash(st.model.sha256) + "  (verified at load)"))
            else:
                state = "loading…" if st.state is ModelState.LOADING else (st.error or "not loaded")
                hashes.append((f"{spec.display_name} SHA-256", state))
        self.model_table.set_rows(rows)
        self.hashes.set_rows(hashes)
        if b is not None:
            prov = b.provenance
            self.training.set_rows([(k.replace("_", " ").capitalize(), str(v))
                                    for k, v in prov.get("training", {}).items()])
            self.datasets.set_rows([[d.get("kaggle", "?"), str(d.get("files", "?")), d.get("license", "?")]
                                    for d in prov.get("datasets", [])])
            self.dataset_note.setText(f"{prov.get('files_total', '?')} files in total; "
                                      f"{prov.get('unique_images', '?')} unique images after exact and "
                                      "near-duplicate removal.")


class DiagnosticsDialog(QDialog):
    def __init__(self, controller: AppController, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Developer diagnostics")
        self.setMinimumSize(QSize(900, 600))
        self.resize(1240, 820)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(Space.L, Space.L, Space.L, Space.L)
        lay.setSpacing(Space.M)
        lay.addWidget(Banner("<b>Developer information.</b> Technical details of the models and their evaluation, "
                             "for debugging and verification. End-user screens do not show this.", "info"))
        self.tabs = tab_widget()
        lay.addWidget(self.tabs, 1)
        self.metrics = MetricsPage(controller)
        self.comparison = ComparisonPage(controller)
        self.model_info = ModelInfoPanel(controller)
        self.tabs.addTab(self.metrics, "Evaluation")
        self.tabs.addTab(self.comparison, "Model comparison")
        self.tabs.addTab(self.model_info, "Models && data")
