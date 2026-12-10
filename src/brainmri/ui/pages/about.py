"""About: what the application is, its developer, licences and disclaimer; research details in a second tab."""
from __future__ import annotations

from PySide6.QtWidgets import QWidget

from brainmri import APP_NAME, DEVELOPER, __version__
from brainmri.core.model_specs import MODEL_SPECS
from brainmri.ui.controller import AppController, ModelState
from brainmri.ui.format import grouped_hash
from brainmri.ui.widgets.basic import Banner, Card, add_tab, label, tab_widget
from brainmri.ui.widgets.data import DataTable, InfoGrid
from brainmri.ui.widgets.page import Page

PURPOSE = ("BrainMRI AI classifies a single 2-D brain MRI slice into one of four classes — glioma, meningioma, "
           "no tumour or pituitary tumour — with a fine-tuned ConvNeXt V2 Tiny network, compares it with a "
           "ResNet-50 baseline, and visualises the evidence with Grad-CAM. It is intended for academic research "
           "and teaching about medical image classification and its limits.")

LICENSING = (
    "<p><b>Application code:</b> MIT License.</p>"
    "<p><b>ConvNeXt V2 Tiny weights:</b> fine-tuned from Meta's ConvNeXt V2 ImageNet weights, which are released "
    "under CC BY-NC 4.0; the fine-tuned weights are therefore distributed under <b>CC BY-NC 4.0 — "
    "non-commercial use only</b>.</p>"
    "<p><b>ResNet-50 weights:</b> fine-tuned from the torchvision ImageNet weights (BSD 3-Clause).</p>"
    "<p>Third-party libraries keep their own licences (see the licence notices shipped with the application).</p>")

DISCLAIMER = (
    "<ul style='margin-left:-24px'>"
    "<li>This software is <b>not a medical device</b> and has not been clinically validated or approved by any "
    "regulator.</li>"
    "<li>It is <b>not a substitute for radiological interpretation</b> by a qualified professional.</li>"
    "<li>Confidence values are softmax scores and are <b>not calibrated clinical probabilities</b>.</li>"
    "<li>The models may fail on images from other scanners, acquisition protocols, populations or "
    "preprocessing, and on images that are not brain MRI slices — the application cannot detect this.</li>"
    "<li>Results <b>must not be used for clinical decisions</b> about any patient.</li>"
    "<li>Grad-CAM maps show which regions raised a class score; they <b>do not prove the model's reasoning</b> or "
    "clinical validity.</li></ul>")

SUMMARY = ("A desktop tool that classifies one 2-D brain MRI slice into glioma, meningioma, no tumour or pituitary "
           "tumour, explains the prediction with Grad-CAM and compares two trained models.")


class AboutPage(Page):
    key = "about"

    def __init__(self, controller: AppController, parent: QWidget | None = None):
        super().__init__(f"About {APP_NAME}", f"Version {__version__} · research and education use only", parent)
        self.c = controller
        self.tabs = tab_widget()
        self.body.addWidget(self.tabs, 1)

        # Overview: what the application is, who made it, licences and the disclaimer.
        overview = add_tab(self.tabs, "Overview")
        overview.addWidget(Banner("<b>Research use only.</b> Not a medical device. Results must not be used for "
                                  "clinical decisions.", "warning"))
        app = Card(APP_NAME, SUMMARY)
        self.app_info = InfoGrid([("Version", __version__), ("Developer", DEVELOPER),
                                  ("Licence", "MIT (application code) · model weights: see Licensing"),
                                  ("Intended use", "Academic research and teaching")], key_width=110)
        app.body.addWidget(self.app_info)
        overview.addWidget(app)
        purpose = Card("Purpose")
        purpose.body.addWidget(label(PURPOSE, "body"))
        overview.addWidget(purpose)
        lic = Card("Licensing")
        lic.body.addWidget(label(LICENSING, "body", rich=True))
        overview.addWidget(lic)
        disclaimer = Card("Research disclaimer")
        disclaimer.body.addWidget(label(DISCLAIMER, "body", rich=True))
        overview.addWidget(disclaimer)

        # Research information: models, checksums, training and data provenance.
        research = add_tab(self.tabs, "Research information")
        models = Card("Models", "Both checkpoints come from one training run per model (seed 42)")
        self.model_table = DataTable(["Model", "Role", "Architecture (timm tag)", "Selected epoch", "Max epochs"],
                                     stretch=[3, 2, 5, 2, 2], numeric_from=3)
        models.body.addWidget(self.model_table)
        self.hashes = InfoGrid(key_width=170)
        models.body.addWidget(self.hashes)
        research.addWidget(models)
        training = Card("Training summary", "From the original project's provenance record")
        self.training = InfoGrid(key_width=130)
        training.body.addWidget(self.training)
        research.addWidget(training)
        datasets = Card("Datasets", "Public Kaggle collections, de-duplicated before splitting")
        self.datasets = DataTable(["Dataset", "Files", "Licence"], stretch=[5, 1, 3], numeric_from=1)
        datasets.body.addWidget(self.datasets)
        self.dataset_note = label("", "muted")
        datasets.body.addWidget(self.dataset_note)
        research.addWidget(datasets)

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
            rows.append([spec.display_name, spec.role.capitalize(), spec.timm_name, epoch, max_epochs])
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
