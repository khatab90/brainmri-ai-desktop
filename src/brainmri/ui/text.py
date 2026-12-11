"""User-facing wording shared by several screens and the report.

Plain language only: no model architecture names, training details or machine-learning terms. Those stay in
logs, tests and the developer diagnostics window.
"""
from __future__ import annotations

import re
from pathlib import Path

DISCLAIMER_SHORT = ("Research and education use only. Not a medical device and not a diagnosis; results must not "
                    "be used for clinical decisions.")
DISCLAIMER = ("This result is produced automatically for research and education. It is not a diagnosis and is not "
              "reviewed by a clinician. The analysis can be wrong, particularly for images from other scanners or "
              "protocols, and for images that are not brain MRI slices, which it cannot detect.")
CONFIDENCE_NOTE = ("Confidence shows how strongly the analysis favours this result over the other three. It is not "
                   "the probability that the result is correct.")
HEATMAP_NOTE = ("Warmer colours mark the image regions that most influenced the result. The heatmap does not outline "
                "a tumor and does not show that the result is correct.")
SECOND_OPINION_NOTE = ("The second opinion is an independent analysis of the same image. Agreement does not prove "
                       "the result is correct.")
INTENDED_USE = ("BrainMRI AI sorts a single 2-D brain MRI slice into one of four groups — glioma, meningioma, "
                "pituitary tumor or no tumor — and shows a heatmap of the regions that influenced the result. It "
                "is intended for academic research and teaching.")


def report_file_name(image_name: str, record_id: int | None) -> str:
    stem = Path(image_name).stem or "analysis"
    return f"BrainMRI_report_{stem}{f'_{record_id}' if record_id else ''}.pdf"


# Words that must never reach the ordinary screens (checked by the tests and the smoke run). The two model names
# may appear (the user chooses between them); Model Comparison is a presentation screen with standard metric names
# and is exempt.
TECHNICAL_TERMS = ("Grad-CAM", "GradCAM", "softmax", "logit", "epoch", "timm", "checkpoint",
                   "safetensors", "SHA-256", "Kaggle", "dataset", "training", "baseline", "McNemar", "ROC", "AUC",
                   "F1", "inference", "neural", "layer", "CUDA", "PyTorch", "torch")


_TERMS = re.compile(r"\b(" + "|".join(re.escape(t) for t in TECHNICAL_TERMS) + r")\b", re.IGNORECASE)


def has_technical_term(text: str) -> bool:
    return bool(text) and _TERMS.search(text) is not None


def find_technical_terms(root) -> list[str]:
    """Visible texts, tooltips and list items under ``root`` (a QWidget) that contain a technical term."""
    from PySide6.QtWidgets import QAbstractButton, QComboBox, QLabel, QWidget

    hits: list[str] = []

    def check(where: str, text: str) -> None:
        if has_technical_term(text):
            hits.append(f"{where}: {text[:120]}")

    widgets = [root, *root.findChildren(QWidget)]
    for w in widgets:
        if not w.isVisibleTo(root) and w is not root:
            continue
        name = type(w).__name__
        check(f"{name} tooltip", w.toolTip())
        check(f"{name} accessible name", w.accessibleName())
        if isinstance(w, QLabel | QAbstractButton):
            check(name, w.text())
            if hasattr(w, "full_text"):
                check(name, w.full_text())
        if isinstance(w, QComboBox):
            for i in range(w.count()):
                check("QComboBox item", w.itemText(i))
    return hits
