"""Dataset-level evaluation of both models on the original held-out test split.

The bundled files are the original project's per-image test predictions (softmax probabilities for
every test image) and its saved metric files. The application recomputes every metric from the
per-image predictions with :mod:`brainmri.core.metrics` and checks that the result equals the saved
values, so the numbers shown are computed, not copied. Bootstrap confidence intervals (1,000
resamples in the original run) are shown from the saved files and labelled as such.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from brainmri.core.errors import EvaluationDataError
from brainmri.core.labels import CLASSES
from brainmri.core.metrics import ClassificationMetrics, McNemarResult, classification_metrics, mcnemar_exact
from brainmri.core.model_specs import MODEL_SPECS

TOLERANCE = 1e-6   # saved metrics were computed from float32 probabilities written with ~8 digits


@dataclass
class ModelEvaluation:
    key: str
    uids: list[str]
    y_true: np.ndarray
    probabilities: np.ndarray
    metrics: ClassificationMetrics
    saved_metrics: dict
    train_config: dict
    best_val: dict
    history: list[dict]
    consistency: dict[str, bool] = field(default_factory=dict)

    @property
    def consistent(self) -> bool:
        return all(self.consistency.values())

    @property
    def correct(self) -> np.ndarray:
        return self.probabilities.argmax(1) == self.y_true


@dataclass
class EvaluationBundle:
    models: dict[str, ModelEvaluation]
    mcnemar: McNemarResult
    mcnemar_saved: dict
    provenance: dict
    split_manifest_sha256: str

    @property
    def n_test(self) -> int:
        return len(next(iter(self.models.values())).uids)


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise EvaluationDataError(f"Evaluation file missing: {path.name}") from e
    except (OSError, json.JSONDecodeError) as e:
        raise EvaluationDataError(f"Evaluation file unreadable: {path.name}: {e}") from e


def _read_csv(path: Path) -> list[dict]:
    try:
        with open(path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except FileNotFoundError as e:
        raise EvaluationDataError(f"Evaluation file missing: {path.name}") from e


def _load_model(key: str, folder: Path) -> ModelEvaluation:
    rows = _read_csv(folder / "test_predictions.csv")
    if not rows:
        raise EvaluationDataError(f"{key}: test_predictions.csv is empty")
    try:
        y = np.array([CLASSES.index(r["true"]) for r in rows])
        if any(int(r["true_idx"]) != CLASSES.index(r["true"]) for r in rows):
            raise EvaluationDataError(f"{key}: true_idx and true label columns disagree")
        probs = np.array([[float(r[f"p_{c}"]) for c in CLASSES] for r in rows], dtype=np.float64)
    except (KeyError, ValueError) as e:
        raise EvaluationDataError(f"{key}: test_predictions.csv has unexpected content: {e}") from e
    saved = _read_json(folder / "test_metrics.json")
    m = classification_metrics(y, probs, list(CLASSES))
    st = saved["test"]
    consistency = {
        "sample_count": m.n == st["n"],
        "accuracy": abs(m.accuracy - st["accuracy"]) < TOLERANCE,
        "macro_f1": abs(m.macro_f1 - st["macro_f1"]) < TOLERANCE,
        "macro_precision": abs(m.macro_precision - st["macro_precision"]) < TOLERANCE,
        "macro_recall": abs(m.macro_recall - st["macro_recall"]) < TOLERANCE,
        "roc_auc_ovr_macro": m.roc_auc_ovr_macro is not None
        and abs(m.roc_auc_ovr_macro - st["roc_auc_ovr_macro"]) < TOLERANCE,
        "confusion_matrix": m.confusion.tolist() == st["confusion_matrix"],
        "predicted_labels": all(CLASSES[int(p)] == r["pred"] for p, r in zip(probs.argmax(1), rows, strict=True)),
    }
    history = _read_csv(folder / "history.csv") if (folder / "history.csv").exists() else []
    return ModelEvaluation(key=key, uids=[r["uid"] for r in rows], y_true=y, probabilities=probs, metrics=m,
                           saved_metrics=saved, train_config=_read_json(folder / "train_config.json"),
                           best_val=_read_json(folder / "best_val_metrics.json"),
                           history=[{k: float(v) for k, v in h.items()} for h in history],
                           consistency=consistency)


def load_evaluation_bundle(folder: Path) -> EvaluationBundle:
    provenance = _read_json(folder / "provenance.json")
    models = {key: _load_model(key, folder / key) for key in MODEL_SPECS}
    a, b = models["convnextv2_tiny"], models["resnet50"]
    if a.uids != b.uids or not np.array_equal(a.y_true, b.y_true):
        raise EvaluationDataError("The two models' saved predictions are not over the same test images")
    sha = provenance["split_manifest_sha256"]
    for ev in models.values():
        if ev.saved_metrics.get("manifest_sha256") != sha or ev.train_config.get("manifest_sha256") != sha:
            raise EvaluationDataError(f"{ev.key}: evaluation files refer to a different split manifest")
    saved_mc = _read_json(folder / "mcnemar.json")
    mc = mcnemar_exact(a.correct, b.correct)
    return EvaluationBundle(models=models, mcnemar=mc, mcnemar_saved=saved_mc, provenance=provenance,
                            split_manifest_sha256=sha)
