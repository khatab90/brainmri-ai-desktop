"""PDF report for one analysis (Qt QTextDocument -> QPdfWriter; needs a QGuiApplication)."""
from __future__ import annotations

import datetime as dt
import html
import os
import uuid
from pathlib import Path

import numpy as np
from PySide6.QtCore import QMarginsF, QSizeF, QUrl
from PySide6.QtGui import QImage, QPageLayout, QPageSize, QPdfWriter, QTextDocument

from brainmri import APP_NAME, __version__
from brainmri.core.errors import ReportError
from brainmri.core.evaluation import EvaluationBundle
from brainmri.core.gradcam import overlay
from brainmri.core.labels import CLASSES, display_name
from brainmri.core.metrics import SIGNIFICANCE_LEVEL
from brainmri.core.model_specs import MODEL_SPECS, PRIMARY_KEY
from brainmri.services.analysis import AnalysisResult, AnalysisService

DISCLAIMER = (
    "Research and education use only. This software is not a medical device and has not been clinically "
    "validated. Its outputs are model predictions, not diagnoses, and must not be used for clinical decisions. "
    "Confidence scores are softmax outputs and are not calibrated clinical probabilities. The models may fail on "
    "images from other scanners, protocols or populations, and on images that are not brain MRI slices.")


def _qimage(arr: np.ndarray) -> QImage:
    arr = np.ascontiguousarray(arr, dtype=np.uint8)
    if arr.ndim == 2:
        h, w = arr.shape
        return QImage(arr.data, w, h, w, QImage.Format.Format_Grayscale8).copy()
    h, w, _ = arr.shape
    return QImage(arr.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


def _e(s) -> str:
    return html.escape(str(s))


CSS = """
body { font-family: 'Segoe UI', 'Noto Sans', 'DejaVu Sans', sans-serif; font-size: 9.5pt; color: #1b2433; }
h1 { font-size: 17pt; color: #0b2545; margin: 0; }
h2 { font-size: 12pt; color: #13315c; margin-top: 14px; margin-bottom: 4px; border-bottom: 1px solid #c9d3e3; }
.sub { color: #5a6b85; font-size: 9pt; }
.disc { background-color: #fff4e5; color: #6b3d00; padding: 6px; border: 1px solid #f0c27a; font-size: 8.5pt; }
table.grid { border-collapse: collapse; }
table.grid td, table.grid th { border: 1px solid #c9d3e3; padding: 3px 6px; }
table.grid th { background-color: #e8eef7; color: #0b2545; text-align: left; }
.pred { font-size: 13pt; font-weight: bold; color: #0b2545; }
.note { color: #5a6b85; font-size: 8.5pt; }
"""


def build_report_html(result: AnalysisResult, service: AnalysisService, evaluation: EvaluationBundle | None,
                      doc: QTextDocument) -> str:
    img = result.image
    p = result.primary
    primary_spec = MODEL_SPECS[PRIMARY_KEY]
    target = p.predicted_index
    cam = service.gradcam(result, PRIMARY_KEY, target)
    doc.addResource(QTextDocument.ResourceType.ImageResource, QUrl("img://input"), _qimage(img.gray256))
    doc.addResource(QTextDocument.ResourceType.ImageResource, QUrl("img://cam"),
                    _qimage(overlay(img.gray256, cam.cam)))
    now = dt.datetime.now().astimezone()
    created = dt.datetime.fromisoformat(result.created_at).astimezone()
    parts = [f"<html><head><style>{CSS}</style></head><body>",
             f"<h1>{_e(APP_NAME)} — Analysis Report</h1>",
             f"<p class='sub'>Generated {_e(now.strftime('%Y-%m-%d %H:%M %Z'))} · {_e(APP_NAME)} {_e(__version__)}"
             f" · Analysis {'#' + str(result.record_id) if result.record_id else '(not saved)'} performed "
             f"{_e(created.strftime('%Y-%m-%d %H:%M %Z'))}</p>",
             f"<p class='disc'><b>Disclaimer.</b> {_e(DISCLAIMER)}</p>",
             "<h2>1. Input image</h2>",
             "<table><tr><td valign='top'><img src='img://input' width='190' height='190'></td><td valign='top'>",
             "<table class='grid'>",
             f"<tr><th>File name</th><td>{_e(img.file_name)}</td></tr>",
             f"<tr><th>Original size</th><td>{img.width} × {img.height} px</td></tr>",
             f"<tr><th>SHA-256</th><td><span style='font-size:7.5pt'>{_e(img.file_sha256)}</span></td></tr>",
             "<tr><th>Preprocessing</th><td>8-bit grayscale, centred zero-padding to a square, Lanczos resize to "
             "256 px, resize to 224 px, 3-channel ImageNet normalisation (identical to training)</td></tr>",
             "</table></td></tr></table>"]
    if img.warnings:
        parts.append("<p class='note'><b>Input warnings:</b> " + _e(" ".join(img.warnings)) + "</p>")
    parts += ["<h2>2. Prediction — primary model</h2>",
              f"<p class='pred'>{_e(display_name(p.predicted_index))} — {p.confidence:.1%}</p>",
              f"<p class='sub'>{_e(primary_spec.display_name)} · device {_e(result.device_label or p.device)} · "
              "inference "
              f"{p.inference_ms:.0f} ms (+ {p.preprocess_ms:.0f} ms preprocessing)</p>",
              "<table class='grid'><tr><th>Class</th><th>Softmax score</th></tr>"]
    for i, c in enumerate(CLASSES):
        b = " style='font-weight:bold'" if i == p.predicted_index else ""
        parts.append(f"<tr{b}><td>{_e(display_name(c))}</td><td>{p.probabilities[i]:.4f}</td></tr>")
    parts.append("</table>")
    base = result.baseline
    parts.append("<h2>3. Baseline comparison — same image</h2>")
    if base is None:
        parts.append("<p>The ResNet-50 baseline was not available for this analysis.</p>")
    else:
        parts.append("<table class='grid'><tr><th>Class</th><th>ConvNeXt V2 Tiny</th><th>ResNet-50</th></tr>")
        for i, c in enumerate(CLASSES):
            parts.append(f"<tr><td>{_e(display_name(c))}</td><td>{p.probabilities[i]:.4f}</td>"
                         f"<td>{base.probabilities[i]:.4f}</td></tr>")
        verdict = "agree" if result.models_agree else "disagree"
        parts.append(f"</table><p>The two models <b>{verdict}</b> on this image (ResNet-50: "
                     f"{_e(display_name(base.predicted_index))}, {base.confidence:.1%}). Agreement between models "
                     "does not establish that the prediction is correct, and a single image says nothing about "
                     "which model is better.</p>")
    parts += ["<h2>4. Grad-CAM explanation</h2>",
              "<table><tr><td valign='top'><img src='img://cam' width='230' height='230'></td><td valign='top'>",
              "<table class='grid'>",
              f"<tr><th>Model</th><td>{_e(primary_spec.display_name)}</td></tr>",
              f"<tr><th>Predicted class</th><td>{_e(display_name(cam.predicted_index))}</td></tr>",
              f"<tr><th>Target class of the map</th><td>{_e(display_name(cam.target_index))}</td></tr>",
              f"<tr><th>Target layer</th><td>{_e(cam.layer)}</td></tr>",
              "</table><p class='note'>Warm colours mark regions whose activations most increased the target "
              "class score (7 × 7 resolution, upsampled). Grad-CAM is a coarse attribution method; it does not "
              "prove the model's reasoning or clinical validity.</p></td></tr></table>"]
    if cam.is_uniform:
        parts.append("<p class='note'>The map is uniform (no positive evidence found at the target layer).</p>")
    parts.append("<h2>5. Model information</h2><table class='grid'><tr><th>Model</th><th>Architecture (timm)</th>"
                 "<th>Selected epoch</th><th>Weights SHA-256 (app file)</th></tr>")
    for key in result.predictions:
        lm = service.registry.loaded(key, service.device.device)
        spec = MODEL_SPECS[key]
        sha = lm.sha256[:16] + "…" if lm else "n/a"
        epoch = lm.metadata.get("epoch", "?") if lm else "?"
        parts.append(f"<tr><td>{_e(spec.display_name)} ({spec.role})</td><td>{_e(spec.timm_name)}</td>"
                     f"<td>{_e(epoch)}</td><td>{_e(sha)}</td></tr>")
    parts.append("</table>")
    if evaluation is not None:
        parts += ["<h2>6. Model-level evaluation (held-out test set — not about this image)</h2>",
                  f"<p class='note'>These dataset-level figures describe each model on the original untouched test "
                  f"split (n = {evaluation.n_test} images, split manifest SHA-256 "
                  f"{_e(evaluation.split_manifest_sha256[:16])}…). They are recomputed by the application from the "
                  "saved per-image test predictions and do not indicate how reliable the prediction above is for "
                  "this particular image.</p>",
                  "<table class='grid'><tr><th>Model</th><th>Accuracy</th><th>Macro F1</th>"
                  "<th>ROC-AUC (OvR, macro)</th></tr>"]
        for key, ev in evaluation.models.items():
            m = ev.metrics
            auc = f"{m.roc_auc_ovr_macro:.4f}" if m.roc_auc_ovr_macro is not None else "undefined"
            parts.append(f"<tr><td>{_e(MODEL_SPECS[key].display_name)}</td><td>{m.accuracy:.4f}</td>"
                         f"<td>{m.macro_f1:.4f}</td><td>{auc}</td></tr>")
        mc = evaluation.mcnemar
        verdict = ("a statistically significant difference" if mc.significant()
                   else "no statistically significant difference")
        parts.append(f"</table><p class='note'>Paired McNemar exact test on the test set: {mc.only_a} images "
                     f"correct only for ConvNeXt V2 Tiny, {mc.only_b} only for ResNet-50, p = {mc.p_value:.3g} "
                     f"(α = {SIGNIFICANCE_LEVEL}) — {verdict}.</p>")
    parts.append(f"<p class='disc'>{_e(DISCLAIMER)}</p></body></html>")
    return "".join(parts)


def write_pdf_report(path: str | Path, result: AnalysisResult, service: AnalysisService,
                     evaluation: EvaluationBundle | None) -> Path:
    out = Path(path)
    if out.suffix.lower() != ".pdf":
        out = out.with_suffix(".pdf")
    if not out.parent.is_dir():
        raise ReportError(f"The folder {out.parent} does not exist.")
    if out.is_dir():
        raise ReportError(f"{out} is a folder; choose a file name for the report.")
    # Qt reports nothing when it cannot open the output file, so the report is written to a new temporary file
    # next to the target and moved into place: a locked or read-only target then fails visibly.
    tmp = out.with_name(f".{out.stem}.{uuid.uuid4().hex[:8]}.tmp.pdf")
    try:
        doc = QTextDocument()
        doc.setHtml(build_report_html(result, service, evaluation, doc))
        writer = QPdfWriter(str(tmp))
        writer.setTitle(f"{APP_NAME} analysis report — {result.image.file_name}")
        writer.setCreator(f"{APP_NAME} {__version__}")
        writer.setResolution(144)
        writer.setPageLayout(QPageLayout(QPageSize(QPageSize.PageSizeId.A4), QPageLayout.Orientation.Portrait,
                                         QMarginsF(15, 15, 15, 15), QPageLayout.Unit.Millimeter))
        rect = writer.pageLayout().paintRectPixels(writer.resolution())
        doc.setPageSize(QSizeF(rect.width(), rect.height()))
        doc.print_(writer)
        del writer   # flushes and closes the file
        if not tmp.is_file() or tmp.stat().st_size == 0:
            raise ReportError(f"The PDF report could not be written in {out.parent} (is the folder writable?).")
        if out.exists() and not os.access(out, os.W_OK):
            raise ReportError(f"{out.name} exists and is read-only; choose another file name.")
        os.replace(tmp, out)
    except ReportError:
        raise
    except PermissionError as e:
        raise ReportError(f"{out.name} could not be replaced; it may be open in another program ({e.strerror}).") from e
    except Exception as e:  # noqa: BLE001
        raise ReportError(f"Could not write the PDF report to {out}: {e}") from e
    finally:
        tmp.unlink(missing_ok=True)
    return out
