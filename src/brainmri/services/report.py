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
from brainmri.core.model_specs import MODEL_SPECS
from brainmri.services.analysis import AnalysisResult, AnalysisService

DISCLAIMER = (
    "Research and education use only. This software is not a medical device and has not been clinically "
    "validated. Its results are not diagnoses and must not be used for clinical decisions. Confidence shows how "
    "strongly the analysis favours a result; it is not the probability that the result is correct. Results can be "
    "wrong for images from other scanners, protocols or populations, and for images that are not brain MRI "
    "slices.")
HEATMAP_TEXT = ("Warmer colours mark the image regions that most influenced the result. The heatmap does not "
                "outline a tumor and does not show that the result is correct.")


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
body { font-family: 'Segoe UI', 'Noto Sans', 'DejaVu Sans', sans-serif; font-size: 9.5pt; color: #263746; }
h1 { font-size: 17pt; color: #123B50; margin: 0; }
h2 { font-size: 12pt; color: #123B50; margin-top: 14px; margin-bottom: 4px; border-bottom: 1px solid #C5D2DA; }
.sub { color: #5E6E80; font-size: 9pt; }
.disc { background-color: #fff4e5; color: #6b3d00; padding: 6px; border: 1px solid #f0c27a; font-size: 8.5pt; }
table.grid { border-collapse: collapse; }
table.grid td, table.grid th { border: 1px solid #C5D2DA; padding: 3px 6px; }
table.grid th { background-color: #EFF4F7; color: #123B50; text-align: left; }
.pred { font-size: 13pt; font-weight: bold; color: #123B50; }
.note { color: #5E6E80; font-size: 8.5pt; }
"""


def build_report_html(result: AnalysisResult, service: AnalysisService, evaluation: EvaluationBundle | None,
                      doc: QTextDocument) -> str:
    """Plain-language report naming the two models; no layers, file hashes or training details."""
    img = result.image
    p = result.main
    main_name, second_name = MODEL_SPECS[result.main_key].display_name, MODEL_SPECS[result.second_key].display_name
    target = p.predicted_index
    cam = service.gradcam(result, result.main_key, target)
    doc.addResource(QTextDocument.ResourceType.ImageResource, QUrl("img://input"), _qimage(img.gray256))
    doc.addResource(QTextDocument.ResourceType.ImageResource, QUrl("img://cam"),
                    _qimage(overlay(img.gray256, cam.cam)))
    now = dt.datetime.now().astimezone()
    created = dt.datetime.fromisoformat(result.created_at).astimezone()
    saved = f"Analysis #{result.record_id}" if result.record_id else "Analysis (not saved)"
    parts = [f"<html><head><style>{CSS}</style></head><body>",
             f"<h1>{_e(APP_NAME)} — Analysis Report</h1>",
             f"<p class='sub'>{_e(saved)} · analysed {_e(created.strftime('%Y-%m-%d %H:%M %Z'))} · report "
             f"generated {_e(now.strftime('%Y-%m-%d %H:%M %Z'))} · {_e(APP_NAME)} {_e(__version__)}</p>",
             f"<p class='disc'><b>Disclaimer.</b> {_e(DISCLAIMER)}</p>",
             "<h2>1. Result</h2>",
             f"<p class='pred'>{_e(display_name(p.predicted_index))} — confidence {p.confidence:.1%}</p>",
             f"<p class='note'>Result of the {_e(main_name)} model; {_e(second_name)} gives the second "
             "opinion.</p>",
             "<table class='grid'><tr><th>Group</th><th>Score</th></tr>"]
    for i, c in enumerate(CLASSES):
        b = " style='font-weight:bold'" if i == p.predicted_index else ""
        parts.append(f"<tr{b}><td>{_e(display_name(c))}</td><td>{p.probabilities[i]:.1%}</td></tr>")
    parts.append("</table>")
    base = result.second
    if base is None:
        parts.append(f"<p><b>Second opinion ({_e(second_name)}):</b> not available for this analysis.</p>")
    elif result.models_agree:
        parts.append(f"<p><b>Second opinion ({_e(second_name)}): agrees.</b> It also indicates "
                     f"{_e(display_name(base.predicted_index))} ({base.confidence:.1%} confidence). Agreement does "
                     "not prove that the result is correct.</p>")
    else:
        parts.append(f"<p><b>Second opinion ({_e(second_name)}): differs.</b> It indicates "
                     f"{_e(display_name(base.predicted_index))} ({base.confidence:.1%} confidence) instead. Treat "
                     "this result with extra caution.</p>")
    parts += ["<h2>2. Image and heatmap</h2>",
              "<table><tr><td valign='top'><img src='img://input' width='220' height='220'></td>"
              "<td valign='top'><img src='img://cam' width='220' height='220'></td></tr>",
              "<tr><td class='note'>Analysed image (256 × 256 px)</td>"
              f"<td class='note'>Heatmap for {_e(display_name(cam.target_index))}</td></tr></table>",
              f"<p class='note'>{_e(HEATMAP_TEXT)}</p>"]
    if cam.is_uniform:
        parts.append("<p class='note'>This heatmap is blank: no region stood out, so it carries no location "
                     "information.</p>")
    parts += ["<table class='grid'>",
              f"<tr><th>File name</th><td>{_e(img.file_name)}</td></tr>",
              f"<tr><th>Image size</th><td>{img.width} × {img.height} px</td></tr>",
              "</table>"]
    if img.warnings:
        parts.append("<p class='note'><b>Image notes:</b> " + _e(" ".join(img.warnings)) + "</p>")
    if evaluation is not None:
        ev = evaluation.models[result.main_key]
        m = ev.metrics
        correct = int(np.trace(np.asarray(m.confusion)))
        ci = ev.saved_metrics.get("test", {}).get("ci95_bootstrap", {}).get("accuracy")
        ci_text = f"; 95% range {ci[0]:.1%} to {ci[1]:.1%}" if ci else ""
        parts += ["<h2>3. Overall performance (not about this image)</h2>",
                  f"<p>On {m.n:,} held-out test images that were not used to build it, {_e(main_name)} gave the "
                  f"correct result for {correct:,} ({m.accuracy:.1%}{ci_text}). These figures describe the "
                  "analysis in general; they do not indicate how reliable the result above is. They come from "
                  "public research image collections and may be optimistic for images from other hospitals or "
                  "scanners.</p>"]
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
