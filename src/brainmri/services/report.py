"""PDF report for one analysis (Qt QTextDocument -> QPdfWriter; needs a QGuiApplication)."""
from __future__ import annotations

import datetime as dt
import html
import os
import uuid
from pathlib import Path

import numpy as np
from PySide6.QtCore import QMarginsF, QRectF, QSizeF, Qt, QUrl
from PySide6.QtGui import QColor, QImage, QPageLayout, QPageSize, QPainter, QPdfWriter, QTextDocument

from brainmri import APP_NAME, __version__
from brainmri.core.errors import ReportError
from brainmri.core.gradcam import overlay
from brainmri.core.labels import CLASSES, display_name
from brainmri.core.model_specs import MODEL_SPECS
from brainmri.services.analysis import AnalysisResult, AnalysisService

HEATMAP_TEXT = ("Warmer colours mark the image regions that most influenced the result. The heatmap does not "
                "outline a tumor and does not show that the result is correct.")

# Report palette (the application's): navy header, teal accent, clinical white panels.
NAVY, TEAL, TEXT, MUTED, PANEL, LINE, TRACK = ("#123B50", "#127B80", "#263746", "#5E6E80", "#F4F8FA", "#D5E0E6",
                                               "#E3EAEE")
AGREE, DIFFER = "#1F7A4D", "#9A5B00"


def _qimage(arr: np.ndarray) -> QImage:
    arr = np.ascontiguousarray(arr, dtype=np.uint8)
    if arr.ndim == 2:
        h, w = arr.shape
        return QImage(arr.data, w, h, w, QImage.Format.Format_Grayscale8).copy()
    h, w, _ = arr.shape
    return QImage(arr.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


def _e(s) -> str:
    return html.escape(str(s))


CSS = f"""
body {{ font-family: 'Segoe UI', 'Noto Sans', 'DejaVu Sans', sans-serif; font-size: 9.5pt; color: {TEXT}; }}
h2 {{ font-size: 11pt; color: {NAVY}; margin-top: 16px; margin-bottom: 6px; }}
.caption {{ color: {TEAL}; font-size: 8pt; font-weight: bold; letter-spacing: 1px; }}
.muted {{ color: {MUTED}; }}
.small {{ font-size: 8.5pt; color: {MUTED}; }}
table.grid {{ border-collapse: collapse; }}
table.grid td {{ border-bottom: 1px solid {LINE}; padding: 5px 8px; }}
"""


BAR_W, BAR_H = 600, 10      # displayed size of a score bar in the report (drawn at 2x for print sharpness)


def _bar_image(value: float, color: str) -> QImage:
    """A rounded score bar: a light track filled to ``value`` (0..1)."""
    w, h = BAR_W * 2, BAR_H * 2
    im = QImage(w, h, QImage.Format.Format_ARGB32)
    im.fill(Qt.GlobalColor.white)
    p = QPainter(im)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(TRACK))
    p.drawRoundedRect(QRectF(0, 0, w, h), h / 2, h / 2)
    p.setBrush(QColor(color))
    p.drawRoundedRect(QRectF(0, 0, max(h, w * min(max(value, 0.0), 1.0)), h), h / 2, h / 2)
    p.end()
    return im


def build_report_html(result: AnalysisResult, service: AnalysisService, doc: QTextDocument) -> str:
    """One-page report: result, second opinion, image and heatmap, scores and case details.

    Plain language naming the two models; no layers, file hashes, training details or test-set statistics.
    """
    img = result.image
    p = result.main
    main_name, second_name = MODEL_SPECS[result.main_key].display_name, MODEL_SPECS[result.second_key].display_name
    cam = service.gradcam(result, result.main_key, p.predicted_index)
    doc.addResource(QTextDocument.ResourceType.ImageResource, QUrl("img://input"), _qimage(img.gray256))
    doc.addResource(QTextDocument.ResourceType.ImageResource, QUrl("img://cam"),
                    _qimage(overlay(img.gray256, cam.cam)))
    now = dt.datetime.now().astimezone()
    created = dt.datetime.fromisoformat(result.created_at).astimezone()
    analysis = f"Analysis #{result.record_id}" if result.record_id else "Analysis (not saved)"

    # Header band.
    parts = [f"<html><head><style>{CSS}</style></head><body>",
             f"<table width='100%' cellspacing='0' cellpadding='14' bgcolor='{NAVY}'><tr>"
             f"<td><span style='color:#FFFFFF; font-size:17pt; font-weight:bold'>{_e(APP_NAME)}</span><br>"
             "<span style='color:#BFD3DD; font-size:9.5pt'>Brain MRI analysis report</span></td>"
             f"<td align='right' style='color:#DCE7EC; font-size:9pt'>{_e(analysis)}<br>"
             f"{_e(created.strftime('%Y-%m-%d %H:%M'))}</td></tr></table>"]

    # Result card: main result on the left, second opinion on the right.
    second = result.second
    if second is None:
        verdict, verdict_color, verdict_text = "Not available", MUTED, "No second opinion for this analysis."
    elif result.models_agree:
        verdict, verdict_color = "Agrees", AGREE
        verdict_text = f"Also indicates {display_name(second.predicted_index)} ({second.confidence:.1%})."
    else:
        verdict, verdict_color = "Differs", DIFFER
        verdict_text = (f"Indicates {display_name(second.predicted_index)} ({second.confidence:.1%}) instead; "
                        "treat the result with extra caution.")
    parts.append(
        f"<p></p><table width='100%' cellspacing='0' cellpadding='14' bgcolor='{PANEL}'><tr>"
        f"<td width='58%' valign='top'><span class='caption'>RESULT</span><br>"
        f"<span style='font-size:22pt; font-weight:bold; color:{NAVY}'>{_e(display_name(p.predicted_index))}</span>"
        f"<br><span style='font-size:11pt'>Confidence {p.confidence:.1%}</span><br>"
        f"<span class='small'>Result of the {_e(main_name)} model</span></td>"
        f"<td width='42%' valign='top'><span class='caption'>SECOND OPINION · {_e(second_name.upper())}</span><br>"
        f"<span style='font-size:13pt; font-weight:bold; color:{verdict_color}'>{_e(verdict)}</span><br>"
        f"<span>{_e(verdict_text)}</span></td></tr></table>")

    # Image and heatmap side by side.
    parts += ["<h2>Image and heatmap</h2>",
              "<table width='100%' cellspacing='0' cellpadding='0'><tr>"
              "<td width='50%' align='center'><img src='img://input' width='300' height='300'></td>"
              "<td width='50%' align='center'><img src='img://cam' width='300' height='300'></td></tr>"
              "<tr><td align='center' class='small' style='padding-top:4px'>Analysed image</td>"
              f"<td align='center' class='small' style='padding-top:4px'>Heatmap for "
              f"{_e(display_name(cam.target_index))}</td></tr></table>",
              f"<p class='small'>{_e(HEATMAP_TEXT)}"
              + (" This heatmap is blank: no region stood out, so it carries no location information."
                 if cam.is_uniform else "") + "</p>"]

    # Scores for all groups, as bars.
    parts.append("<h2>Scores for all groups</h2><table width='100%' class='grid' cellspacing='0'>")
    for i, c in enumerate(CLASSES):
        top = i == p.predicted_index
        weight = "bold" if top else "normal"
        doc.addResource(QTextDocument.ResourceType.ImageResource, QUrl(f"img://bar{i}"),
                        _bar_image(p.probabilities[i], TEAL if top else "#9FB2BE"))
        parts.append(f"<tr><td width='24%' style='font-weight:{weight}'>{_e(display_name(c))}</td>"
                     f"<td width='62%' valign='middle'><img src='img://bar{i}' width='{BAR_W}' height='{BAR_H}'>"
                     f"</td><td width='14%' align='right' style='font-weight:{weight}'>{p.probabilities[i]:.1%}"
                     "</td></tr>")
    parts.append("</table>")

    # Case details. Local time with a short UTC offset: Windows' %Z is a long zone name ("Arab Standard Time").
    analysed = f"{created:%Y-%m-%d %H:%M} (UTC{created.isoformat(timespec='minutes')[-6:]})"
    rows = [("File name", img.file_name), ("Image size", f"{img.width} × {img.height} px"),
            ("Analysed", analysed), ("Main model", main_name),
            ("Second opinion", second_name)]
    parts.append("<h2>Case details</h2><table width='100%' class='grid' cellspacing='0'>")
    parts += [f"<tr><td width='24%' class='muted'>{_e(k)}</td><td>{_e(v)}</td></tr>" for k, v in rows]
    parts.append("</table>")
    if img.warnings:
        parts.append("<p class='small'><b>Image notes:</b> " + _e(" ".join(img.warnings)) + "</p>")

    parts.append(f"<p class='small' style='margin-top:18px'>Generated by {_e(APP_NAME)} {_e(__version__)} on "
                 f"{_e(now.strftime('%Y-%m-%d %H:%M'))}.</p></body></html>")
    return "".join(parts)


def write_pdf_report(path: str | Path, result: AnalysisResult, service: AnalysisService) -> Path:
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
        doc.setHtml(build_report_html(result, service, doc))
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
