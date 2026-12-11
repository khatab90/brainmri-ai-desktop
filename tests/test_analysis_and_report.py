"""End-to-end service workflow with the real models: analyse, save, reopen, explain, report."""
from __future__ import annotations

import re

import numpy as np
import pytest
from PIL import Image
from pypdf import PdfReader

from brainmri.core.device import resolve_device
from brainmri.core.evaluation import load_evaluation_bundle
from brainmri.core.labels import display_name
from brainmri.paths import evaluation_dir
from brainmri.services.analysis import AnalysisService
from brainmri.storage.history import HistoryStore

pytestmark = pytest.mark.models


@pytest.fixture
def service(registry, tmp_path):
    svc = AnalysisService(registry, HistoryStore(tmp_path / "hist"), resolve_device("cpu"))
    assert svc.load_models() == {"convnextv2_tiny": None, "resnet50": None}
    return svc


@pytest.fixture
def phantom_file(tmp_path, phantom):
    p = tmp_path / "phantom_portrait.png"
    Image.fromarray(np.pad(phantom, ((0, 0), (40, 40)))[:, 20:-60]).save(p)   # non-square input
    return p


def test_analyze_save_reopen(service, phantom_file):
    res = service.analyze(service.open_image(phantom_file))
    assert set(res.predictions) == {"convnextv2_tiny", "resnet50"}
    assert ("convnextv2_tiny", res.primary.predicted_index) in res.gradcams
    rid = service.save(res)
    assert service.save(res) == rid                              # idempotent
    again = service.open_saved(rid)
    assert again.primary.probabilities == res.primary.probabilities
    assert np.array_equal(again.image.gray256, res.image.gray256)
    cam_a = service.gradcam(res, "convnextv2_tiny", 1).cam
    cam_b = service.gradcam(again, "convnextv2_tiny", 1).cam
    assert np.allclose(cam_a, cam_b, atol=1e-6)                  # reopened analysis explains identically
    rec = service.history.get(rid)
    assert rec.image_path == str(phantom_file) and (service.history.folder(rid) / rec.gradcam_file).is_file()


def test_overlay_on_original_uses_full_resolution(service, phantom_file):
    res = service.analyze(service.open_image(phantom_file))
    gray = service.original_gray(res)
    assert gray is not None and gray.shape == (res.image.height, res.image.width)
    cam = service.gradcam(res, "convnextv2_tiny", res.primary.predicted_index)
    assert service.overlay_on_original(gray, cam).shape == (*gray.shape, 3)
    phantom_file.write_bytes(b"changed")                          # original changed -> not used any more
    assert service.original_gray(res) is None


def test_pdf_report_content(service, phantom_file, tmp_path, qapp):
    from brainmri.services.report import write_pdf_report
    res = service.analyze(service.open_image(phantom_file))
    service.save(res)
    out = write_pdf_report(tmp_path / "report", res, service, load_evaluation_bundle(evaluation_dir()))
    assert out.suffix == ".pdf" and out.read_bytes()[:5] == b"%PDF-"
    text = re.sub(r"\s+", " ", " ".join(page.extract_text() for page in PdfReader(out).pages))
    for needle in ("Analysis Report", "Research and education use only", "not a medical device",
                   display_name(res.primary.predicted_index), "Heatmap for", "Second opinion",
                   "held-out test images", "phantom_portrait.png", "1,042"):
        assert needle in text, needle
    # Plain-language report: no model architecture, layer, hash, training or statistics jargon.
    for term in ("ConvNeXt", "ResNet", "Grad-CAM", "softmax", "epoch", "timm", "SHA-256", "McNemar", "layer",
                 "baseline", "inference"):
        assert term.lower() not in text.lower(), term


def test_gradcam_png_export(service, phantom_file):
    res = service.analyze(service.open_image(phantom_file))
    cam = service.gradcam(res, "resnet50", 2)
    data = service.gradcam_png(res, cam)
    assert data[:8] == b"\x89PNG\r\n\x1a\n"


def test_report_performance_sentence_uses_the_recomputed_figures(service, phantom_file, qapp):
    """The report's overall-performance sentence comes from the bundled evaluation, never from typed-in numbers."""
    from PySide6.QtGui import QTextDocument

    from brainmri.services.report import build_report_html
    res = service.analyze(service.open_image(phantom_file))
    bundle = load_evaluation_bundle(evaluation_dir())
    m = bundle.models["convnextv2_tiny"].metrics
    correct = int(np.trace(m.confusion))
    html = build_report_html(res, service, bundle, QTextDocument())
    assert f"correct result for {correct:,} ({m.accuracy:.1%}" in html and f"On {m.n:,} held-out" in html
    assert "Overall performance" not in build_report_html(res, service, None, QTextDocument())


def test_device_label_is_the_same_everywhere(service, phantom_file, qapp):
    """Regression (QA-D5): the result showed "cpu" while the rest of the UI showed the device label."""
    res = service.analyze(service.open_image(phantom_file))
    assert res.device_label == service.device.label
    rid = service.save(res)
    assert service.history.get(rid).device == res.device_label
    assert service.open_saved(rid).device_label == res.device_label
