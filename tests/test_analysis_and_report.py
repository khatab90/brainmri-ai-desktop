"""End-to-end service workflow with the real models: analyse, save, reopen, explain, report."""
from __future__ import annotations

import re

import numpy as np
import pytest
from PIL import Image
from pypdf import PdfReader

from brainmri.core.device import resolve_device
from brainmri.core.labels import display_name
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
    out = write_pdf_report(tmp_path / "report", res, service)
    assert out.suffix == ".pdf" and out.read_bytes()[:5] == b"%PDF-"
    assert len(PdfReader(out).pages) == 1                         # the whole report fits on one page
    text = re.sub(r"\s+", " ", " ".join(page.extract_text() for page in PdfReader(out).pages))
    # Local time with a short UTC offset, never the platform's long zone name (Windows: "Coordinated Universal Time").
    assert re.search(r"\d{4}-\d\d-\d\d \d\d:\d\d \(UTC[+-]\d\d:\d\d\)", text) and "Universal Time" not in text
    for needle in ("Brain MRI analysis report", display_name(res.primary.predicted_index), "Heatmap for",
                   "Scores for all groups", "Case details", "phantom_portrait.png"):
        assert needle in text, needle
    # The models are named (main result and second opinion); no layer, hash, training or statistics jargon.
    assert "Result of the ConvNeXt V2 Tiny model" in text and "SECOND OPINION · RESNET-50" in text
    for term in ("Grad-CAM", "softmax", "epoch", "timm", "SHA-256", "McNemar", "layer", "baseline", "inference"):
        assert term.lower() not in text.lower(), term
    # The overall-performance section and the disclaimer were removed from the report in 0.3.1.
    for gone in ("Overall performance", "held-out", "Research and education", "medical device"):
        assert gone.lower() not in text.lower(), gone


def test_gradcam_png_export(service, phantom_file):
    res = service.analyze(service.open_image(phantom_file))
    cam = service.gradcam(res, "resnet50", 2)
    data = service.gradcam_png(res, cam)
    assert data[:8] == b"\x89PNG\r\n\x1a\n"


def test_device_label_is_the_same_everywhere(service, phantom_file, qapp):
    """Regression (QA-D5): the result showed "cpu" while the rest of the UI showed the device label."""
    res = service.analyze(service.open_image(phantom_file))
    assert res.device_label == service.device.label
    rid = service.save(res)
    assert service.history.get(rid).device == res.device_label
    assert service.open_saved(rid).device_label == res.device_label


def test_main_model_choice_drives_result_save_reopen_and_report(service, phantom_file, tmp_path, qapp):
    """The user may choose ResNet-50 as the main model: it then gives the result, is saved as the record's model,
    is restored when the record is reopened and is named in the report; ConvNeXt V2 Tiny becomes the second
    opinion. Predictions are the same whichever model is main."""
    from brainmri.services.report import write_pdf_report
    image = service.open_image(phantom_file)
    default = service.analyze(image)
    res = service.analyze(image, "resnet50")
    assert res.main_key == "resnet50" and res.second_key == "convnextv2_tiny"
    assert res.main.probabilities == default.predictions["resnet50"].probabilities
    assert res.second.probabilities == default.main.probabilities
    assert list(res.predictions) == ["convnextv2_tiny", "resnet50"]          # stored in a fixed order
    assert ("resnet50", res.main.predicted_index) in res.gradcams
    rid = service.save(res)
    rec = service.history.get(rid)
    assert rec.primary_model == "resnet50" and rec.predicted_class == res.main.predicted_class
    assert rec.gradcam_file.startswith("gradcam_resnet50_")
    again = service.open_saved(rid)
    assert again.main_key == "resnet50" and again.main.probabilities == res.main.probabilities
    out = write_pdf_report(tmp_path / "r.pdf", again, service)
    text = re.sub(r"\s+", " ", " ".join(page.extract_text() for page in PdfReader(out).pages))
    assert "Result of the ResNet-50 model" in text and "SECOND OPINION · CONVNEXT V2 TINY" in text
    with pytest.raises(ValueError):
        service.analyze(image, "unknown")
