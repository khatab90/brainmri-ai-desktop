"""Unit tests for image validation and the training-identical preprocessing."""
from __future__ import annotations

import hashlib
import io

import numpy as np
import pytest
import torch
from PIL import Image

from brainmri.core.errors import ImageValidationError
from brainmri.core.preprocessing import (
    CACHE_SIZE,
    from_gray256,
    load_image,
    load_image_bytes,
    resize_uint8,
    square_resize,
    to_gray,
    to_model_input,
)

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def _png(arr, mode=None, fmt="PNG", **kw) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode).save(buf, fmt, **kw)
    return buf.getvalue()


def _noise(h, w, c=None, seed=0):
    shape = (h, w) if c is None else (h, w, c)
    return np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)


def test_grayscale_png_produces_256_cache_image():
    img = load_image_bytes(_png(_noise(300, 200)), "a.png")
    assert img.gray256.shape == (CACHE_SIZE, CACHE_SIZE) and img.gray256.dtype == np.uint8
    assert (img.width, img.height, img.format, img.was_color) == (200, 300, "PNG", False)


def test_square_padding_is_centred_and_black():
    arr = np.full((100, 50), 200, dtype=np.uint8)
    out = np.asarray(square_resize(Image.fromarray(arr)))
    assert out[:, :40].max() < 10 and out[:, -40:].max() < 10      # padded columns are black
    assert out[:, 100:156].mean() > 190                              # centre keeps the content


def test_colour_image_is_converted_and_flagged():
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    rgb[..., 0] = 255
    rgb[20:40, 20:40] = 30
    img = load_image_bytes(_png(rgb), "c.png")
    assert img.was_color and any("colour" in w for w in img.warnings)


def test_rgb_gray_content_is_not_flagged():
    g = _noise(64, 64)
    img = load_image_bytes(_png(np.stack([g, g, g], -1)), "g.png")
    assert not img.was_color and img.warnings == ()


def test_16bit_uses_percentile_window():
    arr = np.random.default_rng(1).integers(0, 4000, (80, 80), dtype=np.uint16)
    gray, was_color = to_gray(Image.fromarray(arr))
    a = np.asarray(gray)
    assert gray.mode == "L" and not was_color and a.min() == 0 and a.max() == 255


def test_rgba_composited_on_black():
    rgba = np.zeros((64, 64, 4), dtype=np.uint8)
    rgba[..., :3] = 255
    rgba[..., 3] = 0          # fully transparent white -> black
    rgba[10:50, 10:50, 3] = 255
    gray, _ = to_gray(Image.fromarray(rgba, "RGBA"))
    a = np.asarray(gray)
    assert a[0, 0] == 0 and a[30, 30] == 255


def test_exif_orientation_is_applied():
    arr = np.zeros((40, 80), dtype=np.uint8)
    arr[:, :40] = 255                 # left half white
    exif = Image.Exif()
    exif[0x0112] = 6                  # rotate 90 CW on display
    img = load_image_bytes(_png(np.stack([arr] * 3, -1), fmt="JPEG", exif=exif.tobytes(), quality=95), "r.jpg")
    assert (img.width, img.height) == (40, 80)   # rotated
    assert img.format == "JPEG"


@pytest.mark.parametrize("fmt,ext", [("PNG", "png"), ("JPEG", "jpg"), ("BMP", "bmp")])
def test_supported_formats(tmp_path, fmt, ext):
    p = tmp_path / f"x.{ext}"
    Image.fromarray(_noise(64, 64)).save(p, fmt)
    assert load_image(p).gray256.shape == (256, 256)


def test_unsupported_extension(tmp_path):
    p = tmp_path / "x.gif"
    Image.fromarray(_noise(64, 64)).save(p, "GIF")
    with pytest.raises(ImageValidationError, match="unsupported extension"):
        load_image(p)


def test_disguised_unsupported_format_is_refused():
    buf = io.BytesIO()
    Image.fromarray(_noise(64, 64)).save(buf, "GIF")
    with pytest.raises(ImageValidationError, match="not a readable PNG, JPEG or BMP"):
        load_image_bytes(buf.getvalue(), "x.png")


@pytest.mark.parametrize("data,match", [(b"", "empty"), (b"not an image at all" * 10, "not a readable PNG")])
def test_garbage_is_refused(data, match):
    with pytest.raises(ImageValidationError, match=match):
        load_image_bytes(data, "bad.png")


def test_truncated_png_is_refused():
    data = _png(_noise(128, 128))
    with pytest.raises(ImageValidationError):
        load_image_bytes(data[: len(data) // 2], "trunc.png")


def test_too_small_and_blank_images_are_refused():
    with pytest.raises(ImageValidationError, match="at least 32"):
        load_image_bytes(_png(_noise(20, 100)), "small.png")
    with pytest.raises(ImageValidationError, match="blank"):
        load_image_bytes(_png(np.full((64, 64), 7, np.uint8)), "blank.png")


def test_missing_file(tmp_path):
    with pytest.raises(ImageValidationError, match="does not exist"):
        load_image(tmp_path / "nope.png")


def test_original_file_is_never_modified(tmp_path):
    p = tmp_path / "orig.png"
    Image.fromarray(_noise(90, 70)).save(p)
    before, mtime = hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns
    img = load_image(p)
    assert hashlib.sha256(p.read_bytes()).hexdigest() == before == img.file_sha256
    assert p.stat().st_mtime_ns == mtime


def test_resize_matches_torchvision_eval_transform():
    from torchvision.transforms import v2 as T
    g = _noise(256, 256, seed=3)
    expected = T.Compose([T.Resize(224, antialias=True)])(torch.from_numpy(g).unsqueeze(0))
    assert torch.equal(resize_uint8(g, 224), expected)


def test_model_input_normalisation():
    g = np.full((256, 256), 255, dtype=np.uint8)
    x = to_model_input(g, 224, MEAN, STD)
    assert x.shape == (1, 3, 224, 224) and x.dtype == torch.float32
    for c in range(3):
        assert torch.allclose(x[0, c], torch.tensor((1 - MEAN[c]) / STD[c]), atol=1e-6)


def test_from_gray256_validates_shape():
    with pytest.raises(ImageValidationError):
        from_gray256(np.zeros((10, 10), np.uint8))
    assert from_gray256(_noise(256, 256)).gray256.shape == (256, 256)


@pytest.mark.parametrize("fmt", ["TIFF", "EPS"])
def test_disguised_formats_never_reach_other_decoders(monkeypatch, fmt):
    """Regression (security review M1): non-allowed decoders must not run on disguised content."""
    from PIL import EpsImagePlugin, TiffImagePlugin
    calls = []
    monkeypatch.setattr(EpsImagePlugin, "Ghostscript", lambda *a, **k: calls.append("gs"))
    monkeypatch.setattr(TiffImagePlugin.TiffImageFile, "_open", lambda self: calls.append("tiff"))
    if fmt == "TIFF":
        buf = io.BytesIO()
        Image.fromarray(_noise(64, 64)).save(buf, "TIFF")
        data = buf.getvalue()
    else:
        data = (b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 64 64\n"
                b"newpath 0 0 moveto 64 64 lineto stroke showpage\n%%EOF\n")
    with pytest.raises(ImageValidationError, match="not a readable PNG, JPEG or BMP"):
        load_image_bytes(data, "scan.png")
    assert calls == []


def test_extreme_aspect_ratio_is_refused():
    """Regression (security review L1): the padded square must stay bounded."""
    with pytest.raises(ImageValidationError, match="per side"):
        load_image_bytes(_png(np.zeros((40, 9000), np.uint8) + _noise(40, 9000) // 2), "wide.png")


def test_elongated_image_is_accepted_with_a_warning():
    """Regression (QA-D6): an 8192 x 32 strip filled ~1 px of the model input without any warning."""
    img = load_image_bytes(_png(_noise(40, 400)), "strip.png")
    assert any("400 × 40" in w and "10%" in w for w in img.warnings)
    assert not load_image_bytes(_png(_noise(300, 400)), "normal.png").warnings
