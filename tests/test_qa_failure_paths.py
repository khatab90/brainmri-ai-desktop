"""QA failure-path tests: malformed and unusual input files, history edge cases and PDF export failures.

Every file is created in a temp directory. Tests that need the trained checkpoints carry the ``models`` marker.
"""
from __future__ import annotations

import hashlib
import io
import os
import stat
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from brainmri.core.errors import HistoryError, ImageValidationError, ReportError
from brainmri.core.preprocessing import MAX_FILE_BYTES, MAX_SIDE, load_gray_original, load_image
from brainmri.storage.history import HistoryStore


# -- helpers -------------------------------------------------------------------------------------
def _noise(h, w, c=None, seed=0, high=256, dtype=np.uint8):
    shape = (h, w) if c is None else (h, w, c)
    return np.random.default_rng(seed).integers(0, high, shape).astype(dtype)


def _encode(arr, fmt, mode=None, **kw) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode).save(buf, fmt, **kw)
    return buf.getvalue()


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def _png_header_only(width: int, height: int, bit_depth: int = 8, color_type: int = 0) -> bytes:
    """A tiny PNG whose IHDR claims ``width`` x ``height`` (decompression-bomb style header)."""
    ihdr = struct.pack(">IIBBBBB", width, height, bit_depth, color_type, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(b"\x00" * 1000))
            + _chunk(b"IEND", b""))


def _png_rgb16(width: int, height: int) -> bytes:
    rng = np.random.default_rng(5)
    rows = b"".join(b"\x00" + rng.integers(0, 65535, width * 3).astype(">u2").tobytes() for _ in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 16, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(rows)) + _chunk(b"IEND", b"")


def _write(tmp_path: Path, name: str, data: bytes) -> Path:
    p = tmp_path / name
    p.write_bytes(data)
    return p


def _fingerprint(p: Path) -> tuple[str, int, int]:
    st = p.stat()
    return hashlib.sha256(p.read_bytes()).hexdigest(), st.st_size, st.st_mtime_ns


_PNG = _encode(_noise(128, 128), "PNG")
_JPG = _encode(_noise(128, 128, 3), "JPEG")


def _corrupt_idat() -> bytes:
    data = bytearray(_PNG)
    data[100:140] = b"\x00" * 40
    return bytes(data)


def _bad_ihdr_crc() -> bytes:
    data = bytearray(_PNG)
    data[29] ^= 0xFF          # inside the IHDR CRC
    return bytes(data)


# -- refused files -------------------------------------------------------------------------------
REFUSED = [
    ("zero_bytes.png", b"", "empty"),
    ("truncated_half.png", _PNG[: len(_PNG) // 2], "corrupted"),
    ("truncated_no_iend.png", _PNG[:-12], "corrupted"),
    ("truncated_half.jpg", _JPG[: len(_JPG) // 2], "corrupted"),
    ("corrupt_idat.png", _corrupt_idat(), "corrupted"),
    ("bad_ihdr_crc.png", _bad_ihdr_crc(), "not a readable PNG, JPEG or BMP"),
    ("tiff_renamed.png", _encode(_noise(64, 64), "TIFF"), "not a readable PNG, JPEG or BMP"),
    ("float_tiff_renamed.png", _encode(np.random.default_rng(1).random((64, 64)).astype(np.float32), "TIFF"),
     "not a readable PNG, JPEG or BMP"),
    ("webp_renamed.jpg", _encode(_noise(64, 64, 3), "WEBP"), "not a readable PNG, JPEG or BMP"),
    ("gif_renamed.bmp", _encode(_noise(64, 64), "GIF"), "not a readable PNG, JPEG or BMP"),
    ("bmp_truncated.bmp", _encode(_noise(64, 64), "BMP")[:200], "corrupted"),
    ("bomb_100000x100000.png", _png_header_only(100_000, 100_000), "too large"),
    ("bomb_20000x20000.png", _png_header_only(20_000, 20_000), "too large"),
    ("bomb_6000x5000.png", _png_header_only(6000, 5000), "25,000,000 pixels"),
    ("bomb_9000x10.png", _png_header_only(9000, 10), "per side"),
    ("tiny_8x8.png", _encode(_noise(8, 8), "PNG"), "at least 32 px"),
    ("thin_500x31.png", _encode(_noise(31, 500), "PNG"), "at least 32 px"),
    ("too_wide.png", _encode(_noise(32, MAX_SIDE + 1), "PNG"), "per side"),
    ("blank_white.png", _encode(np.full((64, 64), 255, np.uint8), "PNG"), "blank"),
    ("flat_16bit.png", _encode(np.full((96, 96), 1234, np.uint16), "PNG"), "blank"),
    ("fully_transparent.png", _encode(np.dstack([_noise(64, 64, 3), np.zeros((64, 64), np.uint8)]), "PNG", "RGBA"),
     "blank"),
]


@pytest.mark.parametrize("name,data,match", REFUSED, ids=[r[0] for r in REFUSED])
def test_malformed_files_are_refused_with_a_specific_message(tmp_path, name, data, match):
    p = _write(tmp_path, name, data)
    before = _fingerprint(p)
    with pytest.raises(ImageValidationError, match=match) as info:
        load_image(p)
    assert name in str(info.value)                       # the message names the file
    assert _fingerprint(p) == before                     # never modified, even when refused


def test_unsupported_extension_is_refused_before_reading(tmp_path):
    p = _write(tmp_path, "scan.tif", _encode(_noise(64, 64), "TIFF"))
    with pytest.raises(ImageValidationError, match="unsupported extension"):
        load_image(p)


def test_directory_with_image_extension_is_refused(tmp_path):
    d = tmp_path / "folder.png"
    d.mkdir()
    with pytest.raises(ImageValidationError, match="not a file"):
        load_image(d)


def test_file_above_the_size_limit_is_refused_without_decoding(tmp_path):
    p = tmp_path / "huge.png"
    with p.open("wb") as f:
        f.write(_PNG)
        f.truncate(MAX_FILE_BYTES + 1)
    with pytest.raises(ImageValidationError, match="MB are refused"):
        load_image(p)


# -- accepted unusual files ----------------------------------------------------------------------
ACCEPTED = [
    # name, data, expected (format, mode, width, height, was_color)
    ("upper_case.PNG", _PNG, ("PNG", "L", 128, 128, False)),
    ("upper_case.JPEG", _JPG, ("JPEG", "RGB", 128, 128, True)),
    ("jpeg_content.png", _JPG, ("JPEG", "RGB", 128, 128, True)),          # content decides, not extension
    ("png_content.jpg", _PNG, ("PNG", "L", 128, 128, False)),
    ("gray_16bit.png", _encode(_noise(96, 96, high=4000, dtype=np.uint16), "PNG"), ("PNG", None, 96, 96, False)),
    ("rgb_16bit.png", _png_rgb16(64, 64), ("PNG", "RGB", 64, 64, True)),
    ("rgba.png", _encode(_noise(64, 64, 4), "PNG", "RGBA"), ("PNG", "RGBA", 64, 64, True)),
    ("gray_alpha.png", _encode(_noise(64, 64, 2), "PNG", "LA"), ("PNG", "LA", 64, 64, False)),
    ("bilevel.png", _encode(_noise(64, 64) > 127, "PNG"), ("PNG", "1", 64, 64, False)),
    ("cmyk.jpg", _encode(_noise(64, 64, 4), "JPEG", "CMYK"), ("JPEG", "CMYK", 64, 64, True)),
    ("progressive.jpg", _encode(_noise(64, 64, 3), "JPEG", progressive=True), ("JPEG", "RGB", 64, 64, True)),
    ("rgba.bmp", _encode(_noise(64, 64, 4), "BMP", "RGBA"), ("BMP", None, 64, 64, True)),
    ("min_32x32.png", _encode(_noise(32, 32), "PNG"), ("PNG", "L", 32, 32, False)),
    ("max_side.png", _encode(_noise(32, MAX_SIDE), "PNG"), ("PNG", "L", MAX_SIDE, 32, False)),
]


@pytest.mark.parametrize("name,data,expected", ACCEPTED, ids=[a[0] for a in ACCEPTED])
def test_unusual_but_valid_files_are_accepted(tmp_path, name, data, expected):
    p = _write(tmp_path, name, data)
    before = _fingerprint(p)
    img = load_image(p)
    fmt, mode, w, h, colour = expected
    assert (img.format, img.width, img.height, img.was_color) == (fmt, w, h, colour)
    if mode is not None:
        assert img.mode == mode
    assert img.gray256.shape == (256, 256) and img.gray256.dtype == np.uint8
    assert img.file_sha256 == before[0] and _fingerprint(p) == before
    assert any("colour" in w for w in img.warnings) == colour


def test_multi_frame_png_warns_that_only_the_first_frame_is_used(tmp_path):
    frames = [Image.fromarray(_noise(64, 64, seed=s)) for s in range(2)]
    p = tmp_path / "animated.png"
    frames[0].save(p, "PNG", save_all=True, append_images=frames[1:])
    img = load_image(p)
    assert any("first frame" in w for w in img.warnings)


def _two_colour_jpeg(orientation: int | None) -> bytes:
    arr = np.zeros((40, 80, 3), np.uint8)
    arr[:, :40] = (255, 255, 255)         # left half white, right half black (stored orientation)
    kw = {}
    if orientation is not None:
        exif = Image.Exif()
        exif[0x0112] = orientation
        kw["exif"] = exif.tobytes()
    return _encode(arr, "JPEG", quality=95, **kw)


@pytest.mark.parametrize("orientation,size,bright", [
    (3, (80, 40), "right"),       # 180 degrees: white half moves to the right
    (6, (40, 80), "top"),         # 90 degrees clockwise: the left half becomes the top
    (8, (40, 80), "bottom"),      # 90 degrees counter-clockwise: the left half becomes the bottom
])
def test_exif_orientation_is_applied_to_geometry_and_pixels(tmp_path, orientation, size, bright):
    p = _write(tmp_path, f"exif_{orientation}.jpg", _two_colour_jpeg(orientation))
    img = load_image(p)
    assert (img.width, img.height) == size
    g = img.gray256.astype(float)
    if bright == "right":
        assert g[96:160, 160:250].mean() > 200 and g[96:160, 6:96].mean() < 50
    elif bright == "top":
        assert g[6:96, 96:160].mean() > 200 and g[160:250, 96:160].mean() < 50
    else:
        assert g[160:250, 96:160].mean() > 200 and g[6:96, 96:160].mean() < 50
    # the display original follows the same orientation
    orig = load_gray_original(p, img.file_sha256)
    assert orig is not None and orig.shape == (size[1], size[0])


@pytest.mark.parametrize("exif", [b"bad-orientation", b"Exif\x00\x00" + b"\xff" * 64], ids=["orientation99", "garbage"])
def test_invalid_exif_does_not_crash(tmp_path, exif):
    if exif == b"bad-orientation":
        e = Image.Exif()
        e[0x0112] = 99
        exif = e.tobytes()
    p = _write(tmp_path, "bad_exif.jpg", _encode(_noise(40, 80, 3), "JPEG", exif=exif))
    img = load_image(p)
    assert (img.width, img.height) == (80, 40)


# -- original file moved or changed after analysis -----------------------------------------------
def test_display_original_is_unavailable_after_move_or_change(tmp_path):
    p = _write(tmp_path, "scan.png", _encode(_noise(64, 64), "PNG"))
    img = load_image(p)
    assert load_gray_original(p, img.file_sha256) is not None
    moved = p.rename(tmp_path / "moved.png")
    assert load_gray_original(p, img.file_sha256) is None                       # moved away
    moved.rename(p)
    Image.fromarray(_noise(64, 64, seed=9)).save(p)                             # same path, new content
    assert load_gray_original(p, img.file_sha256) is None
    p.write_bytes(b"")                                                          # now empty
    assert load_gray_original(p, img.file_sha256) is None


# -- history edge cases --------------------------------------------------------------------------
def _add(store: HistoryStore, name: str, cls: str = "glioma") -> int:
    return store.add(created_at="2026-12-10T10:00:00+00:00", image_name=name, image_path=None,
                     image_sha256="b" * 64, image_width=64, image_height=64, primary_model="convnextv2_tiny",
                     predicted_class=cls, confidence=0.5, device="cpu", inference_ms=1.0,
                     predictions=[], warnings=[], files={"input_256.png": b"x"}, input_file="input_256.png")


def test_history_search_treats_wildcards_quotes_and_backslashes_literally(tmp_path):
    s = HistoryStore(tmp_path)
    ids = {n: _add(s, n) for n in ["100%_done.png", "1000_done.png", "plain.png", "o'brien.png", "back\\slash.png",
                                   "SCAN_upper.png"]}
    assert [r.id for r in s.list(search="%")] == [ids["100%_done.png"]]
    assert {r.id for r in s.list(search="_")} == {ids["100%_done.png"], ids["1000_done.png"], ids["SCAN_upper.png"]}
    assert [r.id for r in s.list(search="0%_")] == [ids["100%_done.png"]]
    assert s.list(search="p%n") == [] and s.list(search="p_ain") == []
    assert [r.id for r in s.list(search="o'b")] == [ids["o'brien.png"]]
    assert [r.id for r in s.list(search="k\\s")] == [ids["back\\slash.png"]]
    assert [r.id for r in s.list(search="scan_UP")] == [ids["SCAN_upper.png"]]      # case-insensitive (ASCII)
    assert s.list(search="'; DROP TABLE analyses; --") == [] and s.count() == len(ids)


def test_history_delete_one_then_delete_all(tmp_path):
    s = HistoryStore(tmp_path)
    a, b, c = (_add(s, f"{i}.png") for i in range(3))
    assert s.delete(b) and not s.folder(b).exists() and s.get(b) is None
    assert {r.id for r in s.list()} == {a, c}
    assert not s.delete(b) and not s.delete(9999)                 # deleting twice / unknown ids is harmless
    assert s.delete_all() == 2 and s.count() == 0 and s.list() == []
    assert s.delete_all() == 0
    # ids are never reused after deletion, so stale references cannot open a different analysis
    assert _add(s, "new.png") > c
    assert HistoryStore(tmp_path).count() == 1                    # survives a restart


def test_history_on_an_unusable_location_raises_history_error(tmp_path):
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x", encoding="utf-8")
    with pytest.raises(HistoryError, match="Cannot open the analysis history"):
        HistoryStore(blocker)


def test_history_with_a_corrupted_database_file_raises_history_error(tmp_path):
    (tmp_path / "history.sqlite3").write_bytes(b"this is not a sqlite database" * 100)
    with pytest.raises(HistoryError):
        HistoryStore(tmp_path)


def test_update_gradcam_for_a_deleted_record_raises_history_error(tmp_path):
    s = HistoryStore(tmp_path)
    rid = _add(s, "x.png")
    s.delete(rid)
    with pytest.raises(HistoryError):
        s.update_gradcam(rid, "glioma", "gradcam.png", b"png")


# -- service + PDF report with the real models ----------------------------------------------------
@pytest.fixture
def service(registry, tmp_path):
    from brainmri.core.device import resolve_device
    from brainmri.services.analysis import AnalysisService
    svc = AnalysisService(registry, HistoryStore(tmp_path / "hist"), resolve_device("cpu"))
    assert svc.load_models() == {"convnextv2_tiny": None, "resnet50": None}
    return svc


@pytest.fixture
def analysed(service, tmp_path, phantom):
    p = tmp_path / "phantom.png"
    Image.fromarray(phantom).save(p)
    return p, service.analyze(service.open_image(p))


@pytest.mark.models
def test_reopen_after_original_moved_uses_stored_input(service, analysed, tmp_path):
    p, res = analysed
    rid = service.save(res)
    p.rename(tmp_path / "elsewhere.png")
    again = service.open_saved(rid)
    assert service.original_gray(again) is None                     # falls back to the stored 256 px input
    assert np.array_equal(again.image.gray256, res.image.gray256)
    assert (again.image.width, again.image.height) == (res.image.width, res.image.height)
    cam = service.gradcam(again, "resnet50", 3)
    assert np.isfinite(cam.cam).all() and service.overlay_on_input(again, cam).shape == (256, 256, 3)


@pytest.mark.models
def test_open_deleted_or_damaged_record_raises_history_error(service, analysed):
    _, res = analysed
    rid = service.save(res)
    (service.history.folder(rid) / "input_256.png").unlink()
    with pytest.raises(HistoryError, match="missing"):
        service.open_saved(rid)
    service.history.delete(rid)
    with pytest.raises(HistoryError, match="no longer exists"):
        service.open_saved(rid)


@pytest.mark.models
def test_switching_gradcam_model_and_target_repeatedly_is_stable(service, analysed):
    _, res = analysed
    first = {}
    for _ in range(2):
        for model_key in ("convnextv2_tiny", "resnet50"):
            for target in range(4):
                cam = service.gradcam(res, model_key, target)
                assert cam.model_key == model_key and cam.target_index == target
                assert np.isfinite(cam.cam).all() and cam.cam.min() >= 0 and cam.cam.max() <= 1
                first.setdefault((model_key, target), cam)
                assert cam is first[(model_key, target)]                 # cached, not recomputed
    assert len(res.gradcams) == 8
    for key in ("convnextv2_tiny", "resnet50"):                          # no hooks leak into the models
        module = service.registry.loaded(key, service.device.device).module
        assert all(not m._forward_hooks and not m._backward_hooks for m in module.modules())


@pytest.mark.models
def test_pdf_into_missing_directory_raises_report_error(service, analysed, tmp_path, qapp):
    from brainmri.services.report import write_pdf_report
    _, res = analysed
    target = tmp_path / "does" / "not" / "exist" / "report.pdf"
    with pytest.raises(ReportError, match="does not exist"):
        write_pdf_report(target, res, service, None)
    assert not target.parent.exists()


@pytest.mark.models
def test_pdf_onto_a_directory_raises_report_error(service, analysed, tmp_path, qapp):
    from brainmri.services.report import write_pdf_report
    _, res = analysed
    (tmp_path / "taken.pdf").mkdir()
    with pytest.raises(ReportError):
        write_pdf_report(tmp_path / "taken.pdf", res, service, None)


@pytest.mark.models
def test_pdf_over_an_existing_file_that_cannot_be_opened_is_an_error(service, analysed, tmp_path, qapp, monkeypatch):
    """Simulates a target the PDF writer cannot open (read-only, or locked by a PDF viewer on Windows)."""
    from PySide6.QtGui import QPdfWriter

    import brainmri.services.report as report
    _, res = analysed
    stale = tmp_path / "report.pdf"
    stale.write_bytes(b"%PDF-1.4 previous report")
    unopenable = tmp_path / "missing-dir" / "x.pdf"      # QPdfWriter fails to open this, like a locked file
    monkeypatch.setattr(report, "QPdfWriter", lambda _path: QPdfWriter(str(unopenable)))
    with pytest.raises(ReportError):
        report.write_pdf_report(stale, res, service, None)


@pytest.mark.models
@pytest.mark.skipif(sys.platform != "win32" and hasattr(os, "geteuid") and os.geteuid() == 0,
                    reason="root ignores the read-only permission on POSIX")
def test_pdf_over_a_read_only_existing_file_is_an_error(service, analysed, tmp_path, qapp):
    from brainmri.services.report import write_pdf_report
    _, res = analysed
    stale = tmp_path / "report.pdf"
    stale.write_bytes(b"%PDF-1.4 previous report")
    os.chmod(stale, stat.S_IREAD)
    try:
        with pytest.raises(ReportError):
            write_pdf_report(stale, res, service, None)
    finally:
        os.chmod(stale, stat.S_IREAD | stat.S_IWRITE)
