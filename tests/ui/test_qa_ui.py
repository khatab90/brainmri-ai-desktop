"""QA tests that drive the real window (pytest-qt, offscreen) through failure paths and edge cases.

All files live in temp directories. The bundled checkpoints are loaded once per session (shared registry).
"""
from __future__ import annotations

import io
import struct
import zlib

import numpy as np
import pytest
from PIL import Image

from brainmri.core.labels import CLASSES, display_name

pytestmark = [pytest.mark.ui, pytest.mark.models]


# -- fixtures ------------------------------------------------------------------------------------
@pytest.fixture
def qa_window(qapp, qtbot, tmp_path, registry):
    from brainmri.ui.app import UNHANDLED_ERRORS, create_application
    from brainmri.ui.controller import AppController
    from brainmri.ui.main_window import MainWindow
    from brainmri.ui.settings import AppSettings
    create_application([])
    UNHANDLED_ERRORS.clear()
    controller = AppController(AppSettings(tmp_path / "settings"), None, registry_factory=lambda: registry)
    errors: list[tuple[str, str]] = []
    controller.errorOccurred.connect(lambda title, msg: errors.append((title, msg)))
    w = MainWindow(controller, restore_geometry=False)
    qtbot.addWidget(w)
    w.resize(1366, 768)
    w.show()
    controller.start()
    qtbot.waitUntil(lambda: not controller.models_loading and not controller.evaluation_loading, timeout=180_000)
    assert controller.analysis_ready and controller.model_ready("resnet50")
    yield w, controller, errors
    controller.shutdown(60_000)
    assert not UNHANDLED_ERRORS, UNHANDLED_ERRORS


@pytest.fixture
def phantom_file(tmp_path, phantom):
    p = tmp_path / "phantom.png"
    Image.fromarray(phantom).save(p)
    return p


def _encode(arr, fmt, mode=None, **kw) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode).save(buf, fmt, **kw)
    return buf.getvalue()


def _noise(h, w, c=None, seed=0):
    shape = (h, w) if c is None else (h, w, c)
    return np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)


def _png_bomb_header(width: int, height: int) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    body = chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(b"\0" * 999)) + chunk(b"IEND", b"")
    return b"\x89PNG\r\n\x1a\n" + body


def _load(qtbot, page, path) -> None:
    page.load_file(str(path))
    qtbot.waitUntil(lambda: page.loading_path is None, timeout=30_000)


def _analyse_and_save(qtbot, w, c, path) -> int:
    page = w.pages["new"]
    w.navigate("new")
    _load(qtbot, page, path)
    qtbot.waitUntil(page.analyze_button.isEnabled, timeout=30_000)
    page.analyze_button.click()
    qtbot.waitUntil(lambda: c.result is not None and c.result.image.file_name == path.name
                    and w.current_page() == "workspace", timeout=120_000)
    # Every analysis is saved to the history automatically; the Save button only appears for unsaved results.
    qtbot.waitUntil(lambda: c.result.record_id is not None and w.pages["workspace"].save_button.isHidden(),
                    timeout=60_000)
    assert w.toast.text() == f"Saved to history as analysis #{c.result.record_id}"
    return c.result.record_id


# -- New Analysis: malformed and unusual files -----------------------------------------------------
def test_new_analysis_rejects_malformed_files_and_recovers(qa_window, qtbot, tmp_path, phantom_file):
    w, c, errors = qa_window
    page = w.pages["new"]
    w.navigate("new")
    png = _encode(_noise(128, 128), "PNG")
    bad = {
        "empty.png": (b"", "is empty"),
        "truncated.png": (png[: len(png) // 2], "corrupted"),
        "tiff_disguised.png": (_encode(_noise(64, 64), "TIFF"), "not a readable PNG, JPEG or BMP"),
        "bomb.png": (_png_bomb_header(100_000, 100_000), "too large"),
        "tiny.png": (_encode(_noise(8, 8), "PNG"), "at least 32 px"),
        "blank.jpg": (_encode(np.full((64, 64, 3), 128, np.uint8), "JPEG"), "blank"),
    }
    # A valid file first, so every refusal must also clear the previous state.
    _load(qtbot, page, phantom_file)
    assert page.image is not None
    for name, (data, needle) in bad.items():
        p = tmp_path / name
        p.write_bytes(data)
        before = p.read_bytes()
        _load(qtbot, page, p)
        shown = page.validation.text.text()
        assert "cannot be analysed" in shown and needle in shown, (name, shown)
        assert page.image is None and not page.analyze_button.isEnabled(), name
        assert page.drop.preview.isHidden(), name
        assert p.read_bytes() == before, name
    _load(qtbot, page, phantom_file)                          # recovers after a refusal
    assert page.image is not None and page.analyze_button.isEnabled()
    assert errors == []                                       # refusals are inline messages, not error dialogs


def test_new_analysis_shows_colour_warning_and_rotated_dimensions(qa_window, qtbot, tmp_path):
    w, _c, _errors = qa_window
    page = w.pages["new"]
    w.navigate("new")
    arr = np.zeros((40, 80, 3), np.uint8)
    arr[:, :40] = (220, 40, 40)
    arr[:, 40:] = _noise(40, 40, 3)
    exif = Image.Exif()
    exif[0x0112] = 6
    p = tmp_path / "rotated_colour.jpg"
    p.write_bytes(_encode(arr, "JPEG", exif=exif.tobytes(), quality=95))
    _load(qtbot, page, p)
    assert page.image is not None and (page.image.width, page.image.height) == (40, 80)
    assert not page.warnings.isHidden() and "colour" in page.warnings.text.text()
    preview = page.drop.preview.image()
    assert preview is not None and preview.width() < preview.height()    # preview follows the EXIF rotation

    p16 = tmp_path / "sixteen_bit.png"
    Image.fromarray(np.random.default_rng(2).integers(0, 4000, (96, 96)).astype(np.uint16)).save(p16)
    _load(qtbot, page, p16)
    assert page.image is not None and page.warnings.isHidden()
    assert page.analyze_button.isEnabled()


# -- History: search, delete one, delete all, reopen after the original moved ----------------------
def _add_copy(c, record_id: int, name: str) -> int:
    rec = c.history.get(record_id)
    folder = c.history.folder(record_id)
    files = {rec.input_file: (folder / rec.input_file).read_bytes()}
    return c.history.add(created_at=rec.created_at, image_name=name, image_path=None, image_sha256=rec.image_sha256,
                         image_width=rec.image_width, image_height=rec.image_height, primary_model=rec.primary_model,
                         predicted_class=rec.predicted_class, confidence=rec.confidence, device=rec.device,
                         inference_ms=rec.inference_ms, predictions=rec.predictions, warnings=rec.warnings,
                         files=files, input_file=rec.input_file)


def test_history_search_delete_and_delete_all(qa_window, qtbot, phantom_file, monkeypatch):
    from brainmri.ui import dialogs
    w, c, errors = qa_window
    rid = _analyse_and_save(qtbot, w, c, phantom_file)
    pct = _add_copy(c, rid, "scan_100%.png")
    under = _add_copy(c, rid, "scan_a.png")
    plain = _add_copy(c, rid, "plain.png")
    page = w.pages["history"]
    w.navigate("history")
    qtbot.waitUntil(lambda: page.table.rowCount() == 4, timeout=10_000)

    def shown_ids():
        return {int(page.table.item(r, 0).data(256)) for r in range(page.table.rowCount())}

    for text, expected in (("%", {pct}), ("_", {pct, under}), ("100%", {pct}), ("x_y", set()), ("", None)):
        page.search.setText(text)
        want = expected if expected is not None else {rid, pct, under, plain}
        qtbot.waitUntil(lambda w_=want: shown_ids() == w_, timeout=5_000)
    assert "4 saved analyses" in page.summary.text()

    # Cancelled confirmation deletes nothing.
    monkeypatch.setattr(dialogs, "confirm", lambda *a, **k: False)
    assert page.select_record(plain)
    page.delete_selected()
    qtbot.wait(300)
    assert c.history.count() == 4

    monkeypatch.setattr(dialogs, "confirm", lambda *a, **k: True)
    assert page.select_record(plain)
    page.delete_selected()
    qtbot.waitUntil(lambda: c.history.count() == 3 and page.table.rowCount() == 3, timeout=10_000)
    assert not c.history.folder(plain).exists()
    assert c.result.record_id == rid                          # deleting another record keeps the current one saved

    page.delete_all()
    qtbot.waitUntil(lambda: c.history.count() == 0, timeout=10_000)
    qtbot.waitUntil(lambda: page.stack.currentIndex() == 1, timeout=5_000)    # empty state
    assert not page.delete_all_button.isEnabled()
    assert c.result.record_id is None                         # the open analysis is no longer marked as saved
    results = w.pages["workspace"]
    qtbot.waitUntil(results.save_button.isEnabled, timeout=30_000)
    assert results.save_button.text() == "Save to history"
    results.save_button.click()                               # and it can be saved again under a new id
    qtbot.waitUntil(lambda: c.result.record_id is not None, timeout=60_000)
    assert c.result.record_id > plain and c.history.count() == 1
    assert errors == []


def test_every_analysis_is_saved_and_a_failed_save_can_be_retried(qa_window, qtbot, phantom_file, monkeypatch):
    """Regression (0.3.0): analyses were only kept after "Save to history" was clicked, so users found an
    empty history. Each analysis is now saved automatically; if saving fails the result is still shown, the
    user is told, and the Save button appears so it can be retried."""
    from brainmri.core.errors import HistoryError
    w, c, errors = qa_window
    first = _analyse_and_save(qtbot, w, c, phantom_file)
    second = _analyse_and_save(qtbot, w, c, phantom_file)
    assert second != first and c.history.count() == 2
    w.navigate("history")
    qtbot.waitUntil(lambda: w.pages["history"].table.rowCount() == 2, timeout=10_000)
    qtbot.waitUntil(lambda: not c.busy, timeout=60_000)
    assert w.sidebar.busy_bar.isHidden() and w.sidebar.status_label.text() == "Ready"

    real_save = c.service.save

    def failing_save(result, note=""):
        raise HistoryError("The history folder is not writable.")

    monkeypatch.setattr(c.service, "save", failing_save)
    page = w.pages["new"]
    w.navigate("new")
    _load(qtbot, page, phantom_file)
    qtbot.waitUntil(page.analyze_button.isEnabled, timeout=30_000)
    page.analyze_button.click()
    qtbot.waitUntil(lambda: errors != [], timeout=120_000)
    assert errors[-1][0] == "Could not save the analysis" and "not writable" in errors[-1][1]
    assert w.current_page() == "workspace" and c.result.record_id is None and c.history.count() == 2
    ws = w.pages["workspace"]
    qtbot.waitUntil(ws.save_button.isEnabled, timeout=30_000)
    monkeypatch.setattr(c.service, "save", real_save)
    ws.save_button.click()
    qtbot.waitUntil(ws.save_button.isHidden, timeout=60_000)
    assert c.result.record_id is not None and c.history.count() == 3


def test_reopen_saved_analysis_after_original_moved(qa_window, qtbot, phantom_file, tmp_path):
    w, c, errors = qa_window
    rid = _analyse_and_save(qtbot, w, c, phantom_file)
    phantom_file.rename(tmp_path / "moved_away.png")
    c.result = None
    c.resultChanged.emit()
    c.open_saved(rid)
    qtbot.waitUntil(lambda: c.result is not None and c.result.record_id == rid
                    and w.current_page() == "workspace", timeout=30_000)
    page = w.pages["workspace"]
    qtbot.waitUntil(lambda: page.view is not None and not page.pending, timeout=60_000)
    assert "original file has moved or changed" in page.view_caption.text()
    assert page.view.overlay_original is None and page.view.overlay_input.shape == (256, 256, 3)
    assert errors == []


# -- Heatmap: rapid switching ends on the last selection ---------------------------------------------
def test_rapid_gradcam_switching_shows_the_last_request(qa_window, qtbot, phantom_file):
    from brainmri.core.labels import display_name
    w, c, errors = qa_window
    _analyse_and_save(qtbot, w, c, phantom_file)
    page = w.pages["workspace"]
    page.image_mode.set_current("side")
    qtbot.waitUntil(lambda: page.view is not None and not page.pending, timeout=60_000)
    # Fire changes without waiting for the background work in between.
    page.source_link.click()                                  # second opinion's heatmap
    page.set_target(0)
    page.set_target(3)
    page.opacity.setValue(70)
    page.source_link.click()                                  # back to the main heatmap
    page.set_target(2)
    qtbot.waitUntil(lambda: not page.pending and page.view is not None
                    and page.view.cam.model_key == "convnextv2_tiny" and page.view.cam.target_index == 2
                    and abs(page.view.alpha - 0.7) < 1e-9 and not c.busy, timeout=120_000)
    assert page.target.currentData() == 2 and page.source_link.text() == "Show its heatmap"
    assert f"heatmap for {display_name(CLASSES[2])}" in page.view_caption.text()
    assert errors == []


# -- Export failures are reported, not swallowed ----------------------------------------------------
def test_exports_into_a_missing_directory_report_errors(qa_window, qtbot, phantom_file, tmp_path):
    w, c, errors = qa_window
    _analyse_and_save(qtbot, w, c, phantom_file)
    missing = tmp_path / "no" / "such" / "dir"
    assert c.export_pdf(str(missing / "report.pdf"))
    qtbot.waitUntil(lambda: len(errors) == 1, timeout=60_000)
    assert errors[0][0] == "PDF export failed" and "does not exist" in errors[0][1]
    page = w.pages["workspace"]
    qtbot.waitUntil(lambda: page.view is not None and not page.pending, timeout=60_000)
    assert page.save_visualization_to(str(missing / "cam.png"))
    qtbot.waitUntil(lambda: len(errors) == 2, timeout=60_000)
    assert errors[1][0] == "Export failed" and "Could not write" in errors[1][1]
    assert not missing.exists()


# -- Layout at the minimum window size --------------------------------------------------------------
def test_card_text_is_not_clipped_at_minimum_size(qa_window, qtbot, phantom_file):
    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QLabel

    from brainmri.ui.widgets.basic import Card
    w, c, _errors = qa_window
    _analyse_and_save(qtbot, w, c, phantom_file)
    w.resize(w.minimumSize())
    cards = []
    for key in ("new", "workspace", "performance", "settings"):
        w.navigate(key)
        qtbot.wait(300)
        cards += [(key, card) for card in w.pages[key].findChildren(Card) if card.isVisible()]
    clipped = []
    for key, card in cards:
        w.navigate(key)
        qtbot.wait(50)
        if not card.isVisible():
            continue
        for lab in card.findChildren(QLabel):
            if not lab.isVisible() or not lab.text():
                continue
            left = lab.mapTo(card, QPoint(0, 0)).x()
            too_narrow = lab.minimumSizeHint().width() > lab.width()       # unbreakable text cut off
            too_short = lab.wordWrap() and lab.heightForWidth(lab.width()) > lab.height()   # wrapped lines cut off
            if left + lab.width() > card.width() or too_narrow or too_short:
                clipped.append(f"{key}: {lab.text()}")
    assert clipped == []


@pytest.mark.parametrize("size", [(1024, 680), (1366, 768), (1920, 1080)])
def test_pages_fit_the_window_without_page_scrolling(qa_window, qtbot, phantom_file, size):
    """Fixed layout: at each size no screen (or view mode) needs its fallback scroll bar, nothing overflows
    sideways, the main buttons are inside the window, and from 1366 x 768 up no panel scrolls either."""
    from PySide6.QtCore import QPoint, QRect

    from brainmri.ui.widgets.basic import ScrollPanel
    w, c, _errors = qa_window
    _analyse_and_save(qtbot, w, c, phantom_file)
    w.resize(*size)
    if size == (1024, 680):
        assert (w.width(), w.height()) == size          # the minimum window size is reachable
    key_buttons = {"new": ["analyze_button"], "workspace": ["new_button", "pdf_button"],
                   "history": ["open_button", "delete_all_button"], "settings": ["about_button"]}
    strict = size[0] >= 1366 and size[1] >= 768
    problems = []
    for key in w.pages:
        w.navigate(key)
        qtbot.wait(200)
        page = w.pages[key]
        modes = ["image", "heatmap", "side"] if key == "workspace" else [None]
        for mode in modes:
            if mode is not None:
                page.image_mode.set_current(mode)
                qtbot.wait(200)
            where = f"{key}/{mode}" if mode else key
            if page.page_scrolls():
                sa = page.scroll_area
                problems.append(f"{where}: page scrolls by {sa.verticalScrollBar().maximum()} px (viewport "
                                f"{sa.viewport().height()} px, minimum {sa.widget().minimumSizeHint().height()} px)")
            if page.content_overflows() or page.horizontalScrollBar().isVisible():
                problems.append(f"{where}: horizontal overflow")
            if strict:
                problems += [f"{where}: a panel scrolls" for p in page.findChildren(ScrollPanel)
                             if p.isVisible() and p.scrolls()]
        if key == "workspace":
            page.image_mode.set_current("image")
        for name in key_buttons.get(key, []):
            b = getattr(page, name)
            rect = QRect(b.mapTo(w, QPoint(0, 0)), b.size())
            if not b.isVisible() or not w.rect().contains(rect):
                problems.append(f"{key}: {name} not visible")
    assert problems == []


def test_history_is_a_plain_table_and_reports_a_missing_original_file(qa_window, qtbot, phantom_file):
    """The history lists analyses as plain text rows (no images); a moved or deleted original is reported as
    Missing with an explanation, and the analysis can still be opened."""
    from brainmri.ui.pages.history import COLUMNS, ORIGINAL_COLUMN, RESULT_COLUMN
    w, c, _errors = qa_window
    rid = _analyse_and_save(qtbot, w, c, phantom_file)
    page = w.pages["history"]
    w.resize(1366, 768)
    w.navigate("history")
    qtbot.waitUntil(lambda: page.table.rowCount() == 1, timeout=10_000)
    rec = c.history.get(rid)
    texts = [page.table.item(0, i).text() for i in range(len(COLUMNS))]
    assert texts[1] == phantom_file.name and texts[2] == display_name(rec.predicted_class)
    assert texts[4] == "ConvNeXt V2 Tiny" and texts[5] in ("Agrees", "Differs")
    # No thumbnails: only the result carries its group's small colour dot.
    assert [i for i in range(len(COLUMNS)) if not page.table.item(0, i).icon().isNull()] == [RESULT_COLUMN]
    assert page.table.iconSize().height() <= 12
    assert page.table.item(0, ORIGINAL_COLUMN).text() == "Available"
    phantom_file.unlink()                              # the user moved or deleted the original image
    page.refresh()
    item = page.table.item(0, ORIGINAL_COLUMN)
    assert item.text() == "Missing" and "no longer at its saved location" in item.toolTip()
    assert c.history.count() == 1                      # nothing was deleted or changed
    assert page.select_record(rid)
    page.open_selected()
    qtbot.waitUntil(lambda: w.current_page() == "workspace" and c.result.record_id == rid, timeout=60_000)


# -- Second opinion: agreement indicator and missing second analysis (FR-7) --------------------------
def test_second_opinion_indicator_and_missing_second_analysis(qa_window, qtbot, phantom_file):
    from dataclasses import replace

    from brainmri.core.model_specs import BASELINE_KEY, PRIMARY_KEY
    w, c, errors = qa_window
    _analyse_and_save(qtbot, w, c, phantom_file)
    page = w.pages["workspace"]
    r = c.result
    expected = "Agrees" if r.models_agree else "Differs"
    qtbot.waitUntil(lambda: page.agree_pill.text() == expected, timeout=10_000)
    assert page.source_link.isVisible()
    assert ("also indicates" if r.models_agree else "instead") in page.agree_text.text()
    # An analysis without a second opinion (e.g. it failed to start) is labelled, not hidden.
    c.result = replace(r, predictions={PRIMARY_KEY: r.primary}, record_id=None, gradcams=dict(r.gradcams))
    c.resultChanged.emit()
    qtbot.waitUntil(lambda: page.agree_pill.text() == "Not available", timeout=10_000)
    assert "not available" in page.agree_text.text() and not page.source_link.isVisible()
    assert BASELINE_KEY not in c.result.predictions
    assert errors == []


# -- Plain language: no model internals on the ordinary screens ---------------------------------------
def test_screens_show_no_model_or_training_details(qa_window, qtbot, phantom_file):
    """Every screen, view mode, the menus and the About dialog are free of architecture names and ML jargon;
    the developer diagnostics window (hidden shortcut) still shows them."""
    from PySide6.QtWidgets import QLabel, QStatusBar

    from brainmri.ui.text import find_technical_terms, has_technical_term
    w, c, errors = qa_window
    _analyse_and_save(qtbot, w, c, phantom_file)
    found = []
    for key in w.pages:
        w.navigate(key)
        qtbot.wait(150)
        page = w.pages[key]
        for mode in (["image", "heatmap", "side"] if key == "workspace" else [None]):
            if mode:
                page.image_mode.set_current(mode)
                qtbot.wait(150)
            found += [f"{key}/{mode}: {t}" for t in find_technical_terms(w)]
    assert w.menuBar().actions() == []                 # no menu bar: commands are buttons and shortcuts
    found += [f"shortcut: {a.text()}" for a in w.actions()
              if a is not w.act_diagnostics and has_technical_term(a.text())]
    about = w.show_about()
    found += [f"about: {t}" for t in find_technical_terms(about)]
    about.close()
    assert found == []
    assert w.findChildren(QStatusBar) == []            # no status bar: activity shows in the sidebar footer
    assert "ConvNeXt" not in w.toast.text() and "ResNet" not in w.toast.text()
    diag = w.show_diagnostics()
    texts = " ".join(lab.text() for lab in diag.findChildren(QLabel))
    assert "ConvNeXt V2 Tiny" in texts and "ResNet-50" in texts
    diag.close()
    assert errors == []


def test_processing_choice_only_with_a_usable_graphics_card(qa_window, qtbot, monkeypatch):
    """Regression (0.3.0): the installer build offered "GPU (NVIDIA)" and then showed a CUDA/PyTorch message.
    Without a usable graphics card Settings shows only plain processor information; the choice appears when one
    can be used, and the fallback message is plain language."""
    from brainmri.core.device import resolve_device
    from brainmri.ui.pages.settings import SettingsPage
    from brainmri.ui.text import find_technical_terms, has_technical_term
    _w, c, errors = qa_window
    pages = {}
    for usable in (False, True):
        monkeypatch.setattr("brainmri.ui.pages.settings.cuda_available", lambda u=usable: u)
        page = SettingsPage(c)
        qtbot.addWidget(page)
        page.resize(1100, 700)
        page.show()
        qtbot.wait(50)
        pages[usable] = page
    assert not pages[False].device_select.isVisible() and not pages[False].apply_button.isVisible()
    assert pages[True].device_select.isVisible() and pages[True].apply_button.isVisible()
    assert find_technical_terms(pages[False]) == [] and find_technical_terms(pages[True]) == []
    monkeypatch.setattr("brainmri.core.device.cuda_available", lambda: False)
    note = resolve_device("cuda").note
    assert note and not has_technical_term(note)
    assert errors == []


def test_model_choice_and_comparison_screen(qa_window, qtbot, phantom_file):
    """The main model is optional to choose (New Analysis selector, workspace link, Model Comparison button): the
    choice switches the open result at once, drives Model Performance and new analyses, and is saved with them."""
    w, c, errors = qa_window
    rid = _analyse_and_save(qtbot, w, c, phantom_file)
    r = c.result
    assert r.main_key == "convnextv2_tiny" and r.second is not None
    ws, new, comp, perf = (w.pages[k] for k in ("workspace", "new", "comparison", "performance"))
    assert ws.result_caption.text() == "RESULT · ConvNeXt V2 Tiny"
    assert ws.second_card.title_label.text() == "Second opinion · ResNet-50"
    assert "ConvNeXt V2 Tiny" in perf.subtitle_label.text()

    # Workspace: "Use as main result" swaps the models without a new analysis.
    w.navigate("workspace")
    qtbot.waitUntil(lambda: ws.swap_link.isVisible(), timeout=10_000)
    ws.swap_link.click()
    assert c.settings.main_model == "resnet50" and c.result is r and r.main_key == "resnet50"
    assert ws.result_caption.text() == "RESULT · ResNet-50"
    assert ws.predicted_text() == display_name(r.predictions["resnet50"].predicted_index)
    assert ws.second_card.title_label.text() == "Second opinion · ConvNeXt V2 Tiny"
    qtbot.waitUntil(lambda: ws.view is not None and ws.view.cam.model_key == "resnet50", timeout=60_000)
    assert new.model_select.currentData() == "resnet50"
    assert "ResNet-50" in perf.subtitle_label.text()
    # Model Performance follows the main model, and its own switch shows the other one without changing it.
    assert perf.model_select.current() == "resnet50"
    resnet_accuracy = perf.kpi["accuracy"].value.text()
    perf.model_select.set_current("convnextv2_tiny")
    assert "ConvNeXt V2 Tiny" in perf.subtitle_label.text() and c.settings.main_model == "resnet50"
    assert perf.kpi["accuracy"].value.text() == f"{c.evaluation.models['convnextv2_tiny'].metrics.accuracy:.1%}"
    assert resnet_accuracy == f"{c.evaluation.models['resnet50'].metrics.accuracy:.1%}"
    assert not perf.notes.is_expanded()            # the notes on what the figures mean start collapsed

    # Model Comparison: both models, the main one marked; its button switches back.
    w.navigate("comparison")
    qtbot.wait(100)
    cards = comp.cards
    assert cards["resnet50"].role.isVisible() and not cards["resnet50"].use_button.isVisible()
    assert cards["convnextv2_tiny"].use_button.isVisible()
    assert cards["convnextv2_tiny"].result.text() == display_name(r.predictions["convnextv2_tiny"].predicted_index)
    agree = r.models_agree
    assert comp.agree_pill.isVisible() and comp.agree_pill.text() == ("Models agree" if agree else "Models differ")
    assert not hasattr(comp, "table") and not hasattr(comp, "verdict")      # no test-set figures on this screen
    qtbot.waitUntil(cards["convnextv2_tiny"].use_button.isEnabled, timeout=60_000)
    cards["convnextv2_tiny"].use_button.click()
    assert c.settings.main_model == "convnextv2_tiny" and r.main_key == "convnextv2_tiny"

    # New Analysis selector: a new analysis uses the chosen model and saves it as the record's model.
    new.model_select.setCurrentIndex(new.model_select.findData("resnet50"))
    assert c.settings.main_model == "resnet50"
    w.navigate("new")
    _load(qtbot, new, phantom_file)
    qtbot.waitUntil(new.analyze_button.isEnabled, timeout=30_000)
    new.analyze_button.click()
    qtbot.waitUntil(lambda: c.result is not r and c.result is not None, timeout=120_000)
    assert c.result.main_key == "resnet50"
    qtbot.waitUntil(lambda: c.result.record_id is not None, timeout=60_000)   # saved automatically
    assert c.history.get(c.result.record_id).primary_model == "resnet50"
    assert c.history.get(rid).primary_model == "convnextv2_tiny"     # earlier records keep their model
    assert errors == []

