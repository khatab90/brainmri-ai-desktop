"""Desktop UI tests (pytest-qt, headless Qt platform); the end-to-end test drives the real window and models."""
from __future__ import annotations

import json
import threading

import matplotlib
import pytest
from PIL import Image

from brainmri.core.errors import ImageValidationError
from brainmri.core.labels import CLASSES, display_name
from conftest import ROOT

pytestmark = pytest.mark.ui
GOLDEN = json.loads((ROOT / "tests" / "golden" / "phantom_outputs.json").read_text(encoding="utf-8"))["phantom"]


@pytest.fixture
def app(qapp):
    from brainmri.ui.app import create_application
    return create_application([])


# -- helpers -------------------------------------------------------------------------------------
def test_format_helpers():
    from brainmri.ui import format as f
    assert f.pct(0.7558) == "75.6%"
    assert f.num(None) == "undefined" and f.num(0.98081) == "0.9808"
    assert f.ci([0.97, 0.99]) == "0.9700 – 0.9900" and f.ci(None) == "—" and f.ci([1]) == "—"
    assert f.human_bytes(512) == "512 B" and f.human_bytes(2048) == "2.0 KB" and f.human_bytes(3 * 1024**3) == "3.0 GB"
    assert f.short_hash("a" * 64, 8) == "a" * 8 + "…" and f.short_hash("abc") == "abc"
    assert f.grouped_hash("ab" * 16, 16).split() == ["ab" * 8, "ab" * 8]
    assert f.local_time("not a time") == "not a time"


def test_settings_round_trip_and_validation(app, tmp_path):
    from brainmri.ui.settings import AppSettings
    s = AppSettings(tmp_path)
    assert s.device_preference == "auto"
    s.device_preference = "cpu"
    s.last_directory = str(tmp_path)
    again = AppSettings(tmp_path)
    assert again.device_preference == "cpu" and again.last_directory == str(tmp_path)
    with pytest.raises(ValueError):
        s.device_preference = "tpu"


def test_settings_ignore_tampered_device_value(app, tmp_path):
    from brainmri.ui.settings import AppSettings
    (tmp_path / "settings.ini").write_text("[inference]\ndevice=quantum\n", encoding="utf-8")
    assert AppSettings(tmp_path).device_preference == "auto"


def test_main_model_setting_round_trip_and_tampered_value(app, tmp_path):
    from brainmri.ui.settings import AppSettings
    s = AppSettings(tmp_path)
    assert s.main_model == "convnextv2_tiny"                  # the recommended model unless the user changes it
    s.main_model = "resnet50"
    assert AppSettings(tmp_path).main_model == "resnet50"
    with pytest.raises(ValueError):
        s.main_model = "vgg16"
    (tmp_path / "settings.ini").write_text("[analysis]\nmain_model=unknown\n", encoding="utf-8")
    assert AppSettings(tmp_path).main_model == "convnextv2_tiny"


# -- background work -----------------------------------------------------------------------------
def test_task_runner_delivers_results_on_the_gui_thread(app, qtbot):
    from brainmri.ui.workers import TaskRunner
    runner = TaskRunner()
    gui = threading.get_ident()
    seen = {}

    def work():
        seen["worker"] = threading.get_ident()
        return 42

    with qtbot.waitSignal(runner.busyChanged, check_params_cb=lambda b: b is False, timeout=5000):
        runner.submit("testing", work, lambda r: seen.update(result=r, thread=threading.get_ident()))
    qtbot.waitUntil(lambda: "result" in seen)
    assert seen["result"] == 42 and seen["thread"] == gui and seen["worker"] != gui
    assert not runner.busy
    assert runner.shutdown(2000)


def test_task_runner_reports_expected_and_unexpected_errors(app, qtbot, tmp_path):
    from brainmri.ui.workers import TaskRunner
    runner = TaskRunner(tmp_path / "app.log")
    messages = []

    def known():
        raise ImageValidationError("'x.png' is not a readable PNG, JPEG or BMP image")

    def bug():
        raise KeyError("internal detail")

    runner.submit("reading the image", known, None, messages.append)
    runner.submit("analysing the image", bug, None, messages.append)
    qtbot.waitUntil(lambda: len(messages) == 2, timeout=5000)
    assert messages[0].startswith("'x.png' is not a readable")
    # Unexpected failures never show internals; they point to the log file instead.
    assert "internal detail" not in messages[1] and "KeyError" not in messages[1]
    assert "while analysing the image" in messages[1] and str(tmp_path / "app.log") in messages[1]
    with qtbot.waitSignal(runner.unhandledError, timeout=5000) as sig:
        runner.submit("doing something", bug)
    assert "while doing something" in sig.args[0]
    assert runner.shutdown(2000)


def test_task_runner_drops_callbacks_after_shutdown(app, qtbot):
    from brainmri.ui.workers import TaskRunner
    runner = TaskRunner()
    release = threading.Event()
    called = []
    runner.submit("waiting", lambda: release.wait(5), called.append)
    runner._accepting = False  # what shutdown() does first; the window is closing
    release.set()
    assert runner.wait_idle(5000)
    qtbot.wait(100)
    assert called == []


# -- widgets -------------------------------------------------------------------------------------
def test_card_with_empty_subtitle_can_be_updated(app, qtbot):
    """Regression: a Card created with subtitle "" had no label, so updating it raised AttributeError."""
    from brainmri.ui.widgets.basic import Card
    card = Card("Original image", "")
    qtbot.addWidget(card)
    assert card.subtitle_label is not None and card.subtitle_label.isHidden()
    card.set_subtitle("Original file, 512 × 512 px")
    assert card.subtitle_label.text() == "Original file, 512 × 512 px" and not card.subtitle_label.isHidden()
    card.set_subtitle("")
    assert card.subtitle_label.isHidden()
    assert Card("No subtitle").subtitle_label is None


def test_checked_segment_keeps_the_width_it_was_sized_for(app):
    """Regression: the checked segment switched to a bolder font than its size hint was computed with, so its
    text was clipped on Windows ("ConvNeXt V2 Tiny" on the metrics page). Qt applies pseudo-state fonts only
    when painting, so the rule itself is checked."""
    import re

    from brainmri.ui import theme
    rules = re.findall(r"([^{}]*):checked[^{}]*\{([^}]*)\}", theme.stylesheet())
    segment_rules = [body for selector, body in rules if "segmented" in selector]
    assert segment_rules
    assert not any(re.search(r"font(-weight|-size)?\s*:", body) for body in segment_rules)


def test_cpu_device_label_grammar():
    from brainmri.core.device import cpu_label
    assert cpu_label(1) == "CPU (1 thread)" and cpu_label(4) == "CPU (4 threads)"


def test_collapsible_section_starts_collapsed_and_toggles(app, qtbot):
    from brainmri.ui.widgets.basic import CollapsibleSection, label
    section = CollapsibleSection("Analysis details")
    section.body.addWidget(label("inference 80 ms"))
    qtbot.addWidget(section)
    seen = []
    section.toggled.connect(seen.append)
    assert not section.is_expanded() and section.content.isHidden()
    section.toggle.click()
    assert section.is_expanded() and not section.content.isHidden() and seen == [True]
    section.set_expanded(False)
    assert section.content.isHidden() and not section.toggle.isChecked() and seen == [True, False]


def test_page_body_fits_the_window_and_long_content_scrolls_inside_its_panel(app, qtbot):
    """The fixed-layout contract: tall content scrolls inside a ScrollPanel, never the whole page, and a
    panel never asks for less width than its content (so nothing is clipped sideways)."""
    from brainmri.ui.widgets.basic import ScrollPanel, label
    from brainmri.ui.widgets.image_view import ImageView
    from brainmri.ui.widgets.page import Page
    page = Page("Title", "Subtitle " * 20)
    view = ImageView("x", min_height=120, fill=True)
    page.body.addWidget(view, 1)
    panel = ScrollPanel()
    for i in range(60):
        panel.body.addWidget(label(f"Line {i} " + "long wrapping text " * 8))
    page.body.addWidget(panel, 1)
    qtbot.addWidget(page)
    page.resize(900, 600)
    page.show()
    qtbot.waitUntil(lambda: panel.verticalScrollBar().maximum() > 0, timeout=5_000)
    assert not page.page_scrolls() and panel.scrolls()
    assert not page.content_overflows() and not page.horizontalScrollBar().isVisible()
    assert view.height() > 120                       # the image takes the remaining space
    assert panel.minimumSizeHint().width() >= panel.widget().minimumSizeHint().width()
    page.resize(900, 260)                            # smaller than the page minimum: the fallback scroll appears
    qtbot.waitUntil(page.page_scrolls, timeout=5_000)


def test_about_developer_is_the_licence_copyright_holder():
    from brainmri import DEVELOPER
    assert f"Copyright (c) 2026 {DEVELOPER}" in (ROOT / "LICENSE").read_text(encoding="utf-8")


def test_charts_ignore_a_user_matplotlib_dpi(app, qtbot, monkeypatch):
    """Regression: a matplotlibrc with figure.dpi=200 made every chart's text twice as large."""
    from brainmri.ui.theme import CHART_DPI
    from brainmri.ui.widgets.charts import ChartCanvas
    monkeypatch.setitem(matplotlib.rcParams, "figure.dpi", 200)
    canvas = ChartCanvas()
    qtbot.addWidget(canvas)
    assert canvas.figure.dpi == CHART_DPI == 100


def test_app_icon_files_match_the_svg_source(app):
    icons = ROOT / "src" / "brainmri" / "resources" / "icons"
    png = Image.open(icons / "app.png")
    assert png.size == (256, 256) and png.mode == "RGBA"
    ico = Image.open(icons / "app.ico")
    assert {(16, 16), (32, 32), (48, 48), (256, 256)} <= set(ico.info["sizes"])


# -- the real window -----------------------------------------------------------------------------
@pytest.fixture
def window(app, qtbot, tmp_path):
    from brainmri.ui.controller import AppController
    from brainmri.ui.main_window import MainWindow
    from brainmri.ui.settings import AppSettings
    controller = AppController(AppSettings(tmp_path / "settings"), None)
    w = MainWindow(controller, restore_geometry=False)
    qtbot.addWidget(w)
    w.resize(1366, 768)
    w.show()
    controller.start()
    qtbot.waitUntil(lambda: not controller.models_loading and not controller.evaluation_loading, timeout=180_000)
    yield w, controller
    controller.shutdown(30_000)


@pytest.mark.models
def test_end_to_end_analysis_in_the_window(window, qtbot, tmp_path, phantom):
    from brainmri.core.model_specs import PRIMARY_KEY
    w, c = window
    assert c.analysis_ready and c.evaluation is not None, c.evaluation_error
    assert w.current_page() == "new"                       # the application opens directly into New Analysis

    # A file that is not an image is rejected with a message, without crashing or enabling Analyze.
    # The name contains markup-like text: it must be shown literally (escaped), never interpreted as HTML.
    bad = tmp_path / "notes&amp;.png"
    bad.write_text("not an image", encoding="utf-8")
    new = w.pages["new"]
    w.navigate("new")
    new.load_file(str(bad))
    qtbot.waitUntil(lambda: new.loading_path is None, timeout=30_000)
    assert new.image is None and not new.analyze_button.isEnabled()
    shown = new.validation.text.text()
    assert "cannot be analysed" in shown and "notes&amp;amp;.png" in shown
    assert not new.validation.text.openExternalLinks()

    good = tmp_path / "phantom.png"
    Image.fromarray(phantom).save(good)
    new.load_file(str(good))
    qtbot.waitUntil(lambda: new.loading_path is None and new.analyze_button.isEnabled(), timeout=30_000)
    new.analyze_button.click()
    qtbot.waitUntil(lambda: c.result is not None and w.current_page() == "workspace", timeout=120_000)
    assert w.sidebar.buttons["new"].isChecked()            # the workspace belongs to New Analysis

    results = w.pages["workspace"]
    expected = GOLDEN[PRIMARY_KEY]["probabilities"]
    assert results.probabilities() == pytest.approx(expected, abs=1e-4)
    assert results.predicted_text() == display_name(max(range(len(CLASSES)), key=expected.__getitem__))

    qtbot.waitUntil(results.save_button.isEnabled, timeout=60_000)
    results.save_button.click()
    qtbot.waitUntil(lambda: c.result.record_id is not None, timeout=60_000)
    assert c.history.count() == 1
    w.navigate("history")
    qtbot.waitUntil(lambda: w.pages["history"].table.rowCount() == 1, timeout=10_000)

    # Every page lays out at the minimum window size without horizontal clipping or a page-level scroll bar.
    w.resize(w.minimumSize())
    for key in w.pages:
        w.navigate(key)
        qtbot.wait(150)
        page = w.pages[key]
        assert not page.content_overflows(), key
        assert not page.horizontalScrollBar().isVisible(), key
        assert not page.page_scrolls(), key

    from brainmri.ui.app import UNHANDLED_ERRORS
    assert not UNHANDLED_ERRORS


def test_tooltips_and_elided_labels_show_markup_literally(app, qtbot):
    """Regression: Qt renders markup-like tooltips and AutoText labels as HTML (possible in Linux file names)."""
    from PySide6.QtCore import Qt

    from brainmri.ui.widgets.basic import ElidedLabel, plain_tooltip
    assert plain_tooltip("<img src=x>&.png") == "<p>&lt;img src=x&gt;&amp;.png</p>"
    assert plain_tooltip("") == ""
    lbl = ElidedLabel("<b>scan</b>.png")
    qtbot.addWidget(lbl)
    assert lbl.textFormat() == Qt.TextFormat.PlainText and lbl.toolTip() == plain_tooltip("<b>scan</b>.png")


def test_preview_comes_from_the_validated_bytes(app, qtbot, tmp_path, phantom):
    """Regression: the preview was decoded again by Qt's image plugins, outside the PNG/JPEG/BMP allow-list."""
    import numpy as np

    from brainmri.ui.controller import AppController
    from brainmri.ui.settings import AppSettings
    c = AppController(AppSettings(tmp_path / "settings"), None)
    path = tmp_path / "phantom.png"
    Image.fromarray(phantom).save(path)
    got = {}
    c.open_image(str(path), lambda o: got.setdefault("opened", o), lambda m: got.setdefault("error", m))
    qtbot.waitUntil(lambda: bool(got), timeout=10_000)
    assert "error" not in got
    opened = got["opened"]
    assert isinstance(opened.preview, np.ndarray) and np.array_equal(opened.preview, phantom)
    assert c.shutdown(5000)
