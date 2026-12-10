"""Automated UI smoke run (``--smoke-ui OUTDIR``): drives the real UI end to end and records evidence.

Waits for the models, analyses a synthetic phantom through the New Analysis page, saves it, computes
Grad-CAM for two targets, exports a PDF report and a Grad-CAM PNG, visits every page at each requested
window size (checking that no page needs its fallback scroll bar and that the main buttons are visible) and
saves a screenshot per page and tab, then writes ``smoke.json`` and exits 0 (all checks passed)
or 1. The phantom is a deterministic synthetic test pattern, not an MRI.
"""
from __future__ import annotations

import json
import logging
import tempfile
import time
import traceback
from collections.abc import Callable
from pathlib import Path

from PIL import Image
from PySide6.QtCore import QEventLoop, QPoint, QRect, QSize, QTimer
from PySide6.QtWidgets import QApplication

from brainmri import __version__
from brainmri.core.labels import NUM_CLASSES, display_name
from brainmri.selftest import make_phantom
from brainmri.ui.controller import AppController, ModelState
from brainmri.ui.main_window import NAV_ITEMS, MainWindow

log = logging.getLogger(__name__)
TIMEOUT_S = 180


class SmokeTimeout(Exception):
    pass


class SmokeDriver:
    def __init__(self, window: MainWindow, controller: AppController, out_dir: Path, sizes: list[str]):
        self.w, self.c, self.out = window, controller, Path(out_dir)
        self.sizes = sizes
        self.deadline = time.monotonic() + TIMEOUT_S
        self.checks: dict[str, dict] = {}
        self.screenshots: list[str] = []

    # -- helpers --------------------------------------------------------------------------------
    def _pump(self, ms: int) -> None:
        loop = QEventLoop()
        QTimer.singleShot(ms, loop.quit)
        loop.exec()

    def _wait(self, predicate: Callable[[], bool], what: str, timeout: float = 120) -> None:
        end = min(time.monotonic() + timeout, self.deadline)
        while not predicate():
            if time.monotonic() > end:
                raise SmokeTimeout(f"timed out waiting for {what}")
            self._pump(25)

    def _check(self, name: str, ok: bool, **detail) -> None:
        self.checks[name] = {"ok": bool(ok), **detail}
        log.info("smoke check %s: %s %s", name, "ok" if ok else "FAILED", detail)

    # -- run ------------------------------------------------------------------------------------
    def run(self) -> None:
        error = None
        try:
            self._steps()
        except Exception as e:  # noqa: BLE001 - every failure is reported in smoke.json
            log.exception("UI smoke run failed")
            error = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
        from brainmri.ui.app import UNHANDLED_ERRORS
        self._check("no_unhandled_exceptions", not UNHANDLED_ERRORS, errors=list(UNHANDLED_ERRORS))
        ok = error is None and all(c["ok"] for c in self.checks.values())
        report = {"version": __version__, "ok": ok, "error": error, "checks": self.checks,
                  "screenshots": self.screenshots,
                  "device_pixel_ratio": self.w.devicePixelRatioF()}
        (self.out / "smoke.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        log.info("UI smoke run %s", "PASSED" if ok else "FAILED")
        self.w.close()
        QApplication.exit(0 if ok else 1)

    def _steps(self) -> None:
        c, w = self.c, self.w
        self._wait(lambda: not c.models_loading and not c.evaluation_loading, "models and evaluation", 150)
        self._check("models_loaded", all(st.state is ModelState.LOADED for st in c.models.values()),
                    states={k: st.state.value for k, st in c.models.items()},
                    errors={k: st.error for k, st in c.models.items() if st.error},
                    device=c.device.label if c.device else None)
        self._check("evaluation_loaded", c.evaluation is not None, error=c.evaluation_error)

        tmp = Path(tempfile.mkdtemp(prefix="brainmri-smoke-"))
        phantom = tmp / "phantom.png"
        Image.fromarray(make_phantom()).save(phantom)
        w.navigate("new")
        new = w.pages["new"]
        new.load_file(str(phantom))
        self._wait(lambda: new.loading_path is None, "image validation")
        self._check("image_validated", new.image is not None, file=phantom.name)
        self._wait(lambda: new.analyze_button.isEnabled(), "Analyze button")
        new.analyze_button.click()
        self._wait(lambda: c.result is not None and w.current_page() == "results", "analysis result")
        res = c.result
        results = w.pages["results"]
        probs = results.probabilities()
        self._check("analysis", len(probs) == NUM_CLASSES and abs(sum(probs) - 1) < 1e-4
                    and results.predicted_text() == display_name(res.primary.predicted_index),
                    predicted=res.primary.predicted_class, probabilities=probs,
                    baseline=res.baseline.predicted_class if res.baseline else None,
                    inference_ms=round(res.primary.inference_ms, 1))

        self._wait(lambda: results.save_button.isEnabled(), "Save button")
        results.save_button.click()
        self._wait(lambda: res.record_id is not None, "saving to history")
        self._check("saved_to_history", c.history.get(res.record_id) is not None, record_id=res.record_id)

        w.navigate("explain")
        ex = w.pages["explain"]
        self._wait(lambda: ex.view is not None and not ex.pending, "Grad-CAM view")
        first = ex.view.cam.target_index
        other = (first + 1) % NUM_CLASSES
        ex.set_target(other)
        self._wait(lambda: not ex.pending and ex.view.cam.target_index == other, "Grad-CAM recompute")
        self._check("gradcam_target_change", ex.view.cam.target_index == other and ex.view.cam.target_index != first,
                    first=first, second=other, layer=ex.view.cam.layer)

        exported: dict[str, Path] = {}
        pdf = self.out / "report.pdf"
        c.export_pdf(str(pdf), on_done=lambda p: exported.__setitem__("pdf", p))
        self._wait(lambda: "pdf" in exported, "PDF export")
        self._check("pdf_export", pdf.read_bytes()[:5] == b"%PDF-", path=str(pdf), bytes=pdf.stat().st_size)
        png = self.out / "gradcam.png"
        ex.save_visualization_to(str(png), lambda p: exported.__setitem__("png", p))
        self._wait(lambda: "png" in exported, "Grad-CAM PNG export")
        self._check("gradcam_png_export", png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", path=str(png))

        for size in self.sizes:
            self._screens(size)

    # Buttons that must stay visible (inside the window, not scrolled away) on each page.
    KEY_BUTTONS = {"dashboard": ("new_button",), "new": ("analyze_button",), "results": ("save_button", "pdf_button"),
                   "history": ("open_button", "delete_all_button"), "settings": ("apply_button",)}

    def _inside_window(self, widget) -> bool:
        if not widget.isVisible():
            return False
        top_left = widget.mapTo(self.w, QPoint(0, 0))
        return self.w.rect().contains(QRect(top_left, widget.size()))

    def _shot(self, folder: Path, name: str) -> None:
        path = folder / f"{name}.png"
        self.w.grab().save(str(path))
        self.screenshots.append(str(path))

    def _screens(self, size: str) -> None:
        w = self.w
        if size == "min":
            target = w.minimumSize()
        else:
            a, b = size.lower().split("x")
            target = QSize(int(a), int(b))
        w.resize(target)
        self._pump(300)
        tag = f"{w.width()}x{w.height()}"
        folder = self.out / tag
        folder.mkdir(parents=True, exist_ok=True)
        overflow, scrolls, hidden = {}, {}, {}
        history = w.pages["history"]
        if self.c.result is not None and self.c.result.record_id is not None:
            history.refresh()
            history.select_record(self.c.result.record_id)
        for i, (key, _text, _icon) in enumerate(NAV_ITEMS, start=1):
            w.navigate(key)
            self._pump(350)
            page = w.pages[key]
            overflow[key] = page.content_overflows() or page.horizontalScrollBar().isVisible()
            scrolls[key] = page.page_scrolls()
            missing = [name for name in self.KEY_BUTTONS.get(key, ()) if not self._inside_window(getattr(page, name))]
            if missing:
                hidden[key] = missing
            self._shot(folder, f"{i:02d}_{key}")
            tabs = getattr(page, "tabs", None)
            if tabs is not None:
                for t in range(1, tabs.count()):
                    tabs.setCurrentIndex(t)
                    self._pump(250)
                    scrolls[f"{key}/{tabs.tabText(t)}"] = page.page_scrolls()
                    self._shot(folder, f"{i:02d}_{key}_tab{t + 1}")
                tabs.setCurrentIndex(0)
            if key == "results":
                page.image_mode.set_current("cam")
                self._pump(250)
                self._shot(folder, f"{i:02d}_{key}_gradcam")
                page.image_mode.set_current("input")
        self._check(f"no_horizontal_overflow_{tag}", not any(overflow.values()),
                    pages={k: v for k, v in overflow.items() if v}, requested=size)
        self._check(f"no_page_scroll_{tag}", not any(scrolls.values()),
                    pages=[k for k, v in scrolls.items() if v], requested=size)
        self._check(f"key_buttons_visible_{tag}", not hidden, hidden=hidden, requested=size)
