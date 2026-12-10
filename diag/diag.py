"""Temporary CI diagnostic (not part of the product): fonts, PDF text and metrics-page width per Qt platform."""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
from PIL import Image  # noqa: E402
from pypdf import PdfReader  # noqa: E402

from brainmri.ui.app import create_application  # noqa: E402

app = create_application(sys.argv[:1])
from PySide6.QtGui import QFontDatabase, QGuiApplication  # noqa: E402
from PySide6.QtWidgets import QWidget  # noqa: E402

from brainmri.ui import theme  # noqa: E402

print("PLATFORM", QGuiApplication.platformName(), "families", len(QFontDatabase.families()),
      "ui_font", theme.ui_font_family(), "app font", app.font().family(), app.font().pointSizeF(),
      "dpi", app.primaryScreen().logicalDotsPerInch(), "dpr", app.primaryScreen().devicePixelRatio(),
      "screen", app.primaryScreen().size().toTuple())
print("has Segoe UI", "Segoe UI" in QFontDatabase.families(), "sample", sorted(QFontDatabase.families())[:8])

from brainmri.core.device import resolve_device  # noqa: E402
from brainmri.core.evaluation import load_evaluation_bundle  # noqa: E402
from brainmri.core.models import ModelRegistry  # noqa: E402
from brainmri.paths import evaluation_dir, models_dir  # noqa: E402
from brainmri.selftest import make_phantom  # noqa: E402
from brainmri.services.analysis import AnalysisService  # noqa: E402
from brainmri.services.report import write_pdf_report  # noqa: E402
from brainmri.storage.history import HistoryStore  # noqa: E402

tmp = Path(tempfile.mkdtemp())
svc = AnalysisService(ModelRegistry(models_dir()), HistoryStore(tmp / "h"), resolve_device("cpu"))
svc.load_models()
Image.fromarray(make_phantom()).save(tmp / "p.png")
res = svc.analyze(svc.open_image(tmp / "p.png"))
pdf = write_pdf_report(tmp / "r.pdf", res, svc, load_evaluation_bundle(evaluation_dir()))
reader = PdfReader(pdf)
text = " ".join(p.extract_text() for p in reader.pages)
fonts = set()
for page in reader.pages:
    for f in (page.get("/Resources", {}).get("/Font", {}) or {}).values():
        o = f.get_object()
        fonts.add((str(o.get("/Subtype")), str(o.get("/BaseFont")), "/ToUnicode" in o))
raw = pdf.read_bytes()
print("PDF bytes", len(raw), "pages", len(reader.pages), "text chars", len(text), "fonts", sorted(fonts),
      "has BT", b"BT" in raw)
print("PDF text head", repr(text[:160]))

from brainmri.ui.controller import AppController  # noqa: E402
from brainmri.ui.main_window import MainWindow  # noqa: E402
from brainmri.ui.settings import AppSettings  # noqa: E402

os.environ["BRAINMRI_DATA_DIR"] = str(tmp / "data")
c = AppController(AppSettings(tmp / "s"), None)
w = MainWindow(c, restore_geometry=False)
w.show()
c.start()
while c.models_loading or c.evaluation_loading:
    app.processEvents()
w.resize(w.minimumSize())
w.navigate("metrics")
for _ in range(50):
    app.processEvents()
page = w.pages["metrics"]
vw = page.viewport().width()
print("window", w.size().toTuple(), "min", w.minimumSize().toTuple(), "viewport", vw,
      "content minHint", page.widget().minimumSizeHint().width(), "content width", page.widget().width(),
      "overflows", page.content_overflows())


def walk(widget: QWidget, depth: int = 0) -> None:
    for ch in widget.findChildren(QWidget, options=__import__("PySide6.QtCore", fromlist=["Qt"]).Qt.FindChildOption.FindDirectChildrenOnly):
        if not ch.isVisible():
            continue
        mw = max(ch.minimumSizeHint().width(), ch.minimumWidth())
        if mw > vw - 80:
            txt = getattr(ch, "text", lambda: "")()
            print("  " * depth, type(ch).__name__, ch.objectName(), "minW", mw, "w", ch.width(), repr(str(txt)[:60]))
            walk(ch, depth + 1)


walk(page.widget())
c.shutdown(30000)
