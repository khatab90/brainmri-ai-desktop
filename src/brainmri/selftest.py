"""Headless self-test: ``BrainMRI-AI.exe --self-test result.json`` (used by CI on the packaged app).

Checks the bundled resources, loads both trained models (with SHA-256 verification), runs inference and
Grad-CAM on a deterministic synthetic phantom (not an MRI), recomputes the evaluation metrics, exercises
the history database and PDF report in a temporary directory, and writes every result to JSON.
Exit code 0 only if every check passed.
"""
from __future__ import annotations

import json
import platform
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np


def make_phantom(size: int = 256) -> np.ndarray:
    """Deterministic synthetic head-like phantom (ellipses), uint8 (size, size). Not a real MRI."""
    yy, xx = np.mgrid[-1:1:complex(0, size), -1:1:complex(0, size)]

    def ellipse(cx, cy, rx, ry, angle=0.0):
        c, s = np.cos(angle), np.sin(angle)
        x, y = (xx - cx) * c + (yy - cy) * s, -(xx - cx) * s + (yy - cy) * c
        return (x / rx) ** 2 + (y / ry) ** 2 <= 1.0

    img = np.zeros((size, size), dtype=np.float64)
    img[ellipse(0, 0, 0.72, 0.9)] = 0.85     # skull
    img[ellipse(0, 0, 0.66, 0.84)] = 0.35    # brain
    img[ellipse(-0.2, -0.1, 0.12, 0.3, 0.3)] = 0.15
    img[ellipse(0.2, -0.1, 0.12, 0.3, -0.3)] = 0.15
    img[ellipse(0.25, 0.35, 0.13, 0.11)] = 0.95   # bright focal region
    img += 0.04 * np.sin(xx * 23) * np.cos(yy * 17)
    return (np.clip(img, 0, 1) * 255).round().astype(np.uint8)


def run_self_test(out: Path | None = None) -> int:
    from brainmri.headless import use_headless_platform
    use_headless_platform()
    from brainmri import __version__
    report: dict = {"version": __version__, "python": sys.version.split()[0], "platform": platform.platform(),
                    "frozen": bool(getattr(sys, "frozen", False)), "ok": False, "finished": False,
                    "checks": {}, "phantom": {}, "qt_messages": []}
    checks = report["checks"]

    def write_report() -> str:
        text = json.dumps(report, indent=2)
        if out:
            Path(out).write_text(text, encoding="utf-8")
        return text

    def on_qt_message(kind, _context, message) -> None:
        # Replaces Qt's default handler, which in a windowed Windows build shows a modal dialog for fatal
        # errors (e.g. an unloadable platform plugin) and would block an unattended run forever.
        report["qt_messages"].append(f"{getattr(kind, 'name', kind)}: {message}")
        if kind == QtMsgType.QtFatalMsg:
            write_report()   # Qt aborts the process when this handler returns

    from PySide6.QtCore import QtMsgType, qInstallMessageHandler
    previous_handler = qInstallMessageHandler(on_qt_message)

    def check(name, fn):
        report["running"] = name
        write_report()   # if the process dies or hangs, the report shows how far it got
        t0 = time.perf_counter()
        try:
            detail = fn()
            checks[name] = {"ok": True, "seconds": round(time.perf_counter() - t0, 3), "detail": detail}
        except Exception as e:  # noqa: BLE001 - every failure is recorded, not raised
            checks[name] = {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()}
        del report["running"]

    import torch

    from brainmri.core.device import resolve_device
    from brainmri.core.evaluation import load_evaluation_bundle
    from brainmri.core.gradcam import compute_gradcam
    from brainmri.core.inference import predict
    from brainmri.core.model_specs import MODEL_SPECS
    from brainmri.core.models import ModelRegistry
    from brainmri.paths import evaluation_dir, models_dir, resources_dir

    report["torch"] = torch.__version__
    dev = resolve_device("cpu")
    registry = ModelRegistry(models_dir())
    phantom = make_phantom()
    check("resources", lambda: {"resources_dir": str(resources_dir()),
                                "files": sorted(p.name for p in models_dir().iterdir())})
    for key in MODEL_SPECS:
        def load_and_run(key=key):
            m = registry.get(key, dev.device)
            p = predict(m, phantom)
            cam = compute_gradcam(m, phantom)
            if cam.cam.shape != (m.img_size, m.img_size) or not np.isfinite(cam.cam).all():
                raise RuntimeError(f"bad Grad-CAM map {cam.cam.shape}")
            report["phantom"][key] = {"probabilities": list(p.probabilities), "logits": list(p.logits)}
            return {"sha256": m.sha256, "load_seconds": round(m.load_seconds, 2),
                    "inference_ms": round(p.inference_ms, 1), "gradcam_activation": list(cam.activation_shape),
                    "predicted": p.predicted_class}
        check(f"model_{key}", load_and_run)

    def evaluation():
        b = load_evaluation_bundle(evaluation_dir())
        bad = {k: [n for n, ok in ev.consistency.items() if not ok] for k, ev in b.models.items() if not ev.consistent}
        if bad:
            raise RuntimeError(f"recomputed metrics differ from saved metrics: {bad}")
        return {k: {"accuracy": ev.metrics.accuracy, "macro_f1": ev.metrics.macro_f1,
                    "roc_auc_ovr_macro": ev.metrics.roc_auc_ovr_macro, "n": ev.metrics.n}
                for k, ev in b.models.items()}
    check("evaluation", evaluation)

    def history_and_report():
        from PySide6.QtGui import QGuiApplication

        from brainmri.core.preprocessing import from_gray256
        from brainmri.services.analysis import AnalysisService
        from brainmri.services.report import write_pdf_report
        from brainmri.storage.history import HistoryStore
        app = QGuiApplication.instance() or QGuiApplication(sys.argv[:1])  # noqa: F841 - needed for fonts
        with tempfile.TemporaryDirectory() as tmp:
            svc = AnalysisService(registry, HistoryStore(Path(tmp)), dev)
            res = svc.analyze(from_gray256(phantom, "phantom.png"))
            rid = svc.save(res)
            again = svc.open_saved(rid)
            if again.primary.probabilities != res.primary.probabilities:
                raise RuntimeError("history round trip changed the probabilities")
            pdf = write_pdf_report(Path(tmp) / "report.pdf", again, svc, load_evaluation_bundle(evaluation_dir()))
            data = pdf.read_bytes()
            if data[:5] != b"%PDF-":
                raise RuntimeError("report is not a PDF")
            if b"/FontFile" not in data:   # no embedded font = no readable text (e.g. Qt found no fonts)
                raise RuntimeError("report PDF contains no embedded font, so its text is missing")
            return {"record_id": rid, "pdf_bytes": len(data)}
    check("history_and_report", history_and_report)

    report["ok"] = all(c["ok"] for c in checks.values())
    report["finished"] = True
    text = write_report()
    qInstallMessageHandler(previous_handler)
    if sys.stdout is not None:
        print(text)
    return 0 if report["ok"] else 1
