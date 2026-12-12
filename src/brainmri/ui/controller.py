"""Application controller: the narrow command layer between the widgets and the services.

Holds the application state (model status, evaluation bundle, current analysis) and runs every
long operation through :class:`TaskRunner`, so the GUI thread never blocks. Widgets observe the
state through Qt signals and never call torch or the file system directly.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from PySide6.QtCore import QObject, Signal

from brainmri.core.device import DeviceInfo, resolve_device
from brainmri.core.errors import BrainMRIError
from brainmri.core.evaluation import EvaluationBundle, load_evaluation_bundle
from brainmri.core.gradcam import GradCamResult
from brainmri.core.model_specs import MODEL_KEYS, MODEL_SPECS, other_model
from brainmri.core.models import LoadedModel, ModelRegistry
from brainmri.core.preprocessing import LoadedImage, load_gray_original, load_image
from brainmri.paths import evaluation_dir, models_dir, user_data_dir
from brainmri.services.analysis import AnalysisResult, AnalysisService
from brainmri.services.report import write_pdf_report
from brainmri.storage.history import HistoryStore
from brainmri.ui.settings import AppSettings
from brainmri.ui.workers import TaskRunner

log = logging.getLogger(__name__)
PREVIEW_MAX_SIDE = 1024
DISPLAY_MAX_SIDE = 2048   # originals larger than this are shown downscaled in the heatmap view
ENGINE_FAILED_TEXT = ("The analysis engine could not be started, so images cannot be analysed. Details were written "
                      "to the log file (Settings > Log file).")


class ModelState(StrEnum):
    PENDING = "pending"
    LOADING = "loading"
    LOADED = "loaded"
    FAILED = "failed"


@dataclass
class ModelStatus:
    key: str
    state: ModelState = ModelState.PENDING
    error: str | None = None
    model: LoadedModel | None = None

    @property
    def name(self) -> str:
        """Display name of the model (e.g. "ConvNeXt V2 Tiny")."""
        return MODEL_SPECS[self.key].display_name


@dataclass(frozen=True)
class OpenedImage:
    image: LoadedImage
    preview: np.ndarray | None   # grayscale original for display (None: fall back to the 256 px input)


@dataclass(frozen=True)
class OriginalImage:
    gray: np.ndarray | None          # None: the original file is unavailable or changed
    width: int = 0                   # true size of the original file
    height: int = 0
    downscaled: bool = False


@dataclass(frozen=True)
class CamView:
    cam: GradCamResult
    alpha: float
    overlay_input: np.ndarray
    original: OriginalImage | None = None
    overlay_original: np.ndarray | None = None


class AppController(QObject):
    modelsChanged = Signal()  # noqa: N815 - Qt signal naming
    evaluationChanged = Signal()  # noqa: N815
    resultChanged = Signal()  # noqa: N815
    mainModelChanged = Signal()  # noqa: N815 - the user chose another main model
    analysisFinished = Signal()  # noqa: N815
    recordOpened = Signal(str)  # noqa: N815 - page key to show
    historyChanged = Signal()  # noqa: N815
    busyChanged = Signal(bool)  # noqa: N815
    notice = Signal(str)  # short confirmation shown briefly over the content (saved, exported, deleted)
    errorOccurred = Signal(str, str)  # noqa: N815 - title, message

    def __init__(self, settings: AppSettings, log_file: Path | None,
                 registry_factory: Callable[[], ModelRegistry] | None = None, parent: QObject | None = None):
        super().__init__(parent)
        self.settings = settings
        self.log_file = log_file
        self.data_dir = user_data_dir()
        self.history = HistoryStore(self.data_dir)
        self.runner = TaskRunner(log_file, self)
        self.runner.busyChanged.connect(self.busyChanged)
        self.runner.unhandledError.connect(lambda msg: self.errorOccurred.emit("Error", msg))
        self._registry_factory = registry_factory or (lambda: ModelRegistry(models_dir()))
        self.service: AnalysisService | None = None
        self.device: DeviceInfo | None = None
        self.models = {k: ModelStatus(k) for k in MODEL_KEYS}
        self.models_loading = False
        self.evaluation: EvaluationBundle | None = None
        self.evaluation_error: str | None = None
        self.evaluation_loading = False
        self.result: AnalysisResult | None = None
        self._deferred_open: tuple[int, str] | None = None

    # -- state --------------------------------------------------------------------------------
    @property
    def busy(self) -> bool:
        return self.runner.busy

    def model_ready(self, key: str) -> bool:
        return self.service is not None and self.models[key].state is ModelState.LOADED

    @property
    def main_key(self) -> str:
        """The model that gives the result: the user's choice, or the other model if the chosen one failed."""
        chosen = self.settings.main_model
        if not self.model_ready(chosen) and self.model_ready(other_model(chosen)):
            return other_model(chosen)
        return chosen

    @property
    def analysis_ready(self) -> bool:
        """An image can be analysed: the main model is loaded."""
        return self.model_ready(self.main_key)

    def set_main_model(self, key: str) -> None:
        """Choose the model that gives the result. The current analysis switches at once (both models' predictions
        are already computed); saved analyses keep the model they were saved with."""
        if key == self.settings.main_model:
            return
        self.settings.main_model = key
        self.mainModelChanged.emit()
        r = self.result
        if r is not None and key in r.predictions and r.main_key != key:
            r.main_key = key
            self.resultChanged.emit()

    @property
    def engine_state(self) -> str:
        """Plain status of the analysis engine: "starting", "ready", "limited" (no second opinion) or "failed"."""
        if self.models_loading or (self.service is None and not any(
                st.state is ModelState.FAILED for st in self.models.values())):
            return "starting"
        ready = [k for k in MODEL_KEYS if self.model_ready(k)]
        if not ready:
            return "failed"
        return "ready" if len(ready) == len(MODEL_KEYS) else "limited"

    def start(self) -> None:
        self.load_evaluation()
        self.load_models(self.settings.device_preference)

    def shutdown(self, timeout_ms: int = 15000) -> bool:
        return self.runner.shutdown(timeout_ms)

    def _error(self, title: str) -> Callable[[str], None]:
        return lambda message: self.errorOccurred.emit(title, message)

    # -- models -------------------------------------------------------------------------------
    def load_models(self, preference: str) -> None:
        """(Re)load both models on the preferred device with a new registry/service, in the background."""
        if self.models_loading:
            return
        self.models_loading = True
        for st in self.models.values():
            st.state, st.error, st.model = ModelState.LOADING, None, None
        self.modelsChanged.emit()
        factory, history = self._registry_factory, self.history

        def work():
            device = resolve_device(preference)
            service = AnalysisService(factory(), history, device)
            return service, service.load_models()

        def done(payload: tuple[AnalysisService, dict[str, str | None]]) -> None:
            service, errors = payload
            old = self.service
            if old is not None and old.registry is not service.registry:
                old.registry.clear()
            self.service, self.device = service, service.device
            for key, st in self.models.items():
                st.error = errors.get(key)
                st.state = ModelState.FAILED if st.error else ModelState.LOADED
                st.model = service.registry.loaded(key, service.device.device)
            self.models_loading = False
            self.modelsChanged.emit()
            for st in self.models.values():
                if st.error:
                    log.error("Model %s unavailable: %s", st.key, st.error)
            if self._deferred_open is not None:
                record_id, page = self._deferred_open
                self._deferred_open = None
                self.open_saved(record_id, page)

        def failed(message: str) -> None:
            log.error("The analysis engine could not be started: %s", message)
            for st in self.models.values():
                st.state, st.error = ModelState.FAILED, message
            self.models_loading = False
            self.modelsChanged.emit()
            self.errorOccurred.emit("Analysis engine unavailable", ENGINE_FAILED_TEXT)

        self.runner.submit("preparing the analysis engine", work, done, failed)

    def change_device(self, preference: str) -> None:
        self.settings.device_preference = preference
        self.load_models(preference)

    # -- evaluation ---------------------------------------------------------------------------
    def load_evaluation(self) -> None:
        self.evaluation_loading = True

        def done(bundle: EvaluationBundle) -> None:
            self.evaluation, self.evaluation_error, self.evaluation_loading = bundle, None, False
            self.evaluationChanged.emit()

        def failed(message: str) -> None:
            self.evaluation, self.evaluation_error, self.evaluation_loading = None, message, False
            self.evaluationChanged.emit()

        self.runner.submit("loading the saved evaluation", lambda: load_evaluation_bundle(evaluation_dir()),
                           done, failed, compute=False)

    # -- analysis -----------------------------------------------------------------------------
    def open_image(self, path: str, on_done: Callable[[OpenedImage], None], on_error: Callable[[str], None]) -> None:
        def work() -> OpenedImage:
            image = load_image(path)
            # Same restricted decoders and the same bytes (SHA-256 checked) as the analysed image; never Qt's
            # image plugins, which accept many more formats.
            return OpenedImage(image, load_gray_original(path, image.file_sha256, PREVIEW_MAX_SIDE))

        self.runner.submit("reading the image", work, on_done, on_error, compute=False)

    def analyze(self, image: LoadedImage, on_error: Callable[[str], None] | None = None) -> bool:
        """Analyse ``image`` with the main model and keep the result in the history automatically."""
        if not self.analysis_ready or self.service is None:
            return False
        service, main_key = self.service, self.main_key

        def work() -> tuple[AnalysisResult, str | None]:
            result = service.analyze(image, main_key)
            try:
                service.save(result)
            except BrainMRIError as e:          # the result is still shown; the user can retry saving
                log.error("Could not save analysis of %s: %s", image.file_name, e)
                return result, str(e)
            return result, None

        def done(payload: tuple[AnalysisResult, str | None]) -> None:
            result, save_error = payload
            self.result = result
            self.resultChanged.emit()
            self.analysisFinished.emit()
            if save_error is None:
                self.notice.emit(f"Saved to history as analysis #{result.record_id}")
                self.historyChanged.emit()
            else:
                self.errorOccurred.emit("Could not save the analysis",
                                        f"{save_error}\n\nThe result is shown but is not in the history yet; "
                                        "use “Save to history” to try again.")

        self.runner.submit("analysing the image", work, done, on_error or self._error("Analysis failed"))
        return True

    def render_cam(self, result: AnalysisResult, model_key: str, target: int, alpha: float,
                   original: OriginalImage | None, want_original: bool,
                   on_done: Callable[[CamView], None], on_error: Callable[[str], None]) -> bool:
        """Compute (or reuse) a Grad-CAM map and its overlays in the background."""
        if not self.model_ready(model_key) or self.service is None:
            return False
        service = self.service

        def work() -> CamView:
            cam = service.gradcam(result, model_key, target)
            view = CamView(cam=cam, alpha=alpha, overlay_input=service.overlay_on_input(result, cam, alpha))
            if not want_original:
                return view
            orig = original if original is not None else self._load_original(service, result)
            ov = service.overlay_on_original(orig.gray, cam, alpha) if orig.gray is not None else None
            return replace(view, original=orig, overlay_original=ov)

        self.runner.submit("computing the heatmap", work, on_done, on_error)
        return True

    @staticmethod
    def _load_original(service: AnalysisService, result: AnalysisResult) -> OriginalImage:
        gray = service.original_gray(result)
        if gray is None:
            return OriginalImage(None)
        h, w = gray.shape
        if max(w, h) <= DISPLAY_MAX_SIDE:
            return OriginalImage(gray, w, h, False)
        scale = DISPLAY_MAX_SIDE / max(w, h)
        small = Image.fromarray(gray).resize((max(1, round(w * scale)), max(1, round(h * scale))),
                                             Image.Resampling.LANCZOS)
        return OriginalImage(np.asarray(small, dtype=np.uint8), w, h, True)

    def save_current(self) -> None:
        result, service = self.result, self.service
        if result is None or service is None or result.record_id is not None:
            return

        def done(record_id: int) -> None:
            self.notice.emit(f"Saved to history as analysis #{record_id}")
            self.historyChanged.emit()
            self.resultChanged.emit()

        self.runner.submit("saving the analysis", lambda: service.save(result), done,
                           self._error("Could not save the analysis"))

    def export_pdf(self, path: str, result: AnalysisResult | None = None,
                   on_done: Callable[[Path], None] | None = None) -> bool:
        result = result or self.result
        service = self.service
        if result is None or service is None:
            return False

        def done(out: Path) -> None:
            self.notice.emit(f"PDF report saved: {out.name}")
            if on_done:
                on_done(out)

        self.runner.submit("writing the PDF report", lambda: write_pdf_report(path, result, service),
                           done, self._error("PDF export failed"))
        return True

    def export_gradcam_png(self, path: str, result: AnalysisResult, cam: GradCamResult,
                           on_done: Callable[[Path], None] | None = None) -> bool:
        service = self.service
        if service is None:
            return False
        out = Path(path) if Path(path).suffix.lower() == ".png" else Path(path).with_suffix(".png")

        def work() -> Path:
            data = service.gradcam_png(result, cam)
            try:
                out.write_bytes(data)
            except OSError as e:
                raise BrainMRIError(f"Could not write {out}: {e.strerror or e}") from e
            return out

        def done(p: Path) -> None:
            self.notice.emit(f"Heatmap image saved: {p.name}")
            if on_done:
                on_done(p)

        self.runner.submit("saving the heatmap image", work, done, self._error("Export failed"))
        return True

    # -- history ------------------------------------------------------------------------------
    def open_saved(self, record_id: int, page: str = "workspace",
                   on_done: Callable[[AnalysisResult], None] | None = None) -> None:
        """Load a saved analysis as the current result and show ``page`` (after models load, if needed)."""
        service = self.service
        if service is None:
            self._deferred_open = (record_id, page)
            self.notice.emit(f"Analysis #{record_id} will open when the analysis engine is ready")
            return

        def done(result: AnalysisResult) -> None:
            self.result = result
            self.resultChanged.emit()
            self.recordOpened.emit(page)
            if on_done:
                on_done(result)

        self.runner.submit("opening the saved analysis", lambda: service.open_saved(record_id), done,
                           self._error("Could not open the analysis"), compute=False)

    def export_saved_pdf(self, record_id: int, path: str, on_done: Callable[[Path], None] | None = None) -> None:
        service = self.service
        if service is None:
            self.errorOccurred.emit("PDF export", "Reports can be exported once the analysis engine is ready.")
            return

        def work() -> Path:
            return write_pdf_report(path, service.open_saved(record_id), service)

        def done(out: Path) -> None:
            self.notice.emit(f"PDF report saved: {out.name}")
            if on_done:
                on_done(out)

        self.runner.submit("writing the PDF report", work, done, self._error("PDF export failed"))

    def delete_records(self, record_ids: list[int] | None, on_done: Callable[[Any], None] | None = None) -> None:
        """Delete the given records, or all records when ``record_ids`` is None."""
        history = self.history

        def work() -> int:
            if record_ids is None:
                return history.delete_all()
            return sum(1 for rid in record_ids if history.delete(rid))

        def done(n: int) -> None:
            if self.result is not None and self.result.record_id is not None and (
                    record_ids is None or self.result.record_id in record_ids):
                self.result.record_id = None
                self.result.gradcam_file = None
                self.resultChanged.emit()
            self.notice.emit(f"Deleted {n} saved analys{'is' if n == 1 else 'es'}")
            self.historyChanged.emit()
            if on_done:
                on_done(n)

        self.runner.submit("deleting saved analyses", work, done, self._error("Delete failed"), compute=False)
