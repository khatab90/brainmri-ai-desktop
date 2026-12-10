"""Analysis workflow: validate -> classify with both models -> Grad-CAM -> save to history."""
from __future__ import annotations

import datetime as dt
import logging
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from brainmri.core.device import DeviceInfo
from brainmri.core.errors import BrainMRIError, HistoryError
from brainmri.core.gradcam import GradCamResult, cam_to_original, compute_gradcam, overlay
from brainmri.core.inference import Prediction, predict
from brainmri.core.labels import CLASSES, display_name
from brainmri.core.model_specs import BASELINE_KEY, MODEL_SPECS, PRIMARY_KEY
from brainmri.core.models import ModelRegistry
from brainmri.core.preprocessing import LoadedImage, from_gray256, load_gray_original, load_image
from brainmri.core.visualization import gradcam_figure_png, png_bytes, read_png_gray
from brainmri.storage.history import HistoryRecord, HistoryStore

log = logging.getLogger(__name__)
_WARM_UP_INPUT = np.full((256, 256), 128, dtype=np.uint8)
INPUT_FILE = "input_256.png"


@dataclass
class AnalysisResult:
    image: LoadedImage
    predictions: dict[str, Prediction]          # by model key; primary always present
    created_at: str
    gradcams: dict[tuple[str, int], GradCamResult] = field(default_factory=dict)
    record_id: int | None = None
    gradcam_file: str | None = None
    device_label: str = ""                       # e.g. "CPU (4 threads)", as shown everywhere in the UI

    @property
    def primary(self) -> Prediction:
        return self.predictions[PRIMARY_KEY]

    @property
    def baseline(self) -> Prediction | None:
        return self.predictions.get(BASELINE_KEY)

    @property
    def models_agree(self) -> bool | None:
        b = self.baseline
        return None if b is None else b.predicted_index == self.primary.predicted_index


def gradcam_file_name(model_key: str, target: int) -> str:
    return f"gradcam_{model_key}_{CLASSES[target]}.png"


class AnalysisService:
    def __init__(self, registry: ModelRegistry, history: HistoryStore, device: DeviceInfo):
        self.registry = registry
        self.history = history
        self.device = device

    # -- models -------------------------------------------------------------------------------
    def load_models(self, progress=None) -> dict[str, str | None]:
        """Load both models (cached). Returns {key: error message or None}."""
        errors: dict[str, str | None] = {}
        for i, key in enumerate((PRIMARY_KEY, BASELINE_KEY)):
            if progress:
                progress(i, f"Loading {MODEL_SPECS[key].display_name}…")
            try:
                model = self.registry.get(key, self.device.device)
                predict(model, _WARM_UP_INPUT)   # first forward pass is slow (allocations, kernel selection)
                errors[key] = None
            except BrainMRIError as e:   # expected, user-facing (missing file, checksum mismatch, ...)
                log.error("Model %s failed to load: %s", key, e)
                errors[key] = str(e)
            except Exception:  # noqa: BLE001 - reported per model, the other may still work
                log.exception("Model %s failed to load", key)
                errors[key] = (f"{MODEL_SPECS[key].display_name} could not be loaded because of an unexpected "
                               "error; details were written to the log file.")
        if progress:
            progress(2, "Models ready")
        return errors

    def model_available(self, key: str) -> bool:
        return self.registry.loaded(key, self.device.device) is not None

    # -- analysis -----------------------------------------------------------------------------
    def open_image(self, path: str | Path) -> LoadedImage:
        return load_image(path)

    def analyze(self, image: LoadedImage) -> AnalysisResult:
        primary = self.registry.get(PRIMARY_KEY, self.device.device)
        preds = {PRIMARY_KEY: predict(primary, image.gray256)}
        baseline = self.registry.loaded(BASELINE_KEY, self.device.device)
        if baseline is not None:
            preds[BASELINE_KEY] = predict(baseline, image.gray256)
        result = AnalysisResult(image=image, predictions=preds,
                                created_at=dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                                device_label=self.device.label)
        self.gradcam(result, PRIMARY_KEY, preds[PRIMARY_KEY].predicted_index)
        log.info("Analysed image sha256 %s…: %s %.3f (%.0f ms)", image.file_sha256[:12],
                 preds[PRIMARY_KEY].predicted_class, preds[PRIMARY_KEY].confidence, preds[PRIMARY_KEY].inference_ms)
        return result

    def gradcam(self, result: AnalysisResult, model_key: str, target: int) -> GradCamResult:
        key = (model_key, int(target))
        if key not in result.gradcams:
            model = self.registry.get(model_key, self.device.device)
            result.gradcams[key] = compute_gradcam(model, result.image.gray256, int(target))
        return result.gradcams[key]

    @staticmethod
    def overlay_on_input(result: AnalysisResult, cam: GradCamResult, alpha: float = 0.4) -> np.ndarray:
        """Overlay in the geometry of the 256x256 model input (always available, also for history)."""
        return overlay(result.image.gray256, cam.cam, alpha=alpha)

    @staticmethod
    def original_gray(result: AnalysisResult, max_side: int = 2048) -> np.ndarray | None:
        """Grayscale original for display (downscaled to ``max_side``) if the file still exists unchanged."""
        if result.image.path is None:
            return None
        return load_gray_original(result.image.path, result.image.file_sha256, max_side)

    @staticmethod
    def overlay_on_original(gray_original: np.ndarray, cam: GradCamResult, alpha: float = 0.4) -> np.ndarray:
        h, w = gray_original.shape
        return overlay(gray_original, cam_to_original(cam.cam, w, h), alpha=alpha)

    def gradcam_png(self, result: AnalysisResult, cam: GradCamResult) -> bytes:
        gray = result.image.gray256
        return gradcam_figure_png(gray, overlay(gray, cam.cam), model_name=MODEL_SPECS[cam.model_key].display_name,
                                  predicted=cam.predicted_index, confidence=cam.probabilities[cam.predicted_index],
                                  target=cam.target_index, image_name=result.image.file_name)

    # -- history ------------------------------------------------------------------------------
    def save(self, result: AnalysisResult, note: str = "") -> int:
        if result.record_id is not None:
            return result.record_id
        p = result.primary
        target = p.predicted_index
        cam = self.gradcam(result, PRIMARY_KEY, target)
        cam_name = gradcam_file_name(PRIMARY_KEY, target)
        files = {INPUT_FILE: png_bytes(result.image.gray256), cam_name: png_bytes(self.overlay_on_input(result, cam))}
        img = result.image
        rid = self.history.add(
            created_at=result.created_at, image_name=img.file_name,
            image_path=str(img.path) if img.path else None, image_sha256=img.file_sha256,
            image_width=img.width, image_height=img.height, primary_model=PRIMARY_KEY,
            predicted_class=p.predicted_class, confidence=p.confidence,
            device=result.device_label or self.device.label,
            inference_ms=p.inference_ms, predictions=[pr.to_dict() for pr in result.predictions.values()],
            warnings=list(img.warnings), files=files, input_file=INPUT_FILE, gradcam_target=CLASSES[target],
            gradcam_file=cam_name, note=note)
        result.record_id, result.gradcam_file = rid, cam_name
        log.info("Saved analysis #%d", rid)
        return rid

    def open_saved(self, record_id: int) -> AnalysisResult:
        rec = self.history.get(record_id)
        if rec is None:
            raise HistoryError(f"Analysis #{record_id} no longer exists.")
        return self.result_from_record(rec)

    def result_from_record(self, rec: HistoryRecord) -> AnalysisResult:
        folder = self.history.folder(rec.id)
        if Path(rec.input_file).name != rec.input_file:
            raise HistoryError(f"Analysis #{rec.id} has an invalid stored file name.")
        try:
            gray = read_png_gray((folder / rec.input_file).read_bytes())
        except OSError as e:
            raise HistoryError(f"The stored files of analysis #{rec.id} are missing: {e}") from e
        image = replace(from_gray256(gray, rec.image_name), path=Path(rec.image_path) if rec.image_path else None,
                        file_sha256=rec.image_sha256, width=rec.image_width, height=rec.image_height,
                        warnings=tuple(rec.warnings))
        preds = {d["model_key"]: Prediction.from_dict(d) for d in rec.predictions}
        return AnalysisResult(image=image, predictions=preds, created_at=rec.created_at, record_id=rec.id,
                              gradcam_file=rec.gradcam_file, device_label=rec.device)

    def summary_text(self, result: AnalysisResult) -> str:
        p = result.primary
        return (f"{display_name(p.predicted_index)} ({p.confidence:.1%}) — {MODEL_SPECS[p.model_key].display_name}, "
                f"{p.inference_ms:.0f} ms on {p.device}")
