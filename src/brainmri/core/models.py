"""Loading the trained checkpoints (safetensors) into their exact timm architectures."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")   # the app never downloads anything (pretrained=False)

import timm  # noqa: E402
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

from brainmri.core.errors import ModelLoadError
from brainmri.core.labels import CLASSES, NUM_CLASSES
from brainmri.core.model_specs import MODEL_SPECS, ModelSpec

log = logging.getLogger(__name__)
MANIFEST_NAME = "manifest.json"


@dataclass(frozen=True)
class ModelFileInfo:
    key: str
    file: str
    sha256: str
    size: int
    source: dict = field(default_factory=dict)   # provenance of the original best.pt


@dataclass
class LoadedModel:
    spec: ModelSpec
    module: torch.nn.Module
    device: torch.device
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    img_size: int
    metadata: dict
    sha256: str
    load_seconds: float

    def target_layer(self) -> torch.nn.Module:
        return self.module.get_submodule(self.spec.gradcam_layer)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def read_manifest(models_dir: Path) -> dict[str, ModelFileInfo]:
    path = models_dir / MANIFEST_NAME
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise ModelLoadError(f"Model manifest not found: {path}") from e
    except (OSError, json.JSONDecodeError) as e:
        raise ModelLoadError(f"Model manifest {path} is unreadable: {e}") from e
    out = {}
    for key, entry in raw.get("models", {}).items():
        out[key] = ModelFileInfo(key=key, file=entry["file"], sha256=entry["sha256"], size=int(entry["size"]),
                                 source=entry.get("source", {}))
    return out


def _parse_metadata(path: Path) -> dict:
    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata() or {}
    try:
        return {k: json.loads(v) for k, v in meta.items()}
    except json.JSONDecodeError as e:
        raise ModelLoadError(f"{path.name}: metadata is not valid JSON") from e


def build_architecture(spec: ModelSpec) -> torch.nn.Module:
    """Create the untrained architecture exactly as in training (no download: pretrained=False)."""
    return timm.create_model(spec.timm_name, pretrained=False, num_classes=NUM_CLASSES, **dict(spec.create_kwargs))


def load_model(key: str, device: torch.device, models_dir: Path, verify_hash: bool = True) -> LoadedModel:
    if key not in MODEL_SPECS:
        raise ModelLoadError(f"Unknown model '{key}'")
    spec = MODEL_SPECS[key]
    t0 = time.perf_counter()
    info = read_manifest(models_dir).get(key)
    if info is None:
        raise ModelLoadError(f"{spec.display_name}: no entry in the model manifest")
    path = models_dir / info.file
    if not path.is_file():
        raise ModelLoadError(f"{spec.display_name}: model file is missing ({path})")
    if path.stat().st_size != info.size:
        raise ModelLoadError(f"{spec.display_name}: model file has {path.stat().st_size} bytes, "
                             f"expected {info.size} (incomplete or modified file)")
    digest = sha256_file(path) if verify_hash else info.sha256
    if digest != info.sha256:
        raise ModelLoadError(f"{spec.display_name}: SHA-256 mismatch — the model file is corrupted or modified")
    meta = _parse_metadata(path)
    if meta.get("timm_name") != spec.timm_name:
        raise ModelLoadError(f"{spec.display_name}: file was trained as '{meta.get('timm_name')}', "
                             f"expected '{spec.timm_name}'")
    if tuple(meta.get("classes", ())) != CLASSES:
        raise ModelLoadError(f"{spec.display_name}: class order {meta.get('classes')} does not match {CLASSES}")
    model = build_architecture(spec)
    state = load_file(str(path), device="cpu")
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as e:
        raise ModelLoadError(f"{spec.display_name}: weights do not fit the architecture: {e}") from e
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(True)   # needed for Grad-CAM; inference runs under torch.inference_mode()
    loaded = LoadedModel(spec=spec, module=model, device=device, mean=tuple(meta["mean"]),
                         std=tuple(meta["std"]), img_size=int(meta["img_size"]), metadata=meta,
                         sha256=digest, load_seconds=time.perf_counter() - t0)
    log.info("Loaded %s on %s in %.2fs (sha256 %s…)", spec.display_name, device, loaded.load_seconds, digest[:12])
    return loaded


class ModelRegistry:
    """Loads each model once per device and hands out the cached instance (thread-safe)."""

    def __init__(self, models_dir: Path):
        self.models_dir = models_dir
        self._lock = threading.Lock()
        self._cache: dict[tuple[str, str], LoadedModel] = {}

    def get(self, key: str, device: torch.device) -> LoadedModel:
        cache_key = (key, str(device))
        with self._lock:
            if cache_key not in self._cache:
                self._cache[cache_key] = load_model(key, device, self.models_dir)
            return self._cache[cache_key]

    def loaded(self, key: str, device: torch.device) -> LoadedModel | None:
        with self._lock:
            return self._cache.get((key, str(device)))

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
