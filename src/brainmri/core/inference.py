"""Single-image and batch inference with the trained models."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from brainmri.core.labels import CLASSES
from brainmri.core.models import LoadedModel
from brainmri.core.preprocessing import to_model_input


@dataclass(frozen=True)
class Prediction:
    model_key: str
    model_name: str
    probabilities: tuple[float, ...]   # softmax over CLASSES, in CLASSES order
    logits: tuple[float, ...]
    predicted_index: int
    device: str
    preprocess_ms: float
    inference_ms: float

    @property
    def predicted_class(self) -> str:
        return CLASSES[self.predicted_index]

    @property
    def confidence(self) -> float:
        return self.probabilities[self.predicted_index]

    def to_dict(self) -> dict:
        return {"model_key": self.model_key, "model_name": self.model_name,
                "probabilities": list(self.probabilities), "logits": list(self.logits),
                "predicted_index": self.predicted_index, "device": self.device,
                "preprocess_ms": self.preprocess_ms, "inference_ms": self.inference_ms}

    @classmethod
    def from_dict(cls, d: dict) -> Prediction:
        return cls(model_key=d["model_key"], model_name=d["model_name"],
                   probabilities=tuple(float(p) for p in d["probabilities"]),
                   logits=tuple(float(v) for v in d["logits"]), predicted_index=int(d["predicted_index"]),
                   device=d["device"], preprocess_ms=float(d["preprocess_ms"]),
                   inference_ms=float(d["inference_ms"]))


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def predict(model: LoadedModel, gray256: np.ndarray) -> Prediction:
    """Classify one preprocessed 256x256 grayscale image. Probabilities are softmax outputs."""
    t0 = time.perf_counter()
    x = to_model_input(gray256, model.img_size, model.mean, model.std).to(model.device)
    t1 = time.perf_counter()
    with torch.inference_mode():
        logits = model.module(x).float()
        probs = torch.softmax(logits, dim=1)
    _sync(model.device)
    t2 = time.perf_counter()
    p = probs[0].cpu().numpy().astype(np.float64)
    return Prediction(model_key=model.spec.key, model_name=model.spec.display_name,
                      probabilities=tuple(float(v) for v in p),
                      logits=tuple(float(v) for v in logits[0].cpu().numpy()),
                      predicted_index=int(p.argmax()), device=str(model.device),
                      preprocess_ms=(t1 - t0) * 1000, inference_ms=(t2 - t1) * 1000)


def predict_batch(model: LoadedModel, gray256_batch: np.ndarray, batch_size: int = 32) -> np.ndarray:
    """Softmax probabilities (N, 4) for a stack of preprocessed images (used for verification)."""
    out = []
    for i in range(0, len(gray256_batch), batch_size):
        xs = torch.cat([to_model_input(g, model.img_size, model.mean, model.std)
                        for g in gray256_batch[i:i + batch_size]]).to(model.device)
        with torch.inference_mode():
            out.append(torch.softmax(model.module(xs).float(), dim=1).cpu().numpy())
    return np.concatenate(out).astype(np.float64)
