"""Grad-CAM (Selvaraju et al., 2017) for the trained models.

Same formulation as the original project's ``gradcam.py``: the target layer's activations A (B, C, h, w)
and the gradients of the target-class logit with respect to them are captured with hooks; channel
weights are the spatially averaged gradients; the map is ReLU(sum_c w_c A_c), bilinearly upsampled to
the model input size and min-max normalised. For ConvNeXt V2 Tiny the target layer is the last stage
(``stages[3]``, 768 x 7 x 7 for a 224 px input); for ResNet-50 it is ``layer4`` (2048 x 7 x 7).

Grad-CAM shows which regions most increased the selected class score. It is a coarse (7 x 7)
attribution, not proof of the model's reasoning or of clinical validity.
"""
from __future__ import annotations

from dataclasses import dataclass

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

from brainmri.core.models import LoadedModel
from brainmri.core.preprocessing import CACHE_SIZE, to_model_input


@dataclass(frozen=True)
class GradCamResult:
    model_key: str
    target_index: int              # class the map explains
    predicted_index: int           # class the model predicted for this image
    probabilities: tuple[float, ...]
    cam: np.ndarray                # float32 (S, S) in [0, 1], S = model input size, model-input geometry
    activation_shape: tuple[int, ...]
    layer: str
    is_uniform: bool               # True when the map carries no spatial information (all zeros)


class _Hooks:
    def __init__(self, layer: torch.nn.Module):
        self.acts: torch.Tensor | None = None
        self.grads: torch.Tensor | None = None
        self._handle = layer.register_forward_hook(self._forward)

    def _forward(self, _module, _inputs, output):
        self.acts = output
        output.register_hook(self._save_grad)

    def _save_grad(self, grad):
        self.grads = grad

    def remove(self) -> None:
        self._handle.remove()


def compute_gradcam(model: LoadedModel, gray256: np.ndarray, target_index: int | None = None) -> GradCamResult:
    x = to_model_input(gray256, model.img_size, model.mean, model.std).to(model.device)
    hooks = _Hooks(model.target_layer())
    try:
        with torch.enable_grad():
            model.module.zero_grad(set_to_none=True)
            logits = model.module(x)
            probs = torch.softmax(logits.detach().float(), dim=1)[0]
            pred = int(probs.argmax())
            target = pred if target_index is None else int(target_index)
            if not 0 <= target < logits.shape[1]:
                raise ValueError(f"target class index {target} out of range")
            logits[0, target].backward()
        acts, grads = hooks.acts, hooks.grads
        if acts is None or grads is None:
            raise RuntimeError(f"Grad-CAM hooks on {model.spec.gradcam_layer} captured no activations/gradients")
        if acts.dim() != 4 or acts.shape != grads.shape:
            raise RuntimeError(f"unexpected activation/gradient shapes {tuple(acts.shape)} / {tuple(grads.shape)}")
        with torch.no_grad():
            weights = grads.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
            cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
            lo, hi = float(cam.min()), float(cam.max())
            uniform = hi - lo < 1e-12
            cam = torch.zeros_like(cam) if uniform else (cam - lo) / (hi - lo)
    finally:
        hooks.remove()
        model.module.zero_grad(set_to_none=True)
    return GradCamResult(model_key=model.spec.key, target_index=target, predicted_index=pred,
                         probabilities=tuple(float(p) for p in probs.cpu().numpy()),
                         cam=cam.cpu().numpy().astype(np.float32), activation_shape=tuple(acts.shape),
                         layer=model.spec.gradcam_layer_label, is_uniform=uniform)


def resize_cam(cam: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Bilinearly resize a map to (height, width)."""
    t = torch.from_numpy(np.ascontiguousarray(cam, dtype=np.float32))[None, None]
    return F.interpolate(t, size=size, mode="bilinear", align_corners=False)[0, 0].clamp_(0, 1).numpy()


def _bilinear_weights(n_out: int, n_in: int, offset: int, total: int) -> np.ndarray:
    """Row weights of ``F.interpolate(mode="bilinear", align_corners=False)`` from n_in to ``total`` samples,
    restricted to output samples offset .. offset + n_out - 1. Shape (n_out, n_in)."""
    dst = np.arange(offset, offset + n_out, dtype=np.float64)
    src = np.clip((dst + 0.5) * (n_in / total) - 0.5, 0.0, None)
    i0 = np.minimum(np.floor(src).astype(np.int64), n_in - 1)
    i1 = np.minimum(i0 + 1, n_in - 1)
    lam = src - i0
    w = np.zeros((n_out, n_in), dtype=np.float32)
    rows = np.arange(n_out)
    np.add.at(w, (rows, i0), (1.0 - lam).astype(np.float32))
    np.add.at(w, (rows, i1), lam.astype(np.float32))
    return w


def cam_to_original(cam: np.ndarray, width: int, height: int) -> np.ndarray:
    """Map a model-geometry map back onto the original (unpadded) image of size width x height.

    Preprocessing padded the image to a centred s x s square (s = max(w, h)) and scaled it uniformly,
    so the inverse is: scale the map to s x s and crop the padding away. Computed separably for the cropped
    region only (identical to bilinear upsampling then cropping, without allocating the s x s square).
    """
    s = max(width, height)
    top, left = (s - height) // 2, (s - width) // 2
    c = np.asarray(cam, dtype=np.float32)
    wy = _bilinear_weights(height, c.shape[0], top, s)
    wx = _bilinear_weights(width, c.shape[1], left, s)
    return np.clip(wy @ c @ wx.T, 0.0, 1.0)


def overlay(gray: np.ndarray, cam: np.ndarray, alpha: float = 0.4, colormap: str = "jet") -> np.ndarray:
    """Blend a [0, 1] map (resized to the image) over a grayscale uint8 image; returns RGB uint8."""
    if cam.shape != gray.shape:
        cam = resize_cam(cam, gray.shape)
    heat = matplotlib.colormaps[colormap](cam)[..., :3]
    base = np.repeat((gray.astype(np.float32) / 255.0)[..., None], 3, axis=2)
    out = (1 - alpha) * base + alpha * heat
    return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)


def model_view(gray256: np.ndarray, img_size: int) -> np.ndarray:
    """The uint8 image exactly as the model saw it (after the 256 -> img_size resize)."""
    from brainmri.core.preprocessing import resize_uint8
    if gray256.shape != (CACHE_SIZE, CACHE_SIZE):
        raise ValueError("expected a 256x256 image")
    return resize_uint8(gray256, img_size)[0].numpy()
