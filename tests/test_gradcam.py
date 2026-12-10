"""Grad-CAM on the real architectures, plus isolated unit tests on a tiny mock model (clearly labelled)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from brainmri.core.gradcam import cam_to_original, compute_gradcam, model_view, overlay, resize_cam
from brainmri.core.model_specs import ModelSpec
from brainmri.core.models import LoadedModel


@pytest.mark.models
@pytest.mark.parametrize("key,channels", [("convnextv2_tiny", 768), ("resnet50", 2048)])
def test_gradcam_real_model(registry, cpu, phantom, key, channels):
    m = registry.get(key, cpu)
    layer = m.target_layer()
    n_hooks = len(layer._forward_hooks)
    r = compute_gradcam(m, phantom)
    assert r.activation_shape == (1, channels, 7, 7)
    assert r.cam.shape == (224, 224) and r.cam.dtype == np.float32
    assert np.isfinite(r.cam).all() and r.cam.min() >= 0 and r.cam.max() <= 1
    assert r.is_uniform or r.cam.max() == pytest.approx(1.0)
    assert r.target_index == r.predicted_index
    assert len(layer._forward_hooks) == n_hooks                  # hooks removed again
    assert all(p.grad is None for p in m.module.parameters())   # no gradient left behind


@pytest.mark.models
def test_gradcam_target_class_changes_map(registry, cpu, phantom):
    m = registry.get("convnextv2_tiny", cpu)
    maps = [compute_gradcam(m, phantom, t).cam for t in range(4)]
    assert any(not np.allclose(maps[0], mp, atol=1e-3) for mp in maps[1:])
    with pytest.raises(ValueError):
        compute_gradcam(m, phantom, 7)


class _TinyNet(torch.nn.Module):
    """MOCK model for isolated unit tests only — not the trained model."""

    def __init__(self, zero: bool = False):
        super().__init__()
        self.features = torch.nn.Conv2d(3, 4, 3, stride=32, padding=1)
        self.fc = torch.nn.Linear(4, 4)
        if zero:
            torch.nn.init.zeros_(self.features.weight)
            torch.nn.init.zeros_(self.features.bias)

    def forward(self, x):
        return self.fc(self.features(x).mean(dim=(2, 3)))


def _mock_loaded(zero=False) -> LoadedModel:
    spec = ModelSpec("mock", "Mock", "test", "mock", (), "features", "features")
    net = _TinyNet(zero).eval()
    return LoadedModel(spec, net, torch.device("cpu"), (0.5,) * 3, (0.5,) * 3, 224, {}, "0" * 64, 0.0)


def test_mock_uniform_map_is_flagged():
    r = compute_gradcam(_mock_loaded(zero=True), np.full((256, 256), 128, np.uint8))
    assert r.is_uniform and float(r.cam.max()) == 0.0


def test_cam_to_original_geometry_non_square():
    cam = np.zeros((224, 224), np.float32)
    cam[:, 112:] = 1.0                       # right half hot in model geometry
    w, h = 100, 200                          # portrait: padded left/right by 50 px each side
    out = cam_to_original(cam, w, h)
    assert out.shape == (h, w)
    assert out[:, :40].mean() < 0.05 and out[:, 60:].mean() > 0.95


def test_overlay_shapes_and_range():
    gray = np.random.default_rng(0).integers(0, 256, (300, 200), dtype=np.uint8)
    out = overlay(gray, np.random.default_rng(1).random((224, 224)).astype(np.float32))
    assert out.shape == (300, 200, 3) and out.dtype == np.uint8
    assert resize_cam(np.ones((7, 7), np.float32), (50, 60)).shape == (50, 60)


def test_model_view_is_224():
    assert model_view(np.zeros((256, 256), np.uint8), 224).shape == (224, 224)


@pytest.mark.parametrize("w,h", [(100, 200), (333, 120), (224, 224), (1, 50)])
def test_cam_to_original_equals_full_upsample_then_crop(w, h):
    """The separable cropped computation equals bilinear upsampling to s x s followed by cropping."""
    cam = np.random.default_rng(w * h).random((224, 224)).astype(np.float32)
    s = max(w, h)
    full = resize_cam(cam, (s, s))
    top, left = (s - h) // 2, (s - w) // 2
    assert np.allclose(cam_to_original(cam, w, h), full[top:top + h, left:left + w], atol=1e-4)
