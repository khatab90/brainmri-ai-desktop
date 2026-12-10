"""Integration tests with the real trained checkpoints (marker: models)."""
from __future__ import annotations

import json
import shutil

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from brainmri.core.device import resolve_device
from brainmri.core.errors import ModelLoadError
from brainmri.core.inference import predict, predict_batch
from brainmri.core.labels import CLASSES
from brainmri.core.model_specs import MODEL_SPECS
from brainmri.core.models import build_architecture, load_model, read_manifest
from brainmri.paths import models_dir

pytestmark = pytest.mark.models
KEYS = list(MODEL_SPECS)


@pytest.mark.parametrize("key", KEYS)
def test_checkpoint_metadata_matches_training(key):
    with safe_open(str(models_dir() / f"{key}.safetensors"), framework="pt") as f:
        meta = {k: json.loads(v) for k, v in f.metadata().items()}
    assert meta["timm_name"] == MODEL_SPECS[key].timm_name
    assert tuple(meta["classes"]) == CLASSES
    assert meta["img_size"] == 224
    assert meta["mean"] == [0.485, 0.456, 0.406] and meta["std"] == [0.229, 0.224, 0.225]
    assert meta["split_manifest_sha256"].startswith("5070281f")
    assert meta["epoch"] == {"convnextv2_tiny": 9, "resnet50": 30}[key]


@pytest.mark.parametrize("key", KEYS)
def test_strict_architecture_compatibility(key):
    state = load_file(str(models_dir() / f"{key}.safetensors"))
    model = build_architecture(MODEL_SPECS[key])
    assert model.load_state_dict(state, strict=True).missing_keys == []
    head = "head.fc.weight" if key.startswith("convnext") else "fc.weight"
    assert state[head].shape[0] == len(CLASSES)


@pytest.mark.parametrize("key", KEYS)
def test_registry_loads_once_and_predicts(registry, cpu, phantom, key):
    m = registry.get(key, cpu)
    assert registry.get(key, cpu) is m                       # cached, not reloaded
    assert m.sha256 == read_manifest(models_dir())[key].sha256
    assert not m.module.training
    p = predict(m, phantom)
    assert len(p.probabilities) == 4 and sum(p.probabilities) == pytest.approx(1.0, abs=1e-5)
    assert all(0 <= v <= 1 for v in p.probabilities)
    assert p.predicted_index == int(np.argmax(p.probabilities)) and p.confidence == max(p.probabilities)
    assert np.allclose(np.exp(p.logits) / np.exp(p.logits).sum(), p.probabilities, atol=1e-6)
    assert p.device == "cpu" and p.inference_ms > 0


@pytest.mark.parametrize("key", KEYS)
def test_batch_equals_single(registry, cpu, phantom, key):
    m = registry.get(key, cpu)
    batch = predict_batch(m, np.stack([phantom, np.flipud(phantom).copy()]))
    assert batch.shape == (2, 4)
    assert np.allclose(batch[0], predict(m, phantom).probabilities, atol=1e-5)


@pytest.mark.parametrize("key", KEYS)
def test_golden_phantom_outputs(registry, cpu, phantom, key):
    from conftest import ROOT
    golden = json.loads((ROOT / "tests" / "golden" / "phantom_outputs.json").read_text())["phantom"][key]
    p = predict(registry.get(key, cpu), phantom)
    assert np.allclose(p.probabilities, golden["probabilities"], atol=1e-4)


def test_corrupted_model_file_is_rejected(tmp_path, cpu):
    work = tmp_path / "models"
    shutil.copytree(models_dir(), work)
    f = work / "resnet50.safetensors"
    data = bytearray(f.read_bytes())
    data[-100] ^= 0xFF
    f.write_bytes(bytes(data))
    with pytest.raises(ModelLoadError, match="SHA-256 mismatch"):
        load_model("resnet50", cpu, work)


def test_missing_model_file_is_reported(tmp_path, cpu):
    work = tmp_path / "models"
    work.mkdir()
    shutil.copy(models_dir() / "manifest.json", work)
    with pytest.raises(ModelLoadError, match="missing"):
        load_model("convnextv2_tiny", cpu, work)


def test_wrong_class_order_is_rejected(tmp_path, cpu):
    work = tmp_path / "models"
    work.mkdir()
    src = models_dir() / "resnet50.safetensors"
    with safe_open(str(src), framework="pt") as f:
        meta = dict(f.metadata())
    meta["classes"] = json.dumps(["meningioma", "glioma", "notumor", "pituitary"])
    out = work / "resnet50.safetensors"
    save_file(load_file(str(src)), str(out), metadata=meta)
    manifest = json.loads((models_dir() / "manifest.json").read_text())
    from brainmri.core.models import sha256_file
    manifest["models"]["resnet50"].update(sha256=sha256_file(out), size=out.stat().st_size)
    (work / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ModelLoadError, match="class order"):
        load_model("resnet50", cpu, work)


def test_device_falls_back_to_cpu_when_cuda_missing(monkeypatch):
    monkeypatch.setattr("brainmri.core.device.cuda_available", lambda: False)
    info = resolve_device("cuda")
    assert info.device.type == "cpu" and "not available" in info.note


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_cuda_inference_matches_cpu(registry, phantom):
    cpu_p = predict(registry.get("convnextv2_tiny", torch.device("cpu")), phantom)
    gpu_p = predict(registry.get("convnextv2_tiny", torch.device("cuda", 0)), phantom)
    assert gpu_p.device.startswith("cuda")
    assert np.allclose(cpu_p.probabilities, gpu_p.probabilities, atol=1e-3)
