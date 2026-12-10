"""Shared fixtures. Model-dependent tests use the real bundled checkpoints (marker: models)."""
from __future__ import annotations

import os

from brainmri.headless import use_headless_platform

use_headless_platform()   # offscreen, or the native platform on Windows (offscreen has no fonts there)
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

from brainmri.core.models import ModelRegistry  # noqa: E402
from brainmri.paths import models_dir  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _models_present() -> bool:
    d = models_dir()
    return (d / "convnextv2_tiny.safetensors").is_file() and (d / "resnet50.safetensors").is_file()


def pytest_collection_modifyitems(config, items):
    if not _models_present():
        skip = pytest.mark.skip(reason="model files not assembled (run tools/assemble_models.py)")
        for item in items:
            if "models" in item.keywords:
                item.add_marker(skip)


@pytest.fixture(autouse=True)
def isolated_user_data(tmp_path, monkeypatch):
    """Never touch the real per-user data directory from tests."""
    monkeypatch.setenv("BRAINMRI_DATA_DIR", str(tmp_path / "userdata"))


@pytest.fixture(scope="session")
def registry() -> ModelRegistry:
    return ModelRegistry(models_dir())


@pytest.fixture(scope="session")
def cpu() -> torch.device:
    return torch.device("cpu")


@pytest.fixture(scope="session")
def phantom():
    from brainmri.selftest import make_phantom
    return make_phantom()
