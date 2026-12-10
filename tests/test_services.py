"""Service-layer behaviour that does not need the model files."""
from __future__ import annotations

from brainmri.core.device import resolve_device
from brainmri.core.errors import ModelLoadError
from brainmri.services.analysis import AnalysisService
from brainmri.storage.history import HistoryStore


class _FailingRegistry:
    def __init__(self, error: Exception):
        self.error = error

    def get(self, key, device):
        raise self.error


def test_unexpected_model_load_errors_do_not_reach_the_user(tmp_path):
    """Regression: any exception text (internals, install paths, markup) was shown in the UI."""
    svc = AnalysisService(_FailingRegistry(RuntimeError("<b>CUDA</b> C:/internal/path/torch.dll")),
                          HistoryStore(tmp_path), resolve_device("cpu"))
    errors = svc.load_models()
    assert set(errors) == {"convnextv2_tiny", "resnet50"}
    for message in errors.values():
        assert "internal" not in message and "<b>" not in message and "log file" in message


def test_expected_model_load_errors_keep_their_message(tmp_path):
    svc = AnalysisService(_FailingRegistry(ModelLoadError("The model file convnextv2_tiny.safetensors is missing.")),
                          HistoryStore(tmp_path), resolve_device("cpu"))
    assert svc.load_models()["convnextv2_tiny"] == "The model file convnextv2_tiny.safetensors is missing."
