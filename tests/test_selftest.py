"""The headless self-test used by CI on the packaged application."""
from __future__ import annotations

import json

import pytest

from brainmri.selftest import make_phantom, run_self_test


def test_phantom_is_deterministic():
    a, b = make_phantom(), make_phantom()
    assert a.shape == (256, 256) and a.dtype.name == "uint8" and (a == b).all()


@pytest.mark.models
def test_self_test_passes(tmp_path, qapp):
    out = tmp_path / "selftest.json"
    assert run_self_test(out) == 0
    report = json.loads(out.read_text())
    assert report["ok"] and set(report["phantom"]) == {"convnextv2_tiny", "resnet50"}
