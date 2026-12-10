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
    assert report["ok"] and report["finished"] and "running" not in report
    assert set(report["phantom"]) == {"convnextv2_tiny", "resnet50"}


def test_check_selftest_rejects_unfinished_report(tmp_path, monkeypatch, capsys):
    """A run that died or hung mid-way leaves an unfinished report; it must never count as a pass."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packaging"))
    import check_selftest

    report = tmp_path / "selftest.json"
    report.write_text(json.dumps({"ok": True, "finished": False, "running": "history_and_report", "checks": {},
                                  "phantom": {}, "qt_messages": ["QtFatalMsg: no platform plugin"]}))
    golden = tmp_path / "golden.json"
    golden.write_text(json.dumps({"phantom": {}}))
    monkeypatch.setattr(sys, "argv", ["check_selftest.py", str(report), str(golden)])
    assert check_selftest.main() == 1
    printed = capsys.readouterr().out
    assert "did not finish (last check started: history_and_report)" in printed and "no platform plugin" in printed
