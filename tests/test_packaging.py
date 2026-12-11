"""Resource layout used by the packaged application (PyInstaller) and the model parts in Git."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from brainmri import paths
from conftest import ROOT

MODELS = ROOT / "src" / "brainmri" / "resources" / "models"


def test_frozen_resources_dir(monkeypatch, tmp_path):
    monkeypatch.delenv("BRAINMRI_RESOURCES_DIR", raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    assert paths.resources_dir() == tmp_path / "brainmri" / "resources"
    assert paths.models_dir() == tmp_path / "brainmri" / "resources" / "models"


def test_source_resources_present():
    res = paths.resources_dir()
    assert (res / "models" / "manifest.json").is_file()
    for key in ("convnextv2_tiny", "resnet50"):
        for name in ("test_predictions.csv", "test_metrics.json", "train_config.json", "best_val_metrics.json",
                     "history.csv"):
            assert (res / "evaluation" / key / name).is_file(), (key, name)
    assert (res / "evaluation" / "provenance.json").is_file() and (res / "evaluation" / "mcnemar.json").is_file()


def test_user_data_dir_override(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAINMRI_DATA_DIR", str(tmp_path / "x"))
    assert paths.user_data_dir() == tmp_path / "x" and (tmp_path / "x").is_dir()


def test_model_parts_reassemble_to_manifest_hash():
    manifest = json.loads((MODELS / "manifest.json").read_text())
    for entry in manifest["models"].values():
        h, size = hashlib.sha256(), 0
        for name in entry["parts"]:
            part = ROOT / "models" / "parts" / name
            assert part.stat().st_size < 50 * 1024 * 1024        # below GitHub's warning threshold
            data = part.read_bytes()
            h.update(data)
            size += len(data)
        assert h.hexdigest() == entry["sha256"] and size == entry["size"]


def test_no_pickle_checkpoints_shipped():
    shipped = list(Path(paths.resources_dir()).rglob("*"))
    assert not [p for p in shipped if p.suffix in {".pt", ".pth", ".pkl", ".ckpt"}]


def test_installer_adds_a_desktop_shortcut_by_default():
    iss = (ROOT / "packaging" / "installer.iss").read_text(encoding="utf-8")
    task = next(line for line in iss.splitlines() if line.startswith('Name: "desktopicon"'))
    assert "unchecked" not in task.lower()
    assert any(line.startswith('Name: "{autodesktop}\\BrainMRI AI"') and "Tasks: desktopicon" in line
               for line in iss.splitlines())
