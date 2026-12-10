"""Check a PyInstaller one-folder bundle contains every resource the app needs (CI gate).

    python packaging/verify_bundle.py dist/BrainMRI-AI
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


def main() -> int:
    root = Path(sys.argv[1])
    internal = root / "_internal"
    res = internal / "brainmri" / "resources"
    exe = root / ("BrainMRI-AI.exe" if sys.platform == "win32" else "BrainMRI-AI")
    problems = []
    if not exe.is_file():
        problems.append(f"missing executable {exe}")
    manifest = json.loads((res / "models" / "manifest.json").read_text(encoding="utf-8"))
    for key, entry in manifest["models"].items():
        f = res / "models" / entry["file"]
        if not f.is_file():
            problems.append(f"missing model {f}")
            continue
        h = hashlib.sha256()
        with open(f, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        if h.hexdigest() != entry["sha256"]:
            problems.append(f"model {key} checksum mismatch")
    for rel in ["evaluation/provenance.json", "evaluation/mcnemar.json", "icons/app.ico", "icons/app.png",
                "icons/chevron-down.svg", "icons/chevron-up.svg"] + [
            f"evaluation/{k}/{n}" for k in ("convnextv2_tiny", "resnet50")
            for n in ("test_predictions.csv", "test_metrics.json", "train_config.json", "best_val_metrics.json",
                      "history.csv")]:
        if not (res / rel).is_file():
            problems.append(f"missing resource {rel}")
    # torchvision registers its operators at import time and fails without its C++ extension.
    if not list((internal / "torchvision").glob("_C_stable*")):
        problems.append("torchvision C++ extension _C_stable not bundled")
    lic = root / "licenses"
    for pattern in ("INDEX.md", "Python-[0-9]*/LICENSE.txt", "PySide6_Essentials-*/lgpl-3.0.txt",
                    "PySide6_Essentials-*/gpl-3.0.txt", "shiboken6-*/lgpl-3.0.txt", "shiboken6-*/gpl-3.0.txt",
                    "torchvision-*/torchvision-BSD-3-Clause.txt", "torch-*/*", "timm-*/*"):
        if not list(lic.glob(pattern)):
            problems.append(f"missing license file licenses/{pattern}")
    # Globs are case-insensitive on Windows: "Python-*" would also match python-dateutil.
    for py_dir in lic.glob("Python-[0-9]*"):
        text = " ".join(p.read_text(encoding="utf-8", errors="replace") for p in py_dir.glob("*.txt")).lower()
        for component in ("OpenSSL", "libffi", "zlib", "expat", "libmpdec", "bzip2"):
            if component.lower() not in text:
                problems.append(f"{py_dir.relative_to(root)} has no notice for {component}")
    for doc in ("LICENSE", "MODEL_LICENSE.md", "THIRD_PARTY_NOTICES.md"):
        if not (root / doc).is_file():
            problems.append(f"missing {doc} next to the executable")
    plugins = list(internal.rglob("qwindows.dll" if sys.platform == "win32" else "libqxcb.so"))
    if not plugins:
        problems.append("Qt platform plugin not bundled")
    if list(root.rglob("*.pt")) or list(root.rglob("*.pth")):
        problems.append("pickle checkpoints must not be shipped")
    size = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    print(f"bundle: {root} — {size / 1e6:.0f} MB, {sum(1 for _ in root.rglob('*'))} entries")
    for p in problems:
        print("PROBLEM:", p)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
