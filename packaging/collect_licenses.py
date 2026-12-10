"""Copy the license files of every installed runtime distribution into the bundle (licenses/).

    uv run python packaging/collect_licenses.py dist/BrainMRI-AI/licenses
"""
from __future__ import annotations

import importlib.metadata as md
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEV_ONLY = {"pytest", "pytest-qt", "pypdf", "scikit-learn", "pandas", "ruff", "pyinstaller", "pyinstaller-hooks-contrib",
            "pluggy", "iniconfig", "pygments", "scipy", "joblib", "threadpoolctl", "tzdata", "python-dateutil",
            "altgraph", "pefile", "pywin32-ctypes", "setuptools", "colorama", "brainmri-ai-desktop", "six"}


def main() -> int:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    index = ["# Third-party licenses bundled with BrainMRI AI", ""]
    for dist in sorted(md.distributions(), key=lambda d: d.metadata["Name"].lower()):
        name = dist.metadata["Name"]
        if name.lower() in DEV_ONLY:
            continue
        lic = dist.metadata.get("License-Expression") or dist.metadata.get("License") or ""
        lic = lic.splitlines()[0][:80] if lic else "see files"
        files = [f for f in (dist.files or []) if any(k in f.name.upper() for k in ("LICENSE", "LICENCE", "COPYING",
                                                                                       "NOTICE", "AUTHORS"))]
        target = out / f"{name}-{dist.version}"
        copied = 0
        for f in files:
            src = Path(dist.locate_file(f))
            if src.is_file():
                target.mkdir(exist_ok=True)
                shutil.copy(src, target / f"{f.parent.name}_{f.name}" if f.parent.name else target / f.name)
                copied += 1
        index.append(f"- {name} {dist.version}: {lic} ({copied} file(s))")
    for doc in ("LICENSE", "MODEL_LICENSE.md", "THIRD_PARTY_NOTICES.md"):
        shutil.copy(ROOT / doc, out.parent / doc)
    (out / "INDEX.md").write_text("\n".join(index) + "\n", encoding="utf-8")
    print("\n".join(index))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
