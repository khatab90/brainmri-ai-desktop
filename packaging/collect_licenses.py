"""Copy the license files of every runtime distribution into the bundle (``licenses/``).

The set of distributions is the transitive closure of this project's runtime requirements (``Requires-Dist``
without extras, environment markers evaluated for the running interpreter), so build and test tools are never
listed and no runtime dependency can be missed.

    uv run python packaging/collect_licenses.py dist/BrainMRI-AI/licenses
"""
from __future__ import annotations

import importlib.metadata as md
import shutil
import sys
import sysconfig
from pathlib import Path, PurePosixPath

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[1]
PROJECT = "brainmri-ai-desktop"
THIRD_PARTY = ROOT / "packaging" / "third_party"
# License texts that the wheels do not ship (PySide6 wheels only carry the commercial Qt license reference;
# the torchvision wheel carries no license file). Copied next to the distribution's own files.
EXTRA_TEXTS = {
    "pyside6-essentials": ["lgpl-3.0.txt", "gpl-3.0.txt"],
    "shiboken6": ["lgpl-3.0.txt", "gpl-3.0.txt"],
    "torchvision": ["torchvision-BSD-3-Clause.txt"],
}
LICENSE_HINTS = ("LICENSE", "LICENCE", "COPYING", "NOTICE", "AUTHORS")


def runtime_distributions(project: str = PROJECT) -> list[md.Distribution]:
    """The installed distributions ``project`` needs at runtime (excluding the project itself)."""
    seen: dict[str, md.Distribution] = {}
    todo = [canonicalize_name(project)]
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        dist = md.distribution(name)
        seen[name] = dist
        for raw in dist.requires or []:
            req = Requirement(raw)
            if req.marker is not None and not req.marker.evaluate({"extra": ""}):
                continue
            todo.append(canonicalize_name(req.name))
    seen.pop(canonicalize_name(project))
    return sorted(seen.values(), key=lambda d: canonicalize_name(d.metadata["Name"]))


def license_label(dist: md.Distribution) -> str:
    expression = dist.metadata.get("License-Expression")
    if expression:
        return expression.strip()
    lic = (dist.metadata.get("License") or "").strip()
    if lic and "\n" not in lic and len(lic) <= 80:
        return lic
    classifiers = [c.split(" :: ")[-1] for c in dist.metadata.get_all("Classifier") or [] if c.startswith("License ::")]
    return "; ".join(classifiers) or "see files"


def python_license() -> Path | None:
    """The license of the Python runtime that PyInstaller bundles (location differs per installer)."""
    for p in (Path(sys.base_prefix) / "LICENSE.txt", Path(sysconfig.get_path("stdlib")) / "LICENSE.txt",
              Path(sys.base_prefix) / "LICENSE"):
        if p.is_file():
            return p
    return None


def main() -> int:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    index = ["# Third-party licenses bundled with BrainMRI AI", "",
             "Runtime distributions (transitive dependencies of the application) and their license files.", ""]
    missing = []
    py = python_license()
    if py is None:
        missing.append("Python runtime")
    else:
        version = ".".join(map(str, sys.version_info[:3]))
        target = out / f"Python-{version}"
        target.mkdir(exist_ok=True)
        shutil.copy(py, target / "LICENSE.txt")
        # The Windows python.org build's LICENSE.txt omits most incorporated libraries (OpenSSL, zlib, expat, ...).
        shutil.copy(THIRD_PARTY / "python-incorporated-software.txt", target / "INCORPORATED-SOFTWARE.txt")
        index.append(f"- Python {version} runtime: PSF-2.0 (1 file(s))")
    for dist in runtime_distributions():
        name, key = dist.metadata["Name"], canonicalize_name(dist.metadata["Name"])
        target = out / f"{name}-{dist.version}"
        copied = 0
        for f in dist.files or []:
            rel = PurePosixPath(str(f).replace("\\", "/"))   # RECORD entries may use backslashes on Windows
            if not any(h in rel.name.upper() for h in LICENSE_HINTS):
                continue
            src = Path(dist.locate_file(f))
            if src.is_file():
                target.mkdir(exist_ok=True)
                shutil.copy(src, target / (f"{rel.parent.name}_{rel.name}" if rel.parent.name else rel.name))
                copied += 1
        for text in EXTRA_TEXTS.get(key, []):
            target.mkdir(exist_ok=True)
            shutil.copy(THIRD_PARTY / text, target / text)
            copied += 1
        if copied == 0:
            missing.append(name)
        index.append(f"- {name} {dist.version}: {license_label(dist)} ({copied} file(s))")
    for doc in ("LICENSE", "MODEL_LICENSE.md", "THIRD_PARTY_NOTICES.md"):
        shutil.copy(ROOT / doc, out.parent / doc)
    (out / "INDEX.md").write_text("\n".join(index) + "\n", encoding="utf-8")
    print("\n".join(index))
    if missing:
        print(f"ERROR: no license text found for: {', '.join(missing)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
