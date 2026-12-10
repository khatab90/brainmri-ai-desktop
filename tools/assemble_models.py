"""Re-assemble the model files from models/parts and verify their SHA-256 (standard library only).

Run once after cloning, and in CI before tests and packaging:

    python tools/assemble_models.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "src" / "brainmri" / "resources" / "models"
PARTS_DIR = ROOT / "models" / "parts"


def main() -> int:
    manifest = json.loads((MODELS_DIR / "manifest.json").read_text(encoding="utf-8"))
    ok = True
    for key, entry in manifest["models"].items():
        target = MODELS_DIR / entry["file"]
        h = hashlib.sha256()
        tmp = target.with_suffix(".tmp")
        with open(tmp, "wb") as out:
            for name in entry["parts"]:
                data = (PARTS_DIR / name).read_bytes()
                h.update(data)
                out.write(data)
        if h.hexdigest() != entry["sha256"] or tmp.stat().st_size != entry["size"]:
            tmp.unlink()
            print(f"ERROR {key}: assembled file does not match the manifest checksum", file=sys.stderr)
            ok = False
            continue
        tmp.replace(target)
        print(f"{key}: {target.relative_to(ROOT)} ({entry['size']:,} bytes, sha256 verified)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
