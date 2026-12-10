"""Split the model files into < 50 MB parts for Git (GitHub rejects files above 100 MB).

    uv run python tools/split_models.py      # after convert_checkpoint.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "src" / "brainmri" / "resources" / "models"
PARTS_DIR = ROOT / "models" / "parts"
PART_SIZE = 45 * 1024 * 1024


def main() -> int:
    manifest = json.loads((MODELS_DIR / "manifest.json").read_text())
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    for entry in manifest["models"].values():
        for old in PARTS_DIR.glob(entry["file"] + ".part*"):
            old.unlink()
        data = (MODELS_DIR / entry["file"]).read_bytes()
        names = []
        for i in range(0, len(data), PART_SIZE):
            name = f"{entry['file']}.part{i // PART_SIZE:02d}"
            (PARTS_DIR / name).write_bytes(data[i:i + PART_SIZE])
            names.append(name)
        entry["parts"] = names
        print(entry["file"], "->", ", ".join(names))
    (MODELS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
