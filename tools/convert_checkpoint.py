"""Convert an original training checkpoint (best.pt) into the safetensors file the app loads.

The original checkpoints are pickles that also hold numpy scalars, so they can only be opened with
``torch.load(weights_only=False)``, which executes arbitrary code from the file. The app therefore
never loads pickles: this tool (run once, by the maintainer, on their own trusted files) copies the
state_dict tensors unchanged into safetensors, stores the checkpoint metadata as JSON strings, and
verifies that every tensor round-trips bit-for-bit.

    uv run python tools/convert_checkpoint.py --key convnextv2_tiny --checkpoint path/to/best.pt

Before unpickling, the file's SHA-256 must equal the source checkpoint recorded in models/manifest.json, so a
substituted file is never executed. Converting a genuinely new checkpoint needs ``--new-checkpoint``.

Afterwards run ``tools/split_models.py`` to refresh the committed parts. Note: re-converting the same checkpoint
gives identical tensors and metadata, but safetensors may order the JSON header keys differently, so the file
hash can change; the manifest always pins the committed bytes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from brainmri.core.labels import CLASSES  # noqa: E402
from brainmri.core.model_specs import MODEL_SPECS  # noqa: E402
from brainmri.core.models import build_architecture  # noqa: E402

MODELS_DIR = ROOT / "src" / "brainmri" / "resources" / "models"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key", required=True, choices=sorted(MODEL_SPECS))
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--new-checkpoint", action="store_true",
                    help="accept a checkpoint whose hash is not the one recorded in the manifest (a new, trusted file)")
    args = ap.parse_args()
    spec = MODEL_SPECS[args.key]
    manifest_path = MODELS_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"format_version": 1, "models": {}}
    digest = sha256(args.checkpoint)
    expected = manifest["models"].get(spec.key, {}).get("source", {}).get("sha256")
    if digest != expected and not args.new_checkpoint:
        raise SystemExit(f"{args.checkpoint} has sha256 {digest}, but the manifest records {expected} for "
                         f"{spec.key}. Refusing to unpickle it; pass --new-checkpoint only for a new file you trust.")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)  # trusted maintainer file only
    if ck["timm_name"] != spec.timm_name or list(ck["classes"]) != list(CLASSES):
        raise SystemExit(f"checkpoint does not match {spec.key}: {ck['timm_name']} {ck['classes']}")
    state = {k: v.detach().clone().contiguous() for k, v in ck["model"].items()}
    build_architecture(spec).load_state_dict(state, strict=True)   # architecture check before writing
    val = {k: float(v) for k, v in ck.get("val_metrics", {}).items()}
    source = {"file": "best.pt", "sha256": digest, "size": args.checkpoint.stat().st_size,
              "epoch": int(ck["epoch"]), "split_manifest_sha256": ck["manifest_sha256"], "val_metrics": val}
    meta = {"format_version": 1, "model_key": spec.key, "timm_name": ck["timm_name"], "classes": list(ck["classes"]),
            "mean": list(ck["mean"]), "std": list(ck["std"]), "img_size": int(ck["img_size"]),
            "epoch": int(ck["epoch"]), "split_manifest_sha256": ck["manifest_sha256"], "val_metrics": val,
            "source_checkpoint_sha256": source["sha256"]}
    out = MODELS_DIR / f"{spec.key}.safetensors"
    save_file(state, str(out), metadata={k: json.dumps(v) for k, v in meta.items()})
    back = load_file(str(out))
    assert back.keys() == state.keys()
    for k, v in state.items():
        if v.dtype != back[k].dtype or not torch.equal(v, back[k]):
            raise SystemExit(f"round-trip mismatch in {k}")
    manifest["models"][spec.key] = {"file": out.name, "sha256": sha256(out), "size": out.stat().st_size,
                                    "source": source}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"{out.name}: {len(state)} tensors, {sum(v.numel() for v in state.values()):,} values, "
          f"bit-identical round trip; sha256 {manifest['models'][spec.key]['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
