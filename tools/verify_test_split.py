"""Re-run both bundled models on the original held-out test split and compare with the saved results.

Needs the original project's preprocessed image cache (``cache_256.zip`` unpacked) and split manifest,
which are not distributed with the application:

    uv run python tools/verify_test_split.py --cache-dir path/to/cache_256 \
        --manifest path/to/split_manifest.csv --out verification.json

For every test image it compares the app's softmax probabilities with ``test_predictions.csv`` from
the original evaluation and recomputes accuracy, macro-F1, ROC-AUC (OvR macro) and the confusion matrix.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from brainmri.core.evaluation import load_evaluation_bundle  # noqa: E402
from brainmri.core.inference import predict_batch  # noqa: E402
from brainmri.core.labels import CLASSES  # noqa: E402
from brainmri.core.metrics import classification_metrics  # noqa: E402
from brainmri.core.model_specs import MODEL_SPECS  # noqa: E402
from brainmri.core.models import ModelRegistry  # noqa: E402
from brainmri.paths import evaluation_dir, models_dir  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    bundle = load_evaluation_bundle(evaluation_dir())
    manifest_sha = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    if manifest_sha != bundle.split_manifest_sha256:
        raise SystemExit(f"split manifest hash {manifest_sha} differs from the evaluation's "
                         f"{bundle.split_manifest_sha256}")
    with open(args.manifest, newline="", encoding="utf-8") as f:
        rows = sorted((r for r in csv.DictReader(f) if r["split"] == "test"), key=lambda r: r["uid"])
    uids = [r["uid"] for r in rows]
    y = np.array([CLASSES.index(r["label"]) for r in rows])
    images = np.stack([np.asarray(Image.open(args.cache_dir / r["cache_file"]).convert("L")) for r in rows])
    registry = ModelRegistry(models_dir())
    report = {"split_manifest_sha256": manifest_sha, "n_test": len(uids), "torch": torch.__version__, "models": {}}
    for key in MODEL_SPECS:
        saved = bundle.models[key]
        if list(saved.uids) != uids:
            raise SystemExit(f"{key}: saved predictions are not over the manifest's test split")
        model = registry.get(key, torch.device("cpu"))
        t0 = time.perf_counter()
        probs = predict_batch(model, images)
        secs = time.perf_counter() - t0
        diff = np.abs(probs - saved.probabilities)
        agree = int((probs.argmax(1) == saved.probabilities.argmax(1)).sum())
        m = classification_metrics(y, probs, list(CLASSES))
        s = saved.saved_metrics["test"]
        rep = {"seconds": round(secs, 1), "max_abs_prob_diff": float(diff.max()),
               "mean_abs_prob_diff": float(diff.mean()), "argmax_agreement": f"{agree}/{len(uids)}",
               "recomputed": {"accuracy": m.accuracy, "macro_f1": m.macro_f1, "roc_auc_ovr_macro": m.roc_auc_ovr_macro,
                              "confusion_matrix": m.confusion.tolist()},
               "saved": {"accuracy": s["accuracy"], "macro_f1": s["macro_f1"], "roc_auc_ovr_macro": s["roc_auc_ovr_macro"],
                         "confusion_matrix": s["confusion_matrix"]}}
        rep["confusion_matrix_identical"] = rep["recomputed"]["confusion_matrix"] == s["confusion_matrix"]
        report["models"][key] = rep
        print(f"{key}: {secs:.0f}s, argmax agreement {agree}/{len(uids)}, max |dp| {diff.max():.2e}, "
              f"acc {m.accuracy:.4f} (saved {s['accuracy']:.4f}), F1 {m.macro_f1:.4f} (saved {s['macro_f1']:.4f}), "
              f"AUC {m.roc_auc_ovr_macro:.4f} (saved {s['roc_auc_ovr_macro']:.4f}), "
              f"CM identical: {rep['confusion_matrix_identical']}")
    if args.out:
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
