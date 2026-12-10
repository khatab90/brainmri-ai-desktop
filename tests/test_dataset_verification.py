"""Reproduce the saved test-set predictions from the bundled weights (needs the original image cache).

Set BRAINMRI_CACHE_DIR (unpacked cache_256.zip) and BRAINMRI_SPLIT_MANIFEST (split_manifest.csv).
The cache contains the dataset images and is not distributed, so this test is skipped elsewhere.
"""
from __future__ import annotations

import csv
import hashlib
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from brainmri.core.evaluation import load_evaluation_bundle
from brainmri.core.inference import predict_batch
from brainmri.core.labels import CLASSES
from brainmri.core.metrics import classification_metrics
from brainmri.paths import evaluation_dir

CACHE = os.environ.get("BRAINMRI_CACHE_DIR")
MANIFEST = os.environ.get("BRAINMRI_SPLIT_MANIFEST")
pytestmark = [pytest.mark.models, pytest.mark.dataset,
              pytest.mark.skipif(not (CACHE and MANIFEST), reason="original test-split cache not provided")]


@pytest.mark.parametrize("key", ["convnextv2_tiny", "resnet50"])
def test_reproduces_saved_test_predictions(registry, cpu, key):
    bundle = load_evaluation_bundle(evaluation_dir())
    assert hashlib.sha256(Path(MANIFEST).read_bytes()).hexdigest() == bundle.split_manifest_sha256
    with open(MANIFEST, newline="", encoding="utf-8") as f:
        rows = sorted((r for r in csv.DictReader(f) if r["split"] == "test"), key=lambda r: r["uid"])
    saved = bundle.models[key]
    assert [r["uid"] for r in rows] == saved.uids
    images = np.stack([np.asarray(Image.open(Path(CACHE) / r["cache_file"]).convert("L")) for r in rows])
    probs = predict_batch(registry.get(key, cpu), images)
    assert (probs.argmax(1) == saved.probabilities.argmax(1)).all()
    # FP32 here vs FP16 autocast in the original GPU evaluation: tiny numeric differences only
    assert np.abs(probs - saved.probabilities).mean() < 1e-3
    y = np.array([CLASSES.index(r["label"]) for r in rows])
    m = classification_metrics(y, probs, list(CLASSES))
    assert m.confusion.tolist() == saved.saved_metrics["test"]["confusion_matrix"]
