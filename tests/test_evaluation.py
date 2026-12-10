"""The bundled evaluation artifacts: metrics are recomputed and must equal the saved values."""
from __future__ import annotations

import json
import shutil

import numpy as np
import pytest
from sklearn import metrics as skm

from brainmri.core.errors import EvaluationDataError
from brainmri.core.evaluation import load_evaluation_bundle
from brainmri.core.labels import CLASSES
from brainmri.paths import evaluation_dir


@pytest.fixture(scope="module")
def bundle():
    return load_evaluation_bundle(evaluation_dir())


def test_both_models_same_test_split(bundle):
    a, b = bundle.models["convnextv2_tiny"], bundle.models["resnet50"]
    assert bundle.n_test == 1042 and a.uids == b.uids
    assert np.bincount(a.y_true, minlength=4).tolist() == [333, 254, 201, 254]
    assert bundle.split_manifest_sha256 == "5070281fac3be49b83bb433feb4544704f95f62fe5f0154c5fb66a7aadace3c4"


@pytest.mark.parametrize("key", ["convnextv2_tiny", "resnet50"])
def test_recomputed_equals_saved(bundle, key):
    ev = bundle.models[key]
    assert ev.consistent, ev.consistency
    pred = ev.probabilities.argmax(1)
    assert ev.metrics.roc_auc_ovr_macro == pytest.approx(
        skm.roc_auc_score(ev.y_true, ev.probabilities, multi_class="ovr", average="macro"), abs=1e-12)
    assert ev.metrics.macro_f1 == pytest.approx(skm.f1_score(ev.y_true, pred, average="macro"), abs=1e-12)
    saved_auc = ev.saved_metrics["test"]["per_class_auc"]
    for k, c in enumerate(CLASSES):
        assert ev.metrics.per_class_auc[k] == pytest.approx(saved_auc[c], abs=1e-9)


def test_mcnemar_recomputed(bundle):
    mc = bundle.mcnemar
    saved = bundle.mcnemar_saved
    assert (mc.only_a, mc.only_b) == (saved["only_convnextv2_tiny"], saved["only_resnet50"])
    assert mc.p_value == pytest.approx(bundle.mcnemar_saved["p_value"])


def test_tampered_predictions_are_detected(tmp_path):
    work = tmp_path / "evaluation"
    shutil.copytree(evaluation_dir(), work)
    csv_path = work / "resnet50" / "test_predictions.csv"
    lines = csv_path.read_text().splitlines()
    f = lines[1].split(",")
    f[5:9] = ["0.0", "0.0", "0.0", "1.0"] if f[2] != "pituitary" else ["1.0", "0.0", "0.0", "0.0"]
    lines[1] = ",".join(f)
    csv_path.write_text("\n".join(lines) + "\n")
    ev = load_evaluation_bundle(work).models["resnet50"]
    assert not ev.consistent


def test_wrong_manifest_hash_is_rejected(tmp_path):
    work = tmp_path / "evaluation"
    shutil.copytree(evaluation_dir(), work)
    prov = json.loads((work / "provenance.json").read_text())
    prov["split_manifest_sha256"] = "0" * 64
    (work / "provenance.json").write_text(json.dumps(prov))
    with pytest.raises(EvaluationDataError, match="different split manifest"):
        load_evaluation_bundle(work)


def test_missing_file_is_reported(tmp_path):
    work = tmp_path / "evaluation"
    shutil.copytree(evaluation_dir(), work)
    (work / "mcnemar.json").unlink()
    with pytest.raises(EvaluationDataError, match="mcnemar.json"):
        load_evaluation_bundle(work)
