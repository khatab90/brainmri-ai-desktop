"""Unit tests: NumPy metrics agree with scikit-learn / SciPy (the original evaluation's libraries)."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import binomtest
from sklearn import metrics as skm

from brainmri.core.metrics import classification_metrics, confusion_matrix, mcnemar_exact, roc_curve

NAMES = ["a", "b", "c", "d"]


def _data(n=500, seed=0, ties=False):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 4, n)
    logits = rng.normal(size=(n, 4)) + 2.0 * np.eye(4)[y]
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    if ties:
        p = np.round(p, 1)
        p = p / p.sum(1, keepdims=True)
    return y, p


@pytest.mark.parametrize("seed,ties", [(0, False), (1, False), (2, True), (3, True)])
def test_against_sklearn(seed, ties):
    y, p = _data(seed=seed, ties=ties)
    m = classification_metrics(y, p, NAMES)
    pred = p.argmax(1)
    assert m.accuracy == pytest.approx(skm.accuracy_score(y, pred), abs=1e-12)
    assert m.macro_f1 == pytest.approx(skm.f1_score(y, pred, average="macro", zero_division=0), abs=1e-12)
    assert m.macro_precision == pytest.approx(skm.precision_score(y, pred, average="macro", zero_division=0), abs=1e-12)
    assert m.macro_recall == pytest.approx(skm.recall_score(y, pred, average="macro", zero_division=0), abs=1e-12)
    assert m.roc_auc_ovr_macro == pytest.approx(skm.roc_auc_score(y, p, multi_class="ovr", average="macro"), abs=1e-12)
    assert np.array_equal(m.confusion, skm.confusion_matrix(y, pred, labels=range(4)))
    for k in range(4):
        fpr, tpr, _ = roc_curve(y == k, p[:, k])
        sk_fpr, sk_tpr, _ = skm.roc_curve(y == k, p[:, k], drop_intermediate=False)
        assert np.allclose(fpr, sk_fpr) and np.allclose(tpr, sk_tpr)
        assert m.per_class_auc[k] == pytest.approx(skm.roc_auc_score(y == k, p[:, k]), abs=1e-12)


def test_missing_class_is_reported_not_hidden():
    y, p = _data()
    keep = y != 3
    y, p = y[keep], p[keep]
    m = classification_metrics(y, p, NAMES)
    assert m.per_class_auc[3] is None and m.support[3] == 0
    assert any("ROC-AUC of d" in u for u in m.undefined)
    assert any("recall of d" in u for u in m.undefined)
    assert m.roc_auc_ovr_macro == pytest.approx(np.mean([a for a in m.per_class_auc if a is not None]))


def test_never_predicted_class_precision_zero():
    y = np.array([0, 1, 2, 3])
    p = np.eye(4)[[0, 1, 2, 2]]
    m = classification_metrics(y, p, NAMES)
    assert m.precision[3] == 0.0 and any("precision of d" in u for u in m.undefined)


def test_single_class_has_undefined_auc():
    m = classification_metrics(np.zeros(5, int), np.tile([0.7, 0.1, 0.1, 0.1], (5, 1)), NAMES)
    assert m.roc_auc_ovr_macro is None


def test_shape_errors():
    with pytest.raises(ValueError):
        classification_metrics(np.array([0, 1]), np.zeros((3, 4)), NAMES)
    with pytest.raises(ValueError):
        confusion_matrix(np.array([0, 5]), np.array([0, 1]), 4)


@pytest.mark.parametrize("a,b", [(9, 10), (0, 7), (15, 2), (0, 0), (30, 31)])
def test_mcnemar_matches_scipy(a, b):
    ca = np.r_[np.ones(a, bool), np.zeros(b, bool), np.ones(50, bool)]
    cb = np.r_[np.zeros(a, bool), np.ones(b, bool), np.ones(50, bool)]
    r = mcnemar_exact(ca, cb)
    assert (r.only_a, r.only_b) == (a, b)
    expected = 1.0 if a + b == 0 else binomtest(a, a + b, 0.5).pvalue
    assert r.p_value == pytest.approx(expected, abs=1e-12)
