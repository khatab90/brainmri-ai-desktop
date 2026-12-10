"""Classification metrics in NumPy (validated against scikit-learn in the test suite).

Conventions match the original evaluation (``evaluate.metric_set``):
- precision/recall/F1 use ``zero_division=0``; such cases are also reported in ``undefined``;
- ROC-AUC is one-vs-rest per class and its unweighted (macro) mean, ``multi_class="ovr"``;
  a class with no positive or no negative samples has an undefined AUC and is excluded from the
  macro mean (reported in ``undefined``); if no class has a defined AUC the macro value is None.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """Rows = true class, columns = predicted class."""
    y_true, y_pred = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred differ in length")
    if len(y_true) and (min(y_true.min(), y_pred.min()) < 0 or max(y_true.max(), y_pred.max()) >= n_classes):
        raise ValueError("class index out of range")
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def roc_curve(y_binary: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """FPR, TPR, thresholds for a binary problem (ties handled like scikit-learn, no point dropping)."""
    y = np.asarray(y_binary, dtype=bool)
    s = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    distinct = np.where(np.diff(s))[0]
    idx = np.r_[distinct, len(s) - 1]
    tps = np.cumsum(y)[idx].astype(np.float64)
    fps = (idx + 1 - tps).astype(np.float64)
    tps, fps = np.r_[0.0, tps], np.r_[0.0, fps]
    thresholds = np.r_[np.inf, s[idx]]
    P, N = tps[-1], fps[-1]
    tpr = tps / P if P > 0 else np.full_like(tps, np.nan)
    fpr = fps / N if N > 0 else np.full_like(fps, np.nan)
    return fpr, tpr, thresholds


def auc(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.trapezoid(y, x))


@dataclass
class ClassificationMetrics:
    n: int
    n_classes: int
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    roc_auc_ovr_macro: float | None
    precision: list[float]
    recall: list[float]
    f1: list[float]
    support: list[int]
    per_class_auc: list[float | None]
    confusion: np.ndarray
    roc: list[tuple[np.ndarray, np.ndarray] | None]
    undefined: list[str] = field(default_factory=list)


def classification_metrics(y_true: np.ndarray, probs: np.ndarray, class_names: list[str]) -> ClassificationMetrics:
    y = np.asarray(y_true, dtype=int)
    P = np.asarray(probs, dtype=np.float64)
    k = len(class_names)
    if P.ndim != 2 or P.shape != (len(y), k):
        raise ValueError(f"probabilities must have shape ({len(y)}, {k}), got {P.shape}")
    if len(y) == 0:
        raise ValueError("no samples")
    pred = P.argmax(axis=1)
    cm = confusion_matrix(y, pred, k)
    tp = np.diag(cm).astype(np.float64)
    col, row = cm.sum(axis=0).astype(np.float64), cm.sum(axis=1).astype(np.float64)
    undefined: list[str] = []
    precision, recall, f1 = [], [], []
    for i, name in enumerate(class_names):
        p = tp[i] / col[i] if col[i] > 0 else 0.0
        r = tp[i] / row[i] if row[i] > 0 else 0.0
        if col[i] == 0:
            undefined.append(f"precision of {name} (never predicted; set to 0)")
        if row[i] == 0:
            undefined.append(f"recall of {name} (no samples of this class; set to 0)")
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        precision.append(float(p))
        recall.append(float(r))
        f1.append(float(f))
    per_auc: list[float | None] = []
    rocs: list[tuple[np.ndarray, np.ndarray] | None] = []
    for i, name in enumerate(class_names):
        yb = y == i
        if yb.all() or not yb.any():
            per_auc.append(None)
            rocs.append(None)
            undefined.append(f"ROC-AUC of {name} (needs both positive and negative samples)")
            continue
        fpr, tpr, _ = roc_curve(yb, P[:, i])
        per_auc.append(auc(fpr, tpr))
        rocs.append((fpr, tpr))
    defined = [a for a in per_auc if a is not None]
    return ClassificationMetrics(
        n=len(y), n_classes=k, accuracy=float((pred == y).mean()),
        macro_precision=float(np.mean(precision)), macro_recall=float(np.mean(recall)),
        macro_f1=float(np.mean(f1)), roc_auc_ovr_macro=float(np.mean(defined)) if defined else None,
        precision=precision, recall=recall, f1=f1, support=[int(v) for v in row],
        per_class_auc=per_auc, confusion=cm, roc=rocs, undefined=undefined)


SIGNIFICANCE_LEVEL = 0.05


@dataclass(frozen=True)
class McNemarResult:
    only_a: int     # samples model A got right and model B got wrong
    only_b: int
    p_value: float  # two-sided exact binomial test on the discordant pairs

    def significant(self, alpha: float = SIGNIFICANCE_LEVEL) -> bool:
        return self.p_value < alpha


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> McNemarResult:
    a, b = np.asarray(correct_a, dtype=bool), np.asarray(correct_b, dtype=bool)
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    n = n01 + n10
    if n == 0:
        return McNemarResult(n01, n10, 1.0)
    k = min(n01, n10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n
    return McNemarResult(n01, n10, float(min(1.0, 2.0 * tail)))
