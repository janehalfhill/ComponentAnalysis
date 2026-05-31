"""Classification metrics that don't require torch.

Single source of truth — the legacy private helpers
``_build_confusion``, ``_metrics_from_confusion``, ``_ece_brier`` previously
duplicated in ``backend_pipeline.py`` now delegate here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass
class ClassificationReport:
    """All headline metrics for a single (y_true, y_pred) evaluation."""

    accuracy: float
    macro_f1: float
    weighted_f1: float
    balanced_accuracy: float
    per_class: dict[str, dict[str, float | int]]
    confusion_matrix: list[list[int]]

    def as_dict(self) -> dict:
        return {
            "accuracy": float(self.accuracy),
            "macro_f1": float(self.macro_f1),
            "weighted_f1": float(self.weighted_f1),
            "balanced_accuracy": float(self.balanced_accuracy),
            "per_class": self.per_class,
            "confusion_matrix": self.confusion_matrix,
        }


def build_confusion(
    y_true: Iterable[int], y_pred: Iterable[int], n_classes: int
) -> np.ndarray:
    """Build an ``(n_classes, n_classes)`` confusion matrix (int64).

    Out-of-range labels are silently skipped so callers don't need to clean
    up sentinel ``-1`` values themselves.
    """
    cm = np.zeros((int(n_classes), int(n_classes)), dtype=np.int64)
    for yt, yp in zip(y_true, y_pred):
        if 0 <= int(yt) < n_classes and 0 <= int(yp) < n_classes:
            cm[int(yt), int(yp)] += 1
    return cm


def report_from_confusion(
    cm: np.ndarray, class_names: list[str]
) -> ClassificationReport:
    """Compute a full ``ClassificationReport`` from a confusion matrix."""
    n = int(cm.shape[0])
    per_class: dict[str, dict[str, float | int]] = {}
    f1s: list[float] = []
    recalls: list[float] = []
    supports: list[int] = []

    total = int(np.sum(cm))
    correct = int(np.trace(cm))

    for i in range(n):
        tp = int(cm[i, i])
        fp = int(np.sum(cm[:, i]) - tp)
        fn = int(np.sum(cm[i, :]) - tp)
        support = int(np.sum(cm[i, :]))
        precision = float(tp / max(1, tp + fp))
        recall = float(tp / max(1, tp + fn))
        f1 = float(2.0 * precision * recall / max(1e-12, precision + recall))
        f1s.append(f1)
        recalls.append(recall)
        supports.append(support)
        per_class[class_names[i]] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }

    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    weighted_f1 = float(
        np.sum(np.asarray(f1s, dtype=np.float64) * np.asarray(supports, dtype=np.float64))
        / max(1.0, float(np.sum(supports)))
    )
    balanced_acc = float(np.mean(recalls)) if recalls else 0.0
    accuracy = float(correct / max(1, total))

    return ClassificationReport(
        accuracy=accuracy,
        macro_f1=macro_f1,
        weighted_f1=weighted_f1,
        balanced_accuracy=balanced_acc,
        per_class=per_class,
        confusion_matrix=cm.astype(int).tolist(),
    )


def expected_calibration_error(
    y_true: list[int],
    probs: np.ndarray,
    *,
    n_bins: int = 15,
) -> float:
    """Expected Calibration Error (ECE) using the standard top-class binning."""
    if probs.size == 0 or not y_true:
        return 0.0
    y = np.asarray(y_true, dtype=np.int64)
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    correct = (pred == y).astype(np.float64)
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        in_bin = (conf >= lo) & (conf < hi) if b < (n_bins - 1) else (conf >= lo) & (conf <= hi)
        if np.any(in_bin):
            ece += float(np.mean(in_bin) * abs(np.mean(correct[in_bin]) - np.mean(conf[in_bin])))
    return float(ece)


def brier_score(y_true: list[int], probs: np.ndarray, n_classes: int) -> float:
    """Multi-class Brier score (mean squared error vs. one-hot truth)."""
    if probs.size == 0 or not y_true:
        return 0.0
    y = np.asarray(y_true, dtype=np.int64)
    onehot = np.eye(int(n_classes), dtype=np.float64)[y]
    return float(np.mean(np.sum((probs.astype(np.float64) - onehot) ** 2, axis=1)))


def reliability_bins(
    y_true: list[int],
    probs: np.ndarray,
    *,
    n_bins: int = 10,
) -> dict:
    """Return per-bin accuracy + mean confidence + count for plotting reliability diagrams.

    The output dict has keys ``bin_lo``, ``bin_hi``, ``count``, ``mean_conf``,
    ``accuracy`` — each a list of length ``n_bins``.
    """
    out = {
        "bin_lo": [b / n_bins for b in range(n_bins)],
        "bin_hi": [(b + 1) / n_bins for b in range(n_bins)],
        "count": [0] * n_bins,
        "mean_conf": [0.0] * n_bins,
        "accuracy": [0.0] * n_bins,
    }
    if probs.size == 0 or not y_true:
        return out
    y = np.asarray(y_true, dtype=np.int64)
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    correct = (pred == y).astype(np.float64)
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        in_bin = (conf >= lo) & (conf < hi) if b < (n_bins - 1) else (conf >= lo) & (conf <= hi)
        if np.any(in_bin):
            out["count"][b] = int(np.sum(in_bin))
            out["mean_conf"][b] = float(np.mean(conf[in_bin]))
            out["accuracy"][b] = float(np.mean(correct[in_bin]))
    return out


__all__ = [
    "ClassificationReport",
    "brier_score",
    "build_confusion",
    "expected_calibration_error",
    "reliability_bins",
    "report_from_confusion",
]
