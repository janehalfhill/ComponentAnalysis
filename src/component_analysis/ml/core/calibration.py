"""Post-training calibration.

Two complementary mechanisms:

1. **Temperature scaling** (Guo et al. 2017): a single scalar T learned by
   minimizing NLL on the validation logits. This is the standard, hyper-
   parameter-free way to fix over-confident softmax outputs.

2. **Per-class threshold tuning**: for each class, we sweep a decision
   threshold that maximises macro-F1 on the validation set, subject to a
   floor so we never accept absurdly low confidences. This replaces the
   ad-hoc ``free crystal rescue`` and hardcoded class-specific bumps that
   used to live inside ``predict_classes_from_checkpoint``.

The output of both is serialised into ``calibration.json`` next to the
weights so inference is self-contained.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .metrics import build_confusion, report_from_confusion

if TYPE_CHECKING:  # pragma: no cover - typing only
    import torch


def fit_temperature(
    logits: np.ndarray,
    targets: list[int],
    *,
    min_t: float = 0.5,
    max_t: float = 5.0,
    max_iter: int = 50,
) -> float:
    """Fit a single temperature T that minimises NLL on the val logits.

    Parameters
    ----------
    logits
        Validation logits, shape ``(N, C)``. Float numpy array.
    targets
        True class indices, length ``N``.
    """
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        return 1.0

    if logits.size == 0 or not targets:
        return 1.0

    logits_t = torch.as_tensor(logits, dtype=torch.float32)
    targets_t = torch.as_tensor(targets, dtype=torch.long)
    temp = torch.nn.Parameter(torch.ones([], dtype=torch.float32))
    opt = torch.optim.LBFGS([temp], lr=0.1, max_iter=int(max_iter))

    def _closure():
        opt.zero_grad()
        t = torch.clamp(temp, min=float(min_t), max=float(max_t))
        loss = F.cross_entropy(logits_t / t, targets_t)
        loss.backward()
        return loss

    try:
        opt.step(_closure)
        return float(torch.clamp(temp.detach(), min=float(min_t), max=float(max_t)).item())
    except Exception:
        return 1.0


def apply_temperature(
    logits: np.ndarray,
    temperature: float,
    *,
    min_t: float = 0.5,
    max_t: float = 5.0,
) -> np.ndarray:
    """Apply temperature scaling and return calibrated probabilities."""
    t = float(np.clip(float(temperature), min_t, max_t))
    z = (logits.astype(np.float64) / t)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return (e / np.sum(e, axis=1, keepdims=True)).astype(np.float32)


def fit_per_class_thresholds(
    probs: np.ndarray,
    targets: list[int],
    class_names: list[str],
    *,
    floor: float = 0.30,
    grid: int = 41,
    review_class_index: int = 0,
) -> dict[str, float]:
    """Greedy per-class threshold tuning on the validation set.

    For each class ``c``, we sweep a threshold in ``[floor, 0.95]`` and pick
    the value that maximises macro-F1 *holding the other classes' thresholds
    at their best-so-far value*. We make a few coordinate-descent passes so
    each threshold sees the others.

    Particles whose top class fails its own threshold are routed to the
    "needs review" / unlabeled bucket (class index ``review_class_index``,
    which is class 0 ``unlabeled`` in this codebase).

    Returns a dict mapping ``class_name -> threshold`` (floats).
    """
    n_classes = int(probs.shape[1])
    if probs.size == 0 or not targets or n_classes == 0:
        return {name: float(floor) for name in class_names}

    y = np.asarray(targets, dtype=np.int64)
    pred_top = np.argmax(probs, axis=1)
    conf_top = np.max(probs, axis=1)

    thresholds = np.full(n_classes, float(floor), dtype=np.float64)

    def _score(thr: np.ndarray) -> float:
        # If the top class fails its threshold, the prediction goes to the
        # "review" class. This is the same routing that real inference will
        # use, so we pick thresholds that actually maximise downstream F1.
        cls_thr = thr[pred_top]
        accepted = conf_top >= cls_thr
        y_pred = np.where(accepted, pred_top, int(review_class_index)).astype(int)
        cm = build_confusion(y_true=y.tolist(), y_pred=y_pred.tolist(), n_classes=n_classes)
        return report_from_confusion(cm, class_names).macro_f1

    grid_values = np.linspace(float(floor), 0.95, int(grid))
    # Two coordinate-descent sweeps usually suffice on 4 classes.
    for _ in range(2):
        for c in range(n_classes):
            best_f1 = -1.0
            best_thr = thresholds[c]
            for v in grid_values:
                thresholds[c] = float(v)
                f1 = _score(thresholds)
                if f1 > best_f1:
                    best_f1 = f1
                    best_thr = float(v)
            thresholds[c] = best_thr

    return {class_names[i]: float(thresholds[i]) for i in range(n_classes)}


__all__ = [
    "apply_temperature",
    "fit_per_class_thresholds",
    "fit_temperature",
]
