"""Classification losses used by the trainers.

Re-exports the soft-CE / mixup helpers from ``training_utils`` for
back-compat and adds a focal CE that takes the same signature.

Single source of truth: the trainer always builds a *soft* target tensor
(one-hot for hard labels, MixUp interpolation otherwise, optional label
smoothing on top), then calls ``soft_cross_entropy``. Focal CE is
available for image runs where the rare-class recall is the main concern.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..training_utils import (
    ModelEMA as ModelEMA,
    cosine_schedule_with_warmup as cosine_schedule_with_warmup,
    mixup_batch as mixup_batch,
    soft_cross_entropy as soft_cross_entropy,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    import torch


def focal_cross_entropy(
    logits: "torch.Tensor",
    targets: "torch.Tensor",
    *,
    class_weight: "torch.Tensor | None" = None,
    gamma: float = 1.5,
    reduction: str = "mean",
) -> "torch.Tensor":
    """Focal cross-entropy on hard integer targets.

    ``loss_i = w_y * (1 - p_t)^gamma * CE_i``; up-weights hard /
    mis-classified examples. Critically, ``p_t`` is the true
    softmax-of-logits probability of the target class — *not* the
    weighted CE pushed through ``exp(-)`` — so class weights only
    rescale the loss, they don't re-shape the focal modulation term.
    """
    import torch
    import torch.nn.functional as F

    log_p = F.log_softmax(logits, dim=1)
    ce_unweighted = F.nll_loss(log_p, targets, reduction="none")
    pt = torch.exp(-ce_unweighted)
    per_sample = ((1.0 - pt) ** float(gamma)) * ce_unweighted
    if class_weight is not None:
        per_sample = per_sample * class_weight[targets]
    if reduction == "mean":
        return per_sample.mean()
    if reduction == "sum":
        return per_sample.sum()
    return per_sample


def one_hot_with_smoothing(
    targets: "torch.Tensor",
    n_classes: int,
    *,
    label_smoothing: float = 0.0,
    dtype=None,
    device=None,
) -> "torch.Tensor":
    """Build a soft target tensor for use with ``soft_cross_entropy``.

    ``label_smoothing`` of 0.0 returns plain one-hot; 0.05-0.1 helps the
    model not push probabilities all the way to 1.0 (which also plays
    better with downstream temperature scaling).
    """
    import torch

    n = int(n_classes)
    y = targets.long().view(-1, 1)
    soft = torch.zeros(
        y.size(0),
        n,
        dtype=dtype if dtype is not None else torch.float32,
        device=device if device is not None else targets.device,
    )
    soft.scatter_(1, y, 1.0)
    eps = float(label_smoothing)
    if eps > 0.0:
        soft = (1.0 - eps) * soft + eps / float(n)
    return soft


def class_weights_from_counts(
    counts: list[int],
    *,
    floor: float = 0.35,
) -> list[float]:
    """Smoothed inverse-frequency class weights.

    Standard ``1/n_c`` weighting can crush majority classes; we floor the
    weights so common classes still get meaningful gradient. Floor is
    applied *after* normalisation so the returned minimum is exactly
    ``floor`` regardless of the imbalance ratio.
    """
    import numpy as np

    arr = np.asarray(counts, dtype=np.float64)
    w = 1.0 / np.maximum(arr, 1.0)
    w = w / max(1e-12, np.mean(w))
    w = np.maximum(w, float(floor))
    return [float(x) for x in w]


__all__ = [
    "ModelEMA",
    "class_weights_from_counts",
    "cosine_schedule_with_warmup",
    "focal_cross_entropy",
    "mixup_batch",
    "one_hot_with_smoothing",
    "soft_cross_entropy",
]
