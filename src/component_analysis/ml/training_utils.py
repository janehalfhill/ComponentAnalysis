"""Training-time quality utilities shared by both trainers.

Each helper here is **opt-in** behind a flag in the trainer's signature, so
existing call sites and trained models keep working unchanged. When turned
on, these are the standard small-data quality levers the modern image-
classification literature reaches for first:

  * ``ModelEMA``               exponential moving average of weights
  * ``mixup_batch``            interpolate two batches (Zhang et al. 2018)
  * ``cosine_schedule_with_warmup``  cosine LR decay after a linear warmup
  * ``soft_cross_entropy``     CE loss against arbitrary probability targets

These are intentionally tiny and dependency-light: ``ModelEMA`` is ~40
lines of vanilla PyTorch, ``mixup_batch`` is ~10 lines of vanilla NumPy +
PyTorch, etc. They don't pull in extra third-party packages.
"""

from __future__ import annotations

import math
from copy import deepcopy
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    import torch


class ModelEMA:
    """Exponential moving average of a torch.nn.Module's parameters.

    Stores a *shadow* copy of the model's parameters and buffers (BatchNorm
    running stats, etc.) and updates them after each optimizer step. At
    eval time you swap in the shadow weights — they are typically more
    stable and generalize a fraction of a percent better than the live
    weights, especially in the last few epochs of training. Cost is one
    extra copy of the model in memory and a tiny constant-time update.

    Reference: standard practice in modern ImageNet recipes (e.g. timm).
    """

    def __init__(self, model: "torch.nn.Module", *, decay: float = 0.999) -> None:
        try:
            import torch  # noqa: F401
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("ModelEMA requires torch.") from exc
        self.decay = float(decay)
        self.module = deepcopy(model)
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.module.eval()

    @property
    def model(self) -> "torch.nn.Module":
        return self.module

    def update(self, model: "torch.nn.Module") -> None:
        """Apply ``shadow = decay * shadow + (1 - decay) * live`` to every
        parameter and buffer. Buffers (BatchNorm running mean/var) are
        copied directly so EMA evaluations see consistent statistics.
        """
        import torch

        with torch.no_grad():
            ema_state = self.module.state_dict()
            live_state = model.state_dict()
            for k, ema_v in ema_state.items():
                live_v = live_state[k].detach()
                if ema_v.dtype.is_floating_point:
                    ema_v.mul_(self.decay).add_(live_v.to(ema_v.dtype), alpha=1.0 - self.decay)
                else:
                    ema_v.copy_(live_v)


def cosine_schedule_with_warmup(
    optimizer: "torch.optim.Optimizer",
    *,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.01,
) -> "torch.optim.lr_scheduler.LambdaLR":
    """Linear warmup for ``warmup_steps`` then cosine decay to
    ``min_lr_ratio * base_lr`` over the remaining steps.

    This is the schedule used by basically every modern image classifier
    (timm, HF transformers, MAE) and it consistently outperforms
    ``ReduceLROnPlateau`` when you have enough epochs to actually anneal.
    """
    import torch

    total_steps = max(1, int(total_steps))
    warmup_steps = max(0, int(warmup_steps))
    min_lr_ratio = max(0.0, float(min_lr_ratio))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return float(min_lr_ratio + (1.0 - min_lr_ratio) * cosine)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def mixup_batch(
    x: "torch.Tensor",
    y: "torch.Tensor",
    *,
    alpha: float,
    num_classes: int,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Apply MixUp (Zhang et al. 2018) to a batch.

    Samples ``lam ~ Beta(alpha, alpha)``, builds a permuted copy of the
    batch, and returns ``(x', y'_soft)`` where ``x'`` is the convex
    combination of ``x`` and ``x[perm]`` and ``y'_soft`` is the same
    convex combination of the one-hot labels. The caller should use a
    soft-label loss (``soft_cross_entropy`` below).

    Set ``alpha=0.0`` to disable MixUp (returns inputs unchanged with
    one-hot targets).
    """
    import torch

    n_classes = int(num_classes)
    y_long = y.long().view(-1, 1)
    y_oh = torch.zeros(y_long.size(0), n_classes, dtype=x.dtype, device=x.device)
    y_oh.scatter_(1, y_long, 1.0)

    if alpha <= 0.0:
        return x, y_oh

    lam = float(np.random.beta(float(alpha), float(alpha)))
    perm = torch.randperm(x.size(0), device=x.device)
    x_mix = lam * x + (1.0 - lam) * x[perm]
    y_mix = lam * y_oh + (1.0 - lam) * y_oh[perm]
    return x_mix, y_mix


def soft_cross_entropy(
    logits: "torch.Tensor",
    soft_targets: "torch.Tensor",
    *,
    class_weight: "torch.Tensor | None" = None,
    reduction: str = "mean",
) -> "torch.Tensor":
    """Cross-entropy loss against arbitrary soft probability targets.

    ``soft_targets`` is shape ``(N, C)``, summing to 1 along the class
    axis. When ``class_weight`` is provided, each per-sample loss is
    multiplied by ``sum_c w_c * y_c`` (a soft generalization of
    ``CrossEntropyLoss(weight=class_weight)``).

    Use this whenever you train with MixUp targets, soft labels from
    confidence-weighted annotators, or label smoothing.
    """
    import torch
    import torch.nn.functional as F

    log_p = F.log_softmax(logits, dim=1)
    per_sample = -(soft_targets * log_p).sum(dim=1)
    if class_weight is not None:
        w = (soft_targets * class_weight.view(1, -1)).sum(dim=1)
        per_sample = per_sample * w
    if reduction == "mean":
        return per_sample.mean()
    if reduction == "sum":
        return per_sample.sum()
    return per_sample


__all__ = [
    "ModelEMA",
    "cosine_schedule_with_warmup",
    "mixup_batch",
    "soft_cross_entropy",
]
