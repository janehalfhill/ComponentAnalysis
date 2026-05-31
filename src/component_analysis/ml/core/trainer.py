"""Unified training loop for tabular and image models.

Replaces the two ~700-line procedural loops inside ``backend_pipeline.py``
with one small, task-agnostic :class:`Trainer`. The trainer doesn't know
whether it's training a TabularMLP or a HybridResNet18 — it just calls
the step adapter the caller provides.

Design:

* :class:`StepAdapter` describes how to compute a loss for a batch, how
  to evaluate a batch (logits + truth) and what additional metrics to log.
* :class:`Trainer.fit` runs the loop with EMA, cosine/plateau schedules,
  early stopping, and best-checkpoint tracking.
* The trainer never touches the filesystem — saving artifacts is the
  caller's responsibility (so the same trainer is used by k-fold CV,
  ensembles, and one-shot training).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from .config import OptimConfig, TrainingConfig
from .losses import ModelEMA, cosine_schedule_with_warmup

if TYPE_CHECKING:  # pragma: no cover - typing only
    import torch
    from torch.utils.data import DataLoader


# ---------------------------------------------------------------------------
# Step adapter (task-specific glue)
# ---------------------------------------------------------------------------


@dataclass
class StepAdapter:
    """Glue between the trainer and a specific task.

    The adapter is just three callables:

    * ``train_step(model, batch, device) -> torch.Tensor`` (scalar loss)
    * ``eval_step(model, batch, device) -> (logits[N,C], y_true[N])``
    * ``infer_step(model, batch, device) -> logits[N,C]`` (used by
      ``Trainer.predict_logits``; defaults to extracting from ``eval_step``).
    """

    train_step: Callable[[Any, Any, "torch.device"], "torch.Tensor"]
    eval_step: Callable[
        [Any, Any, "torch.device"], "tuple[torch.Tensor, torch.Tensor]"
    ]
    infer_step: Callable[[Any, Any, "torch.device"], "torch.Tensor"] | None = None

    def infer(self, model: Any, batch: Any, device: "torch.device") -> "torch.Tensor":
        if self.infer_step is not None:
            return self.infer_step(model, batch, device)
        logits, _ = self.eval_step(model, batch, device)
        return logits


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


@dataclass
class TrainerOutput:
    """What the trainer returns at the end of ``fit``."""

    best_state_dict: dict
    last_state_dict: dict
    history: list[dict]
    best_epoch: int
    best_val_loss: float
    val_logits: np.ndarray | None  # logits from best epoch (eval set)
    val_targets: list[int]
    duration_s: float


class Trainer:
    """Single training loop for tabular and image classifiers."""

    def __init__(self, cfg: TrainingConfig) -> None:
        self.cfg = cfg

    # ------------------------------------------------------------------
    # Optimizer / scheduler / EMA construction
    # ------------------------------------------------------------------

    @staticmethod
    def _build_optimizer(model: Any, optim_cfg: OptimConfig):
        import torch

        params = [p for p in model.parameters() if p.requires_grad]
        name = optim_cfg.optimizer.lower()
        if name == "adam":
            return torch.optim.Adam(
                params, lr=optim_cfg.learning_rate, weight_decay=optim_cfg.weight_decay
            )
        if name == "sgd":
            return torch.optim.SGD(
                params,
                lr=optim_cfg.learning_rate,
                momentum=optim_cfg.momentum,
                weight_decay=optim_cfg.weight_decay,
                nesterov=True,
            )
        return torch.optim.AdamW(
            params, lr=optim_cfg.learning_rate, weight_decay=optim_cfg.weight_decay
        )

    @staticmethod
    def _build_scheduler(
        optimizer: Any,
        optim_cfg: OptimConfig,
        *,
        total_epochs: int,
        steps_per_epoch: int,
    ):
        """Build an LR scheduler.

        ``cosine`` is the per-step warmup+cosine schedule (the standard
        modern recipe). ``plateau`` is per-epoch and stepped on val loss.
        Returns ``(scheduler, step_per_batch: bool)`` so the trainer
        knows when to call ``.step()``.
        """
        import torch

        kind = optim_cfg.lr_schedule.lower()
        if kind == "cosine":
            steps_per_epoch = max(1, int(steps_per_epoch))
            sch = cosine_schedule_with_warmup(
                optimizer,
                total_steps=steps_per_epoch * int(total_epochs),
                warmup_steps=steps_per_epoch * int(optim_cfg.warmup_epochs),
                min_lr_ratio=float(optim_cfg.min_lr_ratio),
            )
            return sch, True
        if kind == "plateau":
            sch = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=float(optim_cfg.plateau_factor),
                patience=int(optim_cfg.plateau_patience),
                threshold=1e-3,
            )
            return sch, False
        return None, False  # constant LR

    @staticmethod
    def _resolve_device(spec: str):
        import torch

        s = (spec or "auto").lower()
        if s == "cpu":
            return torch.device("cpu")
        if s == "cuda":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(
        self,
        model: Any,
        *,
        train_loader: "DataLoader",
        val_loader: "DataLoader | None",
        adapter: StepAdapter,
        on_epoch: Callable[[dict], None] | None = None,
    ) -> TrainerOutput:
        """Train ``model`` for ``cfg.epochs`` epochs.

        ``on_epoch`` is invoked after every epoch with a metrics dict; it
        is the only hook the high-level entry points need to log per-epoch
        progress to the registry.
        """
        import copy

        import torch

        device = self._resolve_device(self.cfg.device)
        model.to(device)

        optimizer = self._build_optimizer(model, self.cfg.optim)
        steps_per_epoch = max(1, len(train_loader))
        scheduler, step_per_batch = self._build_scheduler(
            optimizer,
            self.cfg.optim,
            total_epochs=self.cfg.epochs,
            steps_per_epoch=steps_per_epoch,
        )
        ema = (
            ModelEMA(model, decay=float(self.cfg.optim.ema_decay))
            if self.cfg.optim.use_ema
            else None
        )

        best_val_loss = math.inf
        best_state_dict: dict[str, Any] = {
            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
        }
        best_epoch = 0
        best_val_logits: np.ndarray | None = None
        best_val_targets: list[int] = []
        epochs_no_improve = 0

        history: list[dict] = []
        t0 = time.time()

        for epoch in range(int(self.cfg.epochs)):
            model.train()
            running_loss = 0.0
            running_n = 0
            for batch in train_loader:
                optimizer.zero_grad()
                loss = adapter.train_step(model, batch, device)
                loss.backward()
                optimizer.step()
                if step_per_batch and scheduler is not None:
                    try:
                        scheduler.step()
                    except Exception:
                        pass
                if ema is not None:
                    ema.update(model)
                bsz = self._batch_size(batch)
                running_loss += float(loss.item()) * float(bsz)
                running_n += int(bsz)

            train_loss = float(running_loss / max(1, running_n))

            val_loss: float | None = None
            val_logits: np.ndarray | None = None
            val_targets: list[int] = []
            if val_loader is not None and len(val_loader.dataset) > 0:
                val_loss, val_logits, val_targets = self._evaluate(
                    model if ema is None else ema.model,
                    val_loader,
                    adapter,
                    device,
                )

                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    try:
                        scheduler.step(val_loss)
                    except Exception:
                        pass

                if val_loss is not None and val_loss < best_val_loss - 1e-6:
                    best_val_loss = float(val_loss)
                    eval_model = model if ema is None else ema.model
                    best_state_dict = {
                        k: v.detach().cpu().clone()
                        for k, v in eval_model.state_dict().items()
                    }
                    best_epoch = int(epoch)
                    best_val_logits = val_logits
                    best_val_targets = list(val_targets)
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1
            else:
                # No val loader: track training loss for "best".
                if train_loss < best_val_loss - 1e-6:
                    best_val_loss = float(train_loss)
                    best_state_dict = {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    }
                    best_epoch = int(epoch)
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1

            entry = {
                "epoch": int(epoch),
                "train_loss": float(train_loss),
                "val_loss": float(val_loss) if val_loss is not None else None,
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
            history.append(entry)
            if on_epoch is not None:
                on_epoch(entry)

            if (
                self.cfg.early_stop_patience > 0
                and epochs_no_improve >= self.cfg.early_stop_patience
            ):
                break

        last_state_dict = {
            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
        }

        return TrainerOutput(
            best_state_dict=best_state_dict,
            last_state_dict=last_state_dict,
            history=history,
            best_epoch=best_epoch,
            best_val_loss=float(best_val_loss),
            val_logits=best_val_logits,
            val_targets=best_val_targets,
            duration_s=float(time.time() - t0),
        )

    # ------------------------------------------------------------------
    # Eval helpers
    # ------------------------------------------------------------------

    def _evaluate(
        self,
        model: Any,
        loader: "DataLoader",
        adapter: StepAdapter,
        device: "torch.device",
    ) -> tuple[float, np.ndarray, list[int]]:
        import torch
        import torch.nn.functional as F

        model.eval()
        total_loss = 0.0
        total_n = 0
        all_logits: list[np.ndarray] = []
        all_targets: list[int] = []
        with torch.no_grad():
            for batch in loader:
                logits, y = adapter.eval_step(model, batch, device)
                # Use plain CE on hard labels for the val_loss number — that
                # is what matters for early stopping. The per-task soft loss
                # can drift from this, but plain CE is the most interpretable.
                ce = F.cross_entropy(logits, y, reduction="sum")
                total_loss += float(ce.item())
                total_n += int(y.shape[0])
                all_logits.append(logits.detach().cpu().numpy().astype(np.float32))
                all_targets.extend([int(v) for v in y.detach().cpu().tolist()])

        logits_arr = (
            np.concatenate(all_logits, axis=0)
            if all_logits
            else np.zeros((0, 0), dtype=np.float32)
        )
        return total_loss / max(1, total_n), logits_arr, all_targets

    # ------------------------------------------------------------------
    # Inference (used by predictor for batched eval / TTA)
    # ------------------------------------------------------------------

    def predict_logits(
        self,
        model: Any,
        loader: "DataLoader",
        adapter: StepAdapter,
        device: "torch.device" | None = None,
    ) -> np.ndarray:
        import torch

        if device is None:
            device = self._resolve_device(self.cfg.device)
        model.to(device).eval()
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for batch in loader:
                logits = adapter.infer(model, batch, device)
                chunks.append(logits.detach().cpu().numpy().astype(np.float32))
        if not chunks:
            return np.zeros((0, 0), dtype=np.float32)
        return np.concatenate(chunks, axis=0)

    @staticmethod
    def _batch_size(batch: Any) -> int:
        try:
            if isinstance(batch, (list, tuple)) and len(batch) > 0:
                first = batch[0]
                if hasattr(first, "shape"):
                    return int(first.shape[0])
                return int(len(first))
        except Exception:
            pass
        return 1


__all__ = ["StepAdapter", "Trainer", "TrainerOutput"]
