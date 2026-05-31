"""Typed configs for training runs.

Replaces 25-argument function signatures with structured, defaultable
dataclasses. The legacy ``train_classifier_from_csv`` / ``train_classifier_from_dataset``
functions still accept their old kwargs and translate to these internally.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class OptimConfig:
    """Optimizer + LR schedule + EMA configuration."""

    optimizer: str = "adamw"  # "adamw" | "adam" | "sgd"
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    momentum: float = 0.9  # only when optimizer="sgd"

    # LR schedule
    lr_schedule: str = "cosine"  # "cosine" | "plateau" | "constant"
    warmup_epochs: int = 3
    min_lr_ratio: float = 0.01
    plateau_factor: float = 0.5
    plateau_patience: int = 3

    # EMA (exponential moving average of weights)
    use_ema: bool = True
    ema_decay: float = 0.999


@dataclass
class LossConfig:
    """Loss function configuration."""

    name: str = "soft_ce"  # "soft_ce" | "focal"
    label_smoothing: float = 0.0
    focal_gamma: float = 1.5
    use_class_weights: bool = True
    class_weight_floor: float = 0.35


@dataclass
class AugmentConfig:
    """Image-only augmentation settings (ignored by the tabular trainer)."""

    use_randaugment: bool = False
    randaugment_num_ops: int = 2
    randaugment_magnitude: int = 9
    mixup_alpha: float = 0.0  # 0 disables MixUp


@dataclass
class CalibrationConfig:
    """Post-training calibration."""

    fit_temperature: bool = True
    fit_per_class_thresholds: bool = True
    default_threshold: float = 0.5
    # Tune per-class thresholds to maximize macro-F1 on the validation set,
    # subject to a per-class minimum confidence floor so we never accept
    # arbitrarily low confidences.
    per_class_threshold_floor: float = 0.30


@dataclass
class TrainingConfig:
    """Top-level training run config."""

    epochs: int = 100
    batch_size: int = 128
    val_ratio: float = 0.2
    seed: int = 42
    early_stop_patience: int = 15
    weighted_sampler: bool = True
    device: str = "auto"  # "auto" | "cpu" | "cuda"
    confidence_threshold: float = 0.65

    optim: OptimConfig = field(default_factory=OptimConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    augment: AugmentConfig = field(default_factory=AugmentConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)


__all__ = [
    "AugmentConfig",
    "CalibrationConfig",
    "LossConfig",
    "OptimConfig",
    "TrainingConfig",
]
