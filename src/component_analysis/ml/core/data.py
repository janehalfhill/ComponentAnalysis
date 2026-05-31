"""Datasets + image transforms.

Replaces nested ``GrainDataset`` definitions and inline transform pipelines
inside ``backend_pipeline.py``. The transforms are pure functions (no
hidden state) so they can be reused at inference time, including in TTA.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Sequence

import numpy as np


DEFAULT_MEAN = [0.485, 0.456, 0.406]
DEFAULT_STD = [0.229, 0.224, 0.225]


# ---------------------------------------------------------------------------
# Image transforms
# ---------------------------------------------------------------------------


def build_image_transforms(
    *,
    train: bool,
    use_randaugment: bool = False,
    randaugment_num_ops: int = 2,
    randaugment_magnitude: int = 9,
    mean: Sequence[float] = DEFAULT_MEAN,
    std: Sequence[float] = DEFAULT_STD,
) -> Callable[[Any], Any]:
    """Build a torchvision transform pipeline.

    The training pipeline is the same recipe used by the previous
    ``train_classifier_from_dataset`` so existing models trained with that
    function continue to work — the difference is that callers now go
    through one named entry point.
    """
    from torchvision import transforms  # local import: optional dep

    if train:
        steps: list = [
            transforms.Resize((160, 160)),
            transforms.RandomResizedCrop(128, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.25),
        ]
        if use_randaugment:
            steps.append(
                transforms.RandAugment(
                    num_ops=int(randaugment_num_ops),
                    magnitude=int(randaugment_magnitude),
                )
            )
        steps.extend(
            [
                transforms.RandomApply(
                    [
                        transforms.ColorJitter(
                            brightness=0.2,
                            contrast=0.2,
                            saturation=0.15,
                            hue=0.02,
                        )
                    ],
                    p=0.35,
                ),
                transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.12),
                transforms.RandomRotation(degrees=12),
                transforms.ToTensor(),
                transforms.Normalize(mean=list(mean), std=list(std)),
            ]
        )
        return transforms.Compose(steps)

    return transforms.Compose(
        [
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(mean), std=list(std)),
        ]
    )


def open_rgb_image(path: str):
    """Open an image as RGB, gracefully handling palette + transparency.

    The PIL palette-with-transparency warning is squelched because we
    convert to RGB anyway.
    """
    from PIL import Image

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=(
                "Palette images with Transparency expressed in bytes should "
                "be converted to RGBA images"
            ),
            category=UserWarning,
        )
        img = Image.open(path)
        if img.mode == "P" and ("transparency" in getattr(img, "info", {})):
            img = img.convert("RGBA").convert("RGB")
        else:
            img = img.convert("RGB")
        return img


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------


class GrainImageDataset:
    """Image dataset for the hybrid trainer / inference.

    Each item yields ``(image_tensor, morph_tensor, class_idx, crystal_target,
    sample_weight)``. The morph tensor is the **standardised** concatenation
    of crop features + CSV features + categorical features. If a record
    doesn't have a full feature vector (because the dataset is image-only
    or features are missing), a zero vector of the canonical shape is used
    so collation never fails.
    """

    def __init__(
        self,
        rows: Sequence[Any],
        transform: Callable[[Any], Any],
        *,
        morph_dim: int,
        feat_mean: np.ndarray,
        feat_std: np.ndarray,
        use_hybrid: bool,
        full_feat_fn: Callable[[Any], list[float]],
    ) -> None:
        self.rows = list(rows)
        self.transform = transform
        self.morph_dim = int(morph_dim)
        self.feat_mean = feat_mean
        self.feat_std = feat_std
        self.use_hybrid = bool(use_hybrid)
        self._full_feat_fn = full_feat_fn

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        import torch

        row = self.rows[index]
        img = open_rgb_image(row.crop_path)
        x = self.transform(img)
        y = int(row.class_index)
        crystal_t = int(getattr(row, "crystal_target", -1))
        sample_w = float(getattr(row, "sample_weight", 1.0))

        feat_raw = self._full_feat_fn(row)
        if self.use_hybrid and self.morph_dim > 0 and len(feat_raw) == self.morph_dim:
            f = (np.asarray(feat_raw, dtype=np.float32) - self.feat_mean) / self.feat_std
        else:
            f = np.zeros((self.morph_dim,), dtype=np.float32)
        return (
            x,
            torch.from_numpy(f.astype(np.float32)),
            y,
            crystal_t,
            sample_w,
        )


class TabularTensorDataset:
    """Tiny ``Dataset`` over an ``(X, y)`` numpy pair.

    Avoids pulling in the heavier image dependencies for CSV-only training.
    """

    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        import torch

        self.x = torch.as_tensor(np.asarray(x, dtype=np.float32))
        self.y = torch.as_tensor(np.asarray(y, dtype=np.int64))

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, index: int):
        return self.x[index], int(self.y[index].item())


__all__ = [
    "DEFAULT_MEAN",
    "DEFAULT_STD",
    "GrainImageDataset",
    "TabularTensorDataset",
    "build_image_transforms",
    "open_rgb_image",
]
