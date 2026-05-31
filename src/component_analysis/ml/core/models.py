"""Model architectures.

These ``nn.Module`` classes are the single source of truth for both
training and loading. Their ``state_dict`` keys match the layout that
``artifact.py`` currently writes to safetensors — that is intentional:
existing checkpoints continue to load against ``strict=True``.

Two architectures live here:

* :class:`TabularMLP` — pure tabular features (``Particle_features.csv``).
* :class:`HybridResNet18` — image branch (ResNet18 backbone) optionally
  fused with a tabular morphology branch, with two heads (main class +
  crystal type). Used for the in-app rock visualizer.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only
    import torch


def _import_torch():
    try:
        import torch
        import torch.nn as nn
        from torchvision import models as tvm
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "PyTorch + torchvision are required to instantiate models."
        ) from exc
    return torch, nn, tvm


# ---------------------------------------------------------------------------
# Tabular MLP
# ---------------------------------------------------------------------------


def build_tabular_mlp(
    *,
    in_dim: int,
    hidden_sizes: list[int],
    dropout: float,
    num_classes: int,
):
    """Construct a fresh :class:`TabularMLP` with the given shape.

    Returns a plain ``nn.Module`` whose ``state_dict`` keys are
    ``body.<idx>.{weight,bias,...}`` and ``head.{weight,bias}`` so the
    existing safetensors files continue to load against ``strict=True``.
    """
    _torch, nn, _ = _import_torch()

    layers: list = []
    prev = int(in_dim)
    for h in hidden_sizes:
        layers.extend(
            [
                nn.Linear(prev, int(h)),
                nn.BatchNorm1d(int(h)),
                nn.ReLU(inplace=True),
                nn.Dropout(float(dropout)),
            ]
        )
        prev = int(h)

    class TabularMLP(nn.Module):
        """Flat MLP for tabular features."""

        def __init__(self) -> None:
            super().__init__()
            self.body = nn.Sequential(*layers)
            self.head = nn.Linear(prev, int(num_classes))

        def forward(self, x):  # noqa: ANN001 - tensor in/out
            return self.head(self.body(x))

    return TabularMLP()


# ---------------------------------------------------------------------------
# Hybrid ResNet18 + morphology branch
# ---------------------------------------------------------------------------


def build_hybrid_resnet18(
    *,
    num_classes: int,
    morph_dim: int,
    hybrid_enabled: bool,
    pretrained: bool = False,
):
    """Construct the hybrid ResNet18 multitask model.

    ``state_dict`` layout (matches ``artifact.py``)::

        backbone.<resnet18 keys with fc=Identity>
        morph_branch.0.{weight,bias}    # only if hybrid_enabled
        morph_branch.3.{weight,bias}    # only if hybrid_enabled
        fusion.0.{weight,bias}
        main_head.{weight,bias}
        crystal_head.{weight,bias}
    """
    torch, nn, tvm = _import_torch()

    weights = tvm.ResNet18_Weights.DEFAULT if pretrained else None
    base = tvm.resnet18(weights=weights)
    feat_dim = int(base.fc.in_features)
    base.fc = nn.Identity()

    class HybridResNet18(nn.Module):
        """ResNet18 image branch + optional tabular morphology branch."""

        def __init__(self) -> None:
            super().__init__()
            self.backbone = base
            self.hybrid_enabled = bool(hybrid_enabled and int(morph_dim) > 0)
            self.morph_feature_dim = int(morph_dim if self.hybrid_enabled else 0)
            if self.hybrid_enabled:
                self.morph_branch = nn.Sequential(
                    nn.Linear(self.morph_feature_dim, 128),
                    nn.ReLU(inplace=True),
                    nn.Dropout(0.25),
                    nn.Linear(128, 64),
                    nn.ReLU(inplace=True),
                )
                head_in = feat_dim + 64
            else:
                self.morph_branch = None
                head_in = feat_dim
            self.fusion = nn.Sequential(
                nn.Linear(head_in, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.25),
            )
            self.main_head = nn.Linear(256, int(num_classes))
            self.crystal_head = nn.Linear(256, 2)

        def forward(self, x_img, x_feat=None):  # noqa: ANN001 - tensor in/out
            img_feat = self.backbone(x_img)
            if self.hybrid_enabled:
                if x_feat is None:
                    x_feat = torch.zeros(
                        (x_img.shape[0], self.morph_feature_dim),
                        dtype=img_feat.dtype,
                        device=img_feat.device,
                    )
                morph = self.morph_branch(x_feat)
                z = torch.cat([img_feat, morph], dim=1)
            else:
                z = img_feat
            fused = self.fusion(z)
            return self.main_head(fused), self.crystal_head(fused)

    return HybridResNet18()


__all__ = ["build_hybrid_resnet18", "build_tabular_mlp"]
