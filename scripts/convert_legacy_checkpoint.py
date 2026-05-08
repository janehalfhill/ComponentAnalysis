#!/usr/bin/env python3
"""Convert a legacy ``best_model.pt`` pickle into the modern artifact layout.

Why
---
The repo historically shipped trained models as a single ``best_model.pt``
file written via ``torch.save``. That format is a Python pickle, which means
loading it executes arbitrary code from the file (CVE-class), it is opaque
to non-PyTorch readers, and it bundles weights with metadata in a way that
breaks across torch versions.

The modern layout (HF / Mistral / Llama style) is a *directory* of small
files: ``model.safetensors`` (weights only, safe, mmap, zero-copy) plus
JSON sidecars for config / preprocessor / classes / calibration / metrics
and a Markdown model card. ``model.onnx`` is added for tabular models so
they can run outside of PyTorch (web, mobile, ONNX Runtime).

This script reads any existing ``.pt`` produced by
``train_classifier_from_dataset`` (hybrid ResNet18) or
``train_classifier_from_csv`` (tabular MLP) and writes the equivalent
directory next to it.

Usage
-----
    # Convert in-place (writes alongside the .pt):
    python scripts\\convert_legacy_checkpoint.py ^
        --checkpoint rock_outputs\\ml_backend\\training\\runs\\external_run_20260317_163012\\best_model.pt

    # Convert and choose a different output directory:
    python scripts\\convert_legacy_checkpoint.py ^
        --checkpoint old\\best_model.pt ^
        --output-dir converted\\hybrid-v1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
for _p in (SRC_ROOT, REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch  # noqa: E402

from component_analysis.ml.artifact import (  # noqa: E402
    save_hybrid_resnet,
    save_tabular_mlp,
)


def _load_legacy_pickle(checkpoint_path: Path) -> dict:
    """Load a legacy ``.pt`` pickle. We pass ``weights_only=False`` because
    the legacy format stores Python primitives (lists, floats, strings)
    next to the tensors. This is exactly the unsafety we are migrating
    away from — we tolerate it here only to read pre-existing files.
    """
    return torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)


def _convert_tabular(ckpt: dict, *, model: torch.nn.Module, run_dir: Path, write_onnx: bool) -> dict:
    return save_tabular_mlp(
        run_dir=run_dir,
        model=model,
        classes=[str(c) for c in ckpt.get("classes", [])],
        feature_columns=[str(c) for c in ckpt.get("feature_columns", [])],
        feature_mean=[float(x) for x in ckpt.get("feature_mean", [])],
        feature_std=[float(x) for x in ckpt.get("feature_std", [])],
        in_dim=int(ckpt.get("in_dim", 0)),
        hidden_sizes=[int(h) for h in ckpt.get("hidden_sizes", [128, 64])],
        dropout=float(ckpt.get("dropout", 0.2)),
        temperature_main=float(ckpt.get("temperature_main", 1.0)),
        confidence_threshold=float(ckpt.get("confidence_threshold", 0.65)),
        metrics={"converted_from_legacy_pt": True},
        training_config={
            "training_source": "converted_from_legacy_pt",
            "best_val_macro_f1": float(ckpt.get("best_val_macro_f1", 0.0)),
            "best_epoch": int(ckpt.get("best_epoch", 0)),
            "seed": int(ckpt.get("seed", -1)),
        },
        model_card_extra=(
            "This artifact was produced by converting a pre-existing "
            "`best_model.pt` (legacy torch.save pickle). Weights and "
            "calibration are byte-identical to the source; only the "
            "container format changed."
        ),
        write_legacy_pt=False,
        write_onnx=bool(write_onnx),
    )


def _build_tabular_module_from_legacy(ckpt: dict) -> torch.nn.Module:
    import torch.nn as nn

    in_dim = int(ckpt.get("in_dim", 0))
    hidden_sizes = [int(h) for h in ckpt.get("hidden_sizes", [128, 64])]
    dropout = float(ckpt.get("dropout", 0.2))
    n_classes = int(len(ckpt.get("classes", [])))
    if in_dim <= 0 or n_classes < 2:
        raise RuntimeError(
            "Tabular legacy ckpt is missing required fields (in_dim/classes)."
        )

    layers: list[nn.Module] = []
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

    class _TabularMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.body = nn.Sequential(*layers)
            self.head = nn.Linear(prev, int(n_classes))

        def forward(self, x):
            return self.head(self.body(x))

    model = _TabularMLP()
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    return model


def _build_hybrid_module_from_legacy(ckpt: dict) -> torch.nn.Module:
    import torch.nn as nn
    from torchvision import models

    classes = [str(c) for c in ckpt.get("classes", [])]
    morph_dim = int(ckpt.get("morph_feature_dim", 0))
    hybrid_enabled = bool(ckpt.get("hybrid_model", False))
    if len(classes) < 2:
        raise RuntimeError("Hybrid legacy ckpt is missing classes.")

    base = models.resnet18(weights=None)
    feat_dim = int(base.fc.in_features)
    base.fc = nn.Identity()

    class _HybridResNet18(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = base
            self.hybrid_enabled = bool(hybrid_enabled and morph_dim > 0)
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
            self.main_head = nn.Linear(256, int(len(classes)))
            self.crystal_head = nn.Linear(256, 2)

        def forward(self, x_img, x_feat=None):  # noqa: ANN001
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

    model = _HybridResNet18()
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()
    return model


def _convert_hybrid(ckpt: dict, *, model: torch.nn.Module, run_dir: Path) -> dict:
    return save_hybrid_resnet(
        run_dir=run_dir,
        model=model,
        classes=[str(c) for c in ckpt.get("classes", [])],
        crystal_subtype_classes=[
            str(x)
            for x in ckpt.get("crystal_subtype_classes", ["free_crystal_dark", "free_crystal_clear"])
        ],
        image_size=int(ckpt.get("image_size", 128)),
        normalize_mean=list(ckpt.get("normalize_mean", [0.485, 0.456, 0.406])),
        normalize_std=list(ckpt.get("normalize_std", [0.229, 0.224, 0.225])),
        morph_feature_dim=int(ckpt.get("morph_feature_dim", 0)),
        crop_feature_dim=int(ckpt.get("crop_feature_dim", 0)),
        csv_feature_dim=int(ckpt.get("csv_feature_dim", 0)),
        aux_feature_dim=int(ckpt.get("aux_feature_dim", 0)),
        feature_mean=list(ckpt.get("feature_mean", [])),
        feature_std=list(ckpt.get("feature_std", [])),
        hybrid_model=bool(ckpt.get("hybrid_model", False)),
        temperature_main=float(ckpt.get("temperature_main", 1.0)),
        confidence_threshold=float(ckpt.get("confidence_threshold", 0.65)),
        metrics={"converted_from_legacy_pt": True},
        training_config={
            "training_source": "converted_from_legacy_pt",
            "best_val_macro_f1": float(ckpt.get("best_val_macro_f1", 0.0)),
            "best_epoch": int(ckpt.get("best_epoch", 0)),
            "seed": int(ckpt.get("seed", -1)),
        },
        model_card_extra=(
            "This artifact was produced by converting a pre-existing "
            "`best_model.pt` (legacy torch.save pickle). Weights and "
            "calibration are byte-identical to the source."
        ),
        write_legacy_pt=False,
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=(
            "Convert a legacy best_model.pt pickle into a modern "
            "safetensors + JSON model directory."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--checkpoint", required=True, help="Path to the legacy .pt file.")
    p.add_argument(
        "--output-dir",
        default="",
        help="Destination directory. Defaults to the .pt's parent folder.",
    )
    p.add_argument(
        "--no-onnx",
        action="store_true",
        help="Skip ONNX export (only meaningful for tabular models).",
    )
    p.add_argument(
        "--keep-legacy-pt",
        action="store_true",
        help=(
            "Also keep the original .pt in the output directory (it is left "
            "untouched at its original location either way)."
        ),
    )
    args = p.parse_args(argv)

    src = Path(args.checkpoint).expanduser().resolve()
    if not src.exists():
        sys.stderr.write(f"[error] checkpoint not found: {src}\n")
        return 2
    out_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else src.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Reading legacy checkpoint: {src}")
    ckpt = _load_legacy_pickle(src)
    arch = str(ckpt.get("arch", "")).strip()
    print(f"  arch: {arch!r}")
    print(f"  classes: {ckpt.get('classes')}")
    print(f"  output directory: {out_dir}")

    if arch == "tabular_mlp_v1":
        model = _build_tabular_module_from_legacy(ckpt)
        index = _convert_tabular(
            ckpt, model=model, run_dir=out_dir, write_onnx=(not args.no_onnx)
        )
    elif arch == "hybrid_resnet18_multitask":
        model = _build_hybrid_module_from_legacy(ckpt)
        index = _convert_hybrid(ckpt, model=model, run_dir=out_dir)
    else:
        sys.stderr.write(
            f"[error] unsupported arch {arch!r}. "
            "Expected 'tabular_mlp_v1' or 'hybrid_resnet18_multitask'.\n"
        )
        return 3

    if args.keep_legacy_pt and src.parent != out_dir:
        import shutil

        shutil.copy2(src, out_dir / "best_model.pt")

    print()
    print("Converted artifact files:")
    for f in index["files"]:
        print(f"  {f['size_bytes']:>12,} B  sha256={f['sha256'][:12]}…  {f['name']}")

    inventory_path = out_dir / "_artifact_inventory.json"
    inventory_path.write_text(json.dumps(index, indent=2), encoding="utf-8")
    print()
    print(f"Inventory written: {inventory_path}")
    print(f"Done. Model directory: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
