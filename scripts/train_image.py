#!/usr/bin/env python3
"""Train the hybrid image+morphology volcanic-ash classifier from disk.

This is the CLI for the **image-based** training path. Unlike
``train_from_csv.py`` (which only needs ``Particle_features.csv``), this
script needs a dataset of labeled particle crops on disk — typically the
output of ``build_ml_dataset_from_volcash_metadata`` plus the actual
particle PNGs from VolcAshDB.

Usage (from the repo root, with the project venv activated)::

    python scripts\\train_image.py --dataset-root .\\rock_outputs\\ml_backend\\dataset
    python scripts\\train_image.py --epochs 80 --batch-size 64 --device cuda
    python scripts\\train_image.py --use-randaugment --mixup-alpha 0.2 --label-smoothing 0.05

Outputs land in ``rock_outputs/ml_backend/training/runs/image_run_<timestamp>/``
and include the modern artifact (``model.safetensors`` + JSON sidecars),
the legacy ``best_model.pt`` for back-compat, and a ``metrics.json`` with
per-class thresholds tuned on validation.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
for _p in (SRC_ROOT, REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from component_analysis.ml.backend_pipeline import (  # noqa: E402
    train_classifier_from_dataset,
)


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Train the hybrid ResNet18 + morphology volcanic-ash classifier "
            "from a labeled dataset directory."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--dataset-root",
        default=str(REPO_ROOT / "rock_outputs" / "ml_backend" / "dataset"),
        help="Root directory containing labeled particle crops + manifest.",
    )
    p.add_argument(
        "--run-dir",
        default="",
        help=(
            "Where to save the run. Defaults to "
            "rock_outputs/ml_backend/training/runs/image_run_<timestamp>/."
        ),
    )

    # Core training
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--early-stop-patience", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )
    p.add_argument(
        "--no-weighted-sampler",
        action="store_true",
        help="Disable class-balanced WeightedRandomSampler.",
    )
    p.add_argument("--confidence-threshold", type=float, default=0.65)

    # EMA + LR schedule
    p.add_argument(
        "--no-ema",
        action="store_true",
        help="Disable EMA (exponential moving average) of weights. Default: on.",
    )
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument(
        "--lr-schedule",
        choices=["cosine", "plateau"],
        default="cosine",
        help="Cosine warmup+decay (modern, recommended) or plateau.",
    )
    p.add_argument("--warmup-epochs", type=int, default=3)
    p.add_argument("--cosine-min-lr-ratio", type=float, default=0.01)

    # Augmentation + regularisation
    p.add_argument(
        "--use-randaugment",
        action="store_true",
        help="Enable RandAugment training augmentation.",
    )
    p.add_argument("--randaugment-num-ops", type=int, default=2)
    p.add_argument("--randaugment-magnitude", type=int, default=9)
    p.add_argument(
        "--mixup-alpha",
        type=float,
        default=0.0,
        help="MixUp alpha. 0 disables. 0.1-0.4 are typical values for image runs.",
    )
    p.add_argument(
        "--label-smoothing",
        type=float,
        default=0.05,
        help="Label smoothing magnitude. 0 disables.",
    )

    # Phi-bin slicing (legacy VolcAsh detail)
    p.add_argument(
        "--per-phi-bin",
        action="store_true",
        help="Train one model per phi-bin (legacy VolcAsh-only feature).",
    )
    p.add_argument(
        "--phi-bin",
        default=None,
        help="If set, only train on the specified phi-bin.",
    )

    p.add_argument(
        "--quiet",
        action="store_true",
        help="Print only the final summary, not per-epoch progress.",
    )
    return p


def _print_progress(pct: int, msg: str) -> None:
    sys.stdout.write(f"[{pct:>3d}%] {msg}\n")
    sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)

    dataset_root = Path(args.dataset_root).expanduser().resolve()
    if not dataset_root.exists():
        sys.stderr.write(f"[error] dataset root not found: {dataset_root}\n")
        return 2

    if args.run_dir:
        run_dir = Path(args.run_dir).expanduser().resolve()
    else:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        run_dir = (
            REPO_ROOT
            / "rock_outputs"
            / "ml_backend"
            / "training"
            / "runs"
            / f"image_run_{stamp}"
        )

    progress_cb = None if args.quiet else _print_progress
    registry_path = REPO_ROOT / "rock_outputs" / "ml_backend" / "training" / "registry.jsonl"

    print(f"Dataset:    {dataset_root}")
    print(f"Run dir:    {run_dir}")
    print(f"Epochs:     {args.epochs} | Batch size: {args.batch_size} | LR: {args.learning_rate}")
    print(f"Schedule:   {args.lr_schedule} (warmup={args.warmup_epochs})")
    print(
        f"Augment:    randaugment={args.use_randaugment} mixup={args.mixup_alpha} "
        f"label_smoothing={args.label_smoothing}"
    )
    print(f"EMA:        {'on' if not args.no_ema else 'off'} (decay={args.ema_decay})")

    metrics = train_classifier_from_dataset(
        dataset_images_root=dataset_root,
        run_dir=run_dir,
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        learning_rate=float(args.learning_rate),
        use_gpu=(str(args.device) != "cpu"),
        progress_cb=progress_cb,
        seed=int(args.seed),
        val_ratio=float(args.val_ratio),
        weighted_sampler=(not args.no_weighted_sampler),
        warmup_epochs=int(args.warmup_epochs),
        early_stop_patience=int(args.early_stop_patience),
        confidence_threshold=float(args.confidence_threshold),
        registry_path=registry_path,
        train_per_phi_bin=bool(args.per_phi_bin),
        phi_bin_filter=str(args.phi_bin) if args.phi_bin else None,
        device=str(args.device),
        use_ema=(not args.no_ema),
        ema_decay=float(args.ema_decay),
        lr_schedule=str(args.lr_schedule),
        cosine_min_lr_ratio=float(args.cosine_min_lr_ratio),
        mixup_alpha=float(args.mixup_alpha),
        use_randaugment=bool(args.use_randaugment),
        randaugment_num_ops=int(args.randaugment_num_ops),
        randaugment_magnitude=int(args.randaugment_magnitude),
        label_smoothing=float(args.label_smoothing),
    )

    if "per_phi_bin" in metrics:
        print()
        print("Per-phi-bin training summary:")
        for pb, m in metrics["per_phi_bin"].items():
            try:
                print(
                    f"  {pb:>10s}  best macro-F1={float(m['best_val_macro_f1']):.4f} "
                    f"epoch={int(m['best_epoch'])}/{int(m['epochs_ran'])}"
                )
            except (KeyError, TypeError):
                print(f"  {pb}  (no metrics)")
        return 0

    print()
    print("=" * 64)
    print(" Training summary")
    print("=" * 64)
    print(f"  best epoch         : {metrics['best_epoch']}/{metrics['epochs_ran']}")
    print(f"  best val macro_f1  : {metrics['best_val_macro_f1']:.4f}")
    fv = metrics.get("final_val_metrics", {}) or {}
    if fv:
        print(f"  val accuracy       : {float(fv.get('accuracy', 0.0)):.4f}")
        print(f"  weighted_f1 (val)  : {float(fv.get('weighted_f1', 0.0)):.4f}")
        print(f"  balanced_acc (val) : {float(fv.get('balanced_accuracy', 0.0)):.4f}")
    print(f"  temperature        : {metrics['temperature_main']:.3f}")
    cal = metrics.get("calibration", {})
    print(
        f"  ECE  before/after  : {cal.get('ece_before', 0.0):.4f} -> "
        f"{cal.get('ece_after', 0.0):.4f}"
    )
    pct = cal.get("per_class_thresholds", {})
    if pct:
        thr_str = ", ".join(f"{k}={float(v):.2f}" for k, v in pct.items())
        print(f"  per-class thresholds : {thr_str}")
    print(f"  classes            : {', '.join(metrics['classes'])}")
    print(f"  train / val rows   : {metrics['num_samples_train']} / {metrics['num_samples_val']}")
    print(f"  checkpoint         : {metrics['checkpoint']}")

    latest_path = REPO_ROOT / "rock_outputs" / "ml_backend" / "training" / "latest_run.json"
    try:
        latest_payload = {
            "training_source": "image_plus_morph",
            "ml_root": str(REPO_ROOT / "rock_outputs" / "ml_backend"),
            "run_dir": str(run_dir),
            "metrics": metrics,
            "timestamp": time.strftime("%Y%m%d_%H%M%S"),
        }
        latest_path.parent.mkdir(parents=True, exist_ok=True)
        latest_path.write_text(json.dumps(latest_payload, indent=2), encoding="utf-8")
        print(f"  latest_run pointer : {latest_path}")
    except OSError as exc:
        print(f"  (warning) failed to update latest_run.json: {exc}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
