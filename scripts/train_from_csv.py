#!/usr/bin/env python3
"""Train the volcanic-ash particle classifier from the in-repo CSV alone.

This is the **self-contained** training entrypoint: it does *not* require the
~6,000 particle PNGs that the image+CSV training path needs. Everything it
reads lives in the repository itself (``Particle_features.csv``), so a fresh
``git clone`` can reproduce a working tabular model end-to-end.

Usage (from the repo root, with the project venv activated):

    python scripts\\train_from_csv.py
    python scripts\\train_from_csv.py --epochs 80 --batch-size 256
    python scripts\\train_from_csv.py --csv .\\Particle_features.csv ^
        --run-dir .\\rock_outputs\\ml_backend\\training\\runs\\csv_run_my_experiment

Outputs land in
``rock_outputs/ml_backend/training/runs/csv_run_<timestamp>/``:

* ``best_model.pt``        - the trained checkpoint (PyTorch tabular MLP)
* ``metrics.json``         - per-epoch history, calibration, confusion matrix
* ``split_manifest.json``  - which sample_codes went to train vs. val

A pointer to the run is also written to
``rock_outputs/ml_backend/training/latest_run.json`` so the rest of the app
auto-discovers it.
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
    train_classifier_from_csv,
)


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Train a tabular volcanic-ash particle classifier from "
            "Particle_features.csv (no images required)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--csv",
        default=str(REPO_ROOT / "Particle_features.csv"),
        help="Path to the VolcAsh-style metadata CSV.",
    )
    p.add_argument(
        "--run-dir",
        default="",
        help=(
            "Where to save the run. Defaults to "
            "rock_outputs/ml_backend/training/runs/csv_run_<timestamp>/."
        ),
    )
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument(
        "--hidden",
        default="128,64",
        help="Comma-separated MLP hidden sizes, e.g. 256,128 or 128.",
    )
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--early-stop-patience", type=int, default=15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help=(
            "Compute device. 'auto' picks CUDA if available, else CPU. "
            "'cuda' fails if no GPU is present."
        ),
    )
    p.add_argument(
        "--cpu",
        action="store_true",
        help="DEPRECATED. Same as --device cpu. Kept for back-compat.",
    )
    p.add_argument(
        "--no-weighted-sampler",
        action="store_true",
        help="Disable weighted sampling (use plain shuffle instead).",
    )
    p.add_argument(
        "--keep-mixed",
        action="store_true",
        help=(
            "Do not exclude particles with mixed labels. By default rows whose "
            "dominant class score is below --min-confidence are skipped."
        ),
    )
    p.add_argument(
        "--no-soft-labels",
        action="store_true",
        help=(
            "Disable soft-label training (the default behavior keeps mixed "
            "rows as soft 4-class targets). Adding this flag drops them, "
            "matching the old single-label-per-row behavior."
        ),
    )
    p.add_argument("--min-confidence", type=float, default=0.75)
    p.add_argument("--confidence-threshold", type=float, default=0.65)
    p.add_argument(
        "--label-smoothing",
        type=float,
        default=0.0,
        help="Apply label smoothing of this magnitude (e.g. 0.05) to one-hot rows.",
    )
    p.add_argument(
        "--no-onnx",
        action="store_true",
        help="Skip the ONNX export of the tabular model.",
    )
    p.add_argument(
        "--no-ema",
        action="store_true",
        help="Disable EMA (exponential moving average of weights). Default: on.",
    )
    p.add_argument(
        "--ema-decay",
        type=float,
        default=0.999,
        help="EMA decay rate. Higher = slower-moving shadow weights.",
    )
    p.add_argument(
        "--lr-schedule",
        choices=["cosine", "plateau"],
        default="cosine",
        help=(
            "LR schedule. 'cosine' uses linear warmup + cosine decay (modern "
            "default, recommended). 'plateau' uses ReduceLROnPlateau (legacy)."
        ),
    )
    p.add_argument(
        "--warmup-epochs",
        type=int,
        default=3,
        help="Linear warmup duration when --lr-schedule=cosine.",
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

    csv_path = Path(args.csv).expanduser().resolve()
    if not csv_path.exists():
        sys.stderr.write(f"[error] CSV not found: {csv_path}\n")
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
            / f"csv_run_{stamp}"
        )

    try:
        hidden_sizes = tuple(int(h.strip()) for h in str(args.hidden).split(",") if h.strip())
        if not hidden_sizes:
            raise ValueError
    except ValueError:
        sys.stderr.write(f"[error] --hidden must be comma-separated ints, got {args.hidden!r}\n")
        return 2

    progress_cb = None if args.quiet else _print_progress
    registry_path = REPO_ROOT / "rock_outputs" / "ml_backend" / "training" / "registry.jsonl"

    print(f"CSV:        {csv_path}")
    print(f"Run dir:    {run_dir}")
    print(f"Hidden:     {hidden_sizes} | Dropout: {args.dropout}")
    print(f"Epochs:     {args.epochs} | Batch size: {args.batch_size} | LR: {args.learning_rate}")
    print(f"Val ratio:  {args.val_ratio} | Early-stop patience: {args.early_stop_patience}")
    print(
        f"Mixed-sample filter: "
        f"{'disabled' if args.keep_mixed else f'min_confidence={args.min_confidence}'}"
    )

    device_arg = "cpu" if args.cpu else str(args.device)
    metrics = train_classifier_from_csv(
        metadata_csv=csv_path,
        run_dir=run_dir,
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        learning_rate=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
        hidden_sizes=hidden_sizes,
        dropout=float(args.dropout),
        val_ratio=float(args.val_ratio),
        early_stop_patience=int(args.early_stop_patience),
        seed=int(args.seed),
        use_gpu=(device_arg != "cpu"),
        device=device_arg,
        weighted_sampler=(not args.no_weighted_sampler),
        confidence_threshold=float(args.confidence_threshold),
        exclude_mixed_samples=(not args.keep_mixed),
        min_confidence_for_hard_label=float(args.min_confidence),
        keep_mixed_as_soft_labels=(not args.no_soft_labels),
        progress_cb=progress_cb,
        registry_path=registry_path,
        write_onnx=(not args.no_onnx),
        use_ema=(not args.no_ema),
        ema_decay=float(args.ema_decay),
        lr_schedule=str(args.lr_schedule),
        warmup_epochs=int(args.warmup_epochs),
        label_smoothing=float(args.label_smoothing),
    )

    print()
    print("=" * 64)
    print(" Training summary")
    print("=" * 64)
    print(f"  best epoch         : {metrics['best_epoch']}/{metrics['epochs_ran']}")
    print(f"  best val macro_f1  : {metrics['best_val_macro_f1']:.4f}")
    print(f"  val accuracy       : {metrics['final_val_metrics']['accuracy']:.4f}")
    print(f"  weighted_f1 (val)  : {metrics['final_val_metrics']['weighted_f1']:.4f}")
    print(f"  balanced_acc (val) : {metrics['final_val_metrics']['balanced_accuracy']:.4f}")
    print(f"  temperature        : {metrics['temperature_main']:.3f}")
    cal = metrics["calibration"]
    print(
        f"  ECE  before/after  : {cal['ece_before']:.4f} -> {cal['ece_after']:.4f}"
    )
    print(
        f"  Brier before/after : {cal['brier_before']:.4f} -> {cal['brier_after']:.4f}"
    )
    print(f"  classes            : {', '.join(metrics['classes'])}")
    print(f"  train / val rows   : {metrics['num_samples_train']} / {metrics['num_samples_val']}")
    print(f"  checkpoint         : {metrics['checkpoint']}")

    latest_path = REPO_ROOT / "rock_outputs" / "ml_backend" / "training" / "latest_run.json"
    try:
        latest_payload = {
            "training_source": "csv_only_volcash",
            "metadata_csv": str(csv_path),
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
