#!/usr/bin/env python3
"""Train a K-seed ensemble of tabular volcanic-ash classifiers.

The ensemble averages softmax probabilities from K independently-trained
models. On small, imbalanced datasets like VolcAshDB this is one of the
few "free" accuracy levers — typically +2 to +4 macro-F1 points over a
single model, at the cost of K-times the training compute.

Usage::

    python scripts\\train_ensemble_csv.py --members 5 --epochs 60 --device cpu
    python scripts\\train_ensemble_csv.py --members 3 --device cuda --epochs 200

After training you can use the ensemble at inference via::

    from component_analysis.ml.ensemble import load_ensemble, predict_ensemble_csv
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
for _p in (SRC_ROOT, REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from component_analysis.ml.ensemble import train_ensemble_csv  # type: ignore[attr-defined]  # noqa: E402


def _print_progress(pct: int, msg: str) -> None:
    sys.stdout.write(f"[{pct:>3d}%] {msg}\n")
    sys.stdout.flush()


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Train a K-seed ensemble of tabular MLP classifiers from "
            "Particle_features.csv."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--csv", default=str(REPO_ROOT / "Particle_features.csv"))
    p.add_argument("--ensemble-dir", default="")
    p.add_argument("--members", type=int, default=5, help="Number of seeds (models) to train.")
    p.add_argument("--seeds", default="", help="Comma-separated explicit seeds. Overrides --members.")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--hidden", default="128,64")
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--early-stop-patience", type=int, default=15)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--no-onnx", action="store_true")
    p.add_argument("--no-ema", action="store_true")
    p.add_argument("--lr-schedule", choices=["cosine", "plateau"], default="cosine")
    p.add_argument("--warmup-epochs", type=int, default=3)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--quiet", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)

    csv_path = Path(args.csv).expanduser().resolve()
    if not csv_path.exists():
        sys.stderr.write(f"[error] CSV not found: {csv_path}\n")
        return 2

    if args.seeds.strip():
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    else:
        # 7, 13, 21, 42, 100, 200, 300, ... — well-spaced default seeds.
        candidates = [7, 13, 21, 42, 100, 200, 300, 1337, 2026, 9999]
        seeds = candidates[: int(args.members)]

    if args.ensemble_dir:
        ensemble_dir = Path(args.ensemble_dir).expanduser().resolve()
    else:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        ensemble_dir = (
            REPO_ROOT
            / "rock_outputs"
            / "ml_backend"
            / "training"
            / "runs"
            / f"csv_ensemble_{stamp}"
        )

    try:
        hidden_sizes = tuple(int(h.strip()) for h in str(args.hidden).split(",") if h.strip())
        if not hidden_sizes:
            raise ValueError
    except ValueError:
        sys.stderr.write(f"[error] --hidden must be comma-separated ints, got {args.hidden!r}\n")
        return 2

    print(f"CSV         : {csv_path}")
    print(f"Ensemble dir: {ensemble_dir}")
    print(f"Members     : {len(seeds)} (seeds={seeds})")
    print(f"Epochs      : {args.epochs} | Batch: {args.batch_size} | Hidden: {hidden_sizes}")
    print(f"LR / WD     : {args.learning_rate} / {args.weight_decay}")
    print(f"Schedule    : {args.lr_schedule} (warmup {args.warmup_epochs}) | EMA: {'off' if args.no_ema else 'on'}")
    print(f"Device      : {args.device}")
    print()

    progress_cb = None if args.quiet else _print_progress
    out = train_ensemble_csv(
        metadata_csv=csv_path,
        ensemble_dir=ensemble_dir,
        seeds=seeds,
        progress_cb=progress_cb,
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        learning_rate=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
        hidden_sizes=hidden_sizes,
        dropout=float(args.dropout),
        val_ratio=float(args.val_ratio),
        early_stop_patience=int(args.early_stop_patience),
        use_gpu=(args.device != "cpu"),
        device=str(args.device),
        write_onnx=(not args.no_onnx),
        use_ema=(not args.no_ema),
        lr_schedule=str(args.lr_schedule),
        warmup_epochs=int(args.warmup_epochs),
        label_smoothing=float(args.label_smoothing),
    )

    print()
    print("=" * 64)
    print(" Ensemble summary")
    print("=" * 64)
    f1s = [m["best_val_macro_f1"] for m in out["members"]]
    print(f"  ensemble dir       : {out['ensemble_dir']}")
    print(f"  members            : {out['ensemble_size']}")
    print(f"  classes            : {', '.join(out['classes'])}")
    print(f"  per-member f1      : {[round(f, 4) for f in f1s]}")
    print(f"  mean / max f1      : {sum(f1s) / max(1, len(f1s)):.4f} / {max(f1s, default=0.0):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
