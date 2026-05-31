#!/usr/bin/env python3
"""Evaluate any trained tabular model on a labeled CSV.

Loads a tabular MLP artifact (or ensemble) from a directory or legacy
``.pt`` file, scores it against ``Particle_features.csv`` (or any
compatible labeled CSV), and writes::

  <out_dir>/metrics.json         numerical results
  <out_dir>/report.md            human-readable summary
  <out_dir>/confusion_matrix.csv per-class confusion matrix
  <out_dir>/predictions.csv      per-row predictions + probabilities

Usage::

    python scripts\\evaluate.py --model rock_outputs/.../runs/csv_run_*
    python scripts\\evaluate.py --model rock_outputs/.../ensemble_dir --csv my.csv

This script never touches the trained model's weights — it only reads
them. So it's safe to point at the production checkpoint.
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

import numpy as np  # noqa: E402

from component_analysis.ml.backend_pipeline import (  # noqa: E402
    build_csv_dataset_from_volcash,
)
from component_analysis.ml.core.metrics import (  # noqa: E402
    brier_score,
    build_confusion,
    expected_calibration_error,
    reliability_bins,
    report_from_confusion,
)
from component_analysis.ml.core.predictor import TabularPredictor  # noqa: E402


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Evaluate a trained tabular model on a labeled CSV.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--model",
        required=True,
        help="Path to a model directory, ensemble directory, or legacy best_model.pt.",
    )
    p.add_argument(
        "--csv",
        default=str(REPO_ROOT / "Particle_features.csv"),
        help="Path to the labeled VolcAsh-style CSV.",
    )
    p.add_argument(
        "--out-dir",
        default="",
        help="Where to write the report. Defaults to <model>/eval_<timestamp>/.",
    )
    p.add_argument(
        "--exclude-mixed",
        action="store_true",
        help=(
            "Exclude particles whose dominant class score is below "
            "--min-confidence (mirrors the training-time filter)."
        ),
    )
    p.add_argument("--min-confidence", type=float, default=0.75)
    return p


def _markdown_table(rows: list[list[str]], headers: list[str]) -> str:
    out: list[str] = ["| " + " | ".join(headers) + " |"]
    out.append("|" + "|".join(["---"] * len(headers)) + "|")
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)

    model_path = Path(args.model).expanduser().resolve()
    if not model_path.exists():
        sys.stderr.write(f"[error] model path not found: {model_path}\n")
        return 2

    csv_path = Path(args.csv).expanduser().resolve()
    if not csv_path.exists():
        sys.stderr.write(f"[error] CSV not found: {csv_path}\n")
        return 2

    if args.out_dir:
        out_dir = Path(args.out_dir).expanduser().resolve()
    else:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        base = model_path if model_path.is_dir() else model_path.parent
        out_dir = base / f"eval_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Model:    {model_path}")
    print(f"CSV:      {csv_path}")
    print(f"Out dir:  {out_dir}")

    predictor = TabularPredictor.from_path(model_path)
    classes = predictor.classes
    feat_cols = predictor.feature_columns
    n_classes = len(classes)

    print(f"Classes:  {classes}")
    print(f"Features: {len(feat_cols)} columns expected")

    dataset = build_csv_dataset_from_volcash(
        metadata_csv=csv_path,
        exclude_mixed_samples=bool(args.exclude_mixed),
        min_confidence_for_hard_label=float(args.min_confidence),
        feature_columns=feat_cols,
        keep_mixed_as_soft_labels=False,
    )
    classes_csv = list(dataset["classes"])
    if classes_csv != classes:
        sys.stderr.write(
            "[warn] CSV class list does not match the model's class list. "
            f"CSV={classes_csv} model={classes}\n"
        )

    X = dataset["X"]
    y = dataset["y"].astype(int)
    sample_ids = list(dataset["sample_ids"])

    print(f"Eval rows: {len(y)}")
    batch = predictor.predict(X)
    pred_idx = np.asarray(batch.indices, dtype=int)
    probs = batch.probs

    cm = build_confusion(y.tolist(), pred_idx.tolist(), n_classes=n_classes)
    report = report_from_confusion(cm, classes).as_dict()

    ece = expected_calibration_error(y.tolist(), probs)
    brier = brier_score(y.tolist(), probs, n_classes=n_classes)
    reliability = reliability_bins(y.tolist(), probs, n_bins=10)

    metrics_payload = {
        "model": str(model_path),
        "csv": str(csv_path),
        "n_rows": int(len(y)),
        "classes": classes,
        "feature_columns": feat_cols,
        "report": report,
        "calibration": {
            "ece": float(ece),
            "brier": float(brier),
            "reliability": reliability,
            "temperature_main": float(predictor.temperature_main),
            "per_class_thresholds": predictor.per_class_thresholds,
            "default_threshold": float(predictor.confidence_threshold),
        },
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )

    # Confusion matrix CSV
    with (out_dir / "confusion_matrix.csv").open("w", encoding="utf-8") as fh:
        fh.write("," + ",".join(classes) + "\n")
        for i in range(n_classes):
            fh.write(classes[i] + "," + ",".join(str(int(v)) for v in cm[i]) + "\n")

    # Per-row predictions CSV (kept compact: id, true, pred, conf, accepted)
    with (out_dir / "predictions.csv").open("w", encoding="utf-8") as fh:
        fh.write("sample_id,true_class,pred_class,confidence,accepted\n")
        for i in range(len(y)):
            fh.write(
                f"{sample_ids[i]},{classes[int(y[i])]},{classes[int(pred_idx[i])]},"
                f"{batch.confidence[i]:.6f},{int(bool(batch.threshold_passed[i]))}\n"
            )

    # Markdown report
    per_class_rows = []
    for cls in classes:
        m = report["per_class"][cls]
        per_class_rows.append(
            [
                cls,
                f"{float(m['precision']):.4f}",
                f"{float(m['recall']):.4f}",
                f"{float(m['f1']):.4f}",
                str(int(m["support"])),
            ]
        )
    cm_rows = [[classes[i]] + [str(int(v)) for v in cm[i]] for i in range(n_classes)]

    md = []
    md.append("# Evaluation report\n")
    md.append(f"- Model: `{model_path}`")
    md.append(f"- CSV: `{csv_path}`")
    md.append(f"- Rows evaluated: **{len(y)}**\n")
    md.append("## Headline metrics\n")
    md.append(f"- Accuracy: **{report['accuracy']:.4f}**")
    md.append(f"- Macro-F1: **{report['macro_f1']:.4f}**")
    md.append(f"- Weighted-F1: **{report['weighted_f1']:.4f}**")
    md.append(f"- Balanced accuracy: **{report['balanced_accuracy']:.4f}**\n")
    md.append("## Calibration\n")
    md.append(f"- Expected calibration error (ECE): **{ece:.4f}**")
    md.append(f"- Brier score: **{brier:.4f}**")
    md.append(
        f"- Temperature: **{metrics_payload['calibration']['temperature_main']:.3f}**"
    )
    pct = predictor.per_class_thresholds
    if pct:
        md.append("- Per-class thresholds:")
        for cls, thr in pct.items():
            md.append(f"  - `{cls}`: {float(thr):.3f}")
    md.append("\n## Per-class metrics\n")
    md.append(_markdown_table(per_class_rows, ["class", "precision", "recall", "f1", "support"]))
    md.append("\n## Confusion matrix\n")
    md.append("Rows are the true class, columns are the predicted class.\n")
    md.append(_markdown_table(cm_rows, ["true \\ pred"] + classes))
    (out_dir / "report.md").write_text("\n".join(md), encoding="utf-8")

    print()
    print("=" * 64)
    print(" Evaluation summary")
    print("=" * 64)
    print(f"  accuracy     : {report['accuracy']:.4f}")
    print(f"  macro_f1     : {report['macro_f1']:.4f}")
    print(f"  weighted_f1  : {report['weighted_f1']:.4f}")
    print(f"  balanced_acc : {report['balanced_accuracy']:.4f}")
    print(f"  ECE / Brier  : {ece:.4f} / {brier:.4f}")
    print(f"  out_dir      : {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
