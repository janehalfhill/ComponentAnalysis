from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ml_backend_pipeline import (  # type: ignore[attr-defined]
    VOLCASH_NUMERIC_FEATURES,
    build_csv_dataset_from_volcash,
    predict_from_csv_features,
    train_classifier_from_csv,
)


def _torch_available() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


def _make_synthetic_volcash_csv(out_path: Path, n_per_class: int = 12) -> None:
    """Write a tiny VolcAsh-style CSV (2-line descriptive header, ';' sep).

    The first row is the section header (``Particle characterization`` etc.),
    the second is the sub-section header, the third is the real column names.
    Real CSVs use ',' as decimal separator, but the reader tolerates '.' too,
    so we use '.' here for simplicity.
    """
    header_block = (
        "ID;Particle characterization;\n"
        ";Shape Features;Particle main type;\n"
    )
    cols = (
        ["Image filenames"]
        + list(VOLCASH_NUMERIC_FEATURES)
        + ["altered material", "free crystal", "juvenile", "lithic"]
    )
    lines = [header_block.rstrip("\n"), ";".join(cols)]

    classes = ["altered material", "free crystal", "juvenile", "lithic"]
    rng = np.random.default_rng(123)
    for ci, _cls in enumerate(classes):
        # Two distinct slides per class so the grouped split has something to work with.
        for slide_id in (1, 2):
            sample_code = f"VOL{ci}-{slide_id:02d}"
            for k in range(n_per_class):
                fname = f"{sample_code}_1_01_3_{k}_mf_5x_phi0phi1_AB.png"
                feats = (
                    0.5 + ci * 0.5 + rng.normal(scale=0.05, size=len(VOLCASH_NUMERIC_FEATURES))
                ).astype(float)
                # Per-class score: 100 for the true class, 0 elsewhere.
                scores = ["0"] * 4
                scores[ci] = "100"
                row = [fname] + [f"{v:.6f}" for v in feats.tolist()] + scores
                lines.append(";".join(row))

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class TestCsvDatasetBuilder(unittest.TestCase):
    def test_build_csv_dataset_from_volcash_synthetic(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "synthetic.csv"
            _make_synthetic_volcash_csv(csv_path, n_per_class=10)
            ds = build_csv_dataset_from_volcash(csv_path)
            self.assertEqual(ds["X"].shape[1], len(VOLCASH_NUMERIC_FEATURES))
            self.assertEqual(ds["X"].shape[0], ds["y"].shape[0])
            # 10 particles per class * 4 classes * 2 slides = 80
            self.assertEqual(ds["rows_used"], 80)
            self.assertEqual(set(ds["present_classes"]), set(ds["classes"]))
            for cls in ds["classes"]:
                self.assertGreater(ds["counts_by_class"][cls], 0)


@unittest.skipUnless(_torch_available(), "torch not available")
class TestTrainFromCsv(unittest.TestCase):
    def test_train_and_predict_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            csv_path = tmp / "synthetic.csv"
            _make_synthetic_volcash_csv(csv_path, n_per_class=15)
            run_dir = tmp / "run"
            metrics = train_classifier_from_csv(
                metadata_csv=csv_path,
                run_dir=run_dir,
                epochs=3,
                batch_size=16,
                learning_rate=5e-3,
                hidden_sizes=(32,),
                dropout=0.0,
                val_ratio=0.25,
                early_stop_patience=10,
                seed=7,
                use_gpu=False,
                weighted_sampler=True,
            )
            self.assertEqual(metrics["training_source"], "csv_only_volcash")
            self.assertEqual(metrics["num_features"], len(VOLCASH_NUMERIC_FEATURES))
            self.assertGreater(metrics["num_samples_train"], 0)
            self.assertGreater(metrics["num_samples_val"], 0)

            split = json.loads((run_dir / "split_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(
                set(split["train_sample_ids"]).intersection(split["val_sample_ids"]),
                set(),
                msg="Sample-grouped split must not leak sample_codes between splits.",
            )
            self.assertTrue((run_dir / "best_model.pt").exists())
            self.assertTrue((run_dir / "metrics.json").exists())

            # Inference round-trip on a single feature row.
            ds = build_csv_dataset_from_volcash(csv_path)
            row0 = ds["X"][0]
            payload = predict_from_csv_features(
                checkpoint_path=run_dir / "best_model.pt",
                features=np.asarray([row0], dtype=np.float32),
                use_gpu=False,
            )
            self.assertEqual(len(payload["predicted_class"]), 1)
            self.assertEqual(len(payload["probabilities"][0]), len(metrics["classes"]))
            self.assertGreaterEqual(payload["confidence"][0], 0.0)
            self.assertLessEqual(payload["confidence"][0], 1.0)


if __name__ == "__main__":
    unittest.main()
