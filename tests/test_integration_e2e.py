"""End-to-end integration test for the new core ML stack.

This test exercises the full pipeline against the in-repo
``Particle_features.csv``:

  * train a tiny tabular model via the modern ``train_classifier_from_csv``
    (which now delegates to ``component_analysis.ml.core``)
  * load it back via the new ``TabularPredictor``
  * verify per-class thresholds were learned and persisted
  * run the standalone ``scripts/evaluate.py`` against the trained model
    and confirm the report has the expected sections
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _torch_available() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


@unittest.skipUnless(_torch_available(), "torch not available")
class TestEndToEndCsvPipeline(unittest.TestCase):
    """Train + load + evaluate on the in-repo CSV."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = Path(tempfile.mkdtemp(prefix="e2e_csv_"))
        cls.run_dir = cls._tmpdir / "run"

        from component_analysis.ml.backend_pipeline import train_classifier_from_csv

        # 3-epoch smoke run; we just need an artifact, not a great model.
        cls.metrics = train_classifier_from_csv(
            metadata_csv=ROOT / "Particle_features.csv",
            run_dir=cls.run_dir,
            epochs=3,
            batch_size=64,
            early_stop_patience=10,
            seed=0,
            confidence_threshold=0.65,
            write_onnx=False,
            use_ema=True,
            lr_schedule="cosine",
            warmup_epochs=1,
            label_smoothing=0.05,
            fit_per_class_thresholds=True,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls._tmpdir, ignore_errors=True)

    def test_artifact_files_present(self) -> None:
        for name in [
            "model.safetensors",
            "config.json",
            "preprocessor.json",
            "classes.json",
            "calibration.json",
            "metrics.json",
            "best_model.pt",
        ]:
            self.assertTrue(
                (self.run_dir / name).exists(), f"missing artifact file: {name}"
            )

    def test_per_class_thresholds_persisted(self) -> None:
        cal = json.loads((self.run_dir / "calibration.json").read_text(encoding="utf-8"))
        self.assertIn("per_class_thresholds", cal)
        thresholds = cal["per_class_thresholds"]
        self.assertGreaterEqual(len(thresholds), 1)
        for cls, thr in thresholds.items():
            self.assertIsInstance(cls, str)
            self.assertGreaterEqual(float(thr), 0.0)
            self.assertLessEqual(float(thr), 1.0)

    def test_predictor_round_trip(self) -> None:
        from component_analysis.ml.core.predictor import TabularPredictor

        predictor = TabularPredictor.from_path(self.run_dir)
        self.assertGreaterEqual(len(predictor.classes), 2)
        self.assertGreaterEqual(len(predictor.feature_columns), 1)
        self.assertGreaterEqual(len(predictor.per_class_thresholds), 1)

        prep = json.loads(
            (self.run_dir / "preprocessor.json").read_text(encoding="utf-8")
        )
        mean = prep.get("feature_mean", [])
        x = [list(mean)] * 4
        batch = predictor.predict(x)
        self.assertEqual(len(batch.classes), 4)
        self.assertEqual(batch.probs.shape, (4, len(predictor.classes)))
        for p in batch.probs:
            self.assertAlmostEqual(float(sum(p)), 1.0, places=4)

    def test_evaluate_cli(self) -> None:
        out_dir = self._tmpdir / "eval_out"
        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "evaluate.py"),
            "--model",
            str(self.run_dir),
            "--csv",
            str(ROOT / "Particle_features.csv"),
            "--out-dir",
            str(out_dir),
        ]
        result = subprocess.run(
            cmd, capture_output=True, text=True, cwd=str(ROOT), check=False
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertTrue((out_dir / "metrics.json").exists())
        self.assertTrue((out_dir / "report.md").exists())
        self.assertTrue((out_dir / "confusion_matrix.csv").exists())
        self.assertTrue((out_dir / "predictions.csv").exists())

        report = (out_dir / "report.md").read_text(encoding="utf-8")
        self.assertIn("Macro-F1", report)
        self.assertIn("Confusion matrix", report)


if __name__ == "__main__":
    unittest.main()
