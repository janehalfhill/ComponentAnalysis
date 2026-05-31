"""Unit tests for the new ``component_analysis.ml.core`` package.

These tests exercise the small, focused modules (``metrics``,
``calibration``, ``splits``, ``losses``, ``models``) directly, without
spinning up a full training run. The bigger end-to-end coverage lives in
``test_train_from_csv.py`` and ``test_artifact_io.py``.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


class MetricsTests(unittest.TestCase):
    def test_confusion_perfect_classifier(self) -> None:
        from component_analysis.ml.core.metrics import (
            build_confusion,
            report_from_confusion,
        )

        y_true = [0, 1, 2, 0, 1]
        cm = build_confusion(y_true, y_true, n_classes=3)
        report = report_from_confusion(cm, ["a", "b", "c"])
        self.assertAlmostEqual(report.accuracy, 1.0)
        self.assertAlmostEqual(report.macro_f1, 1.0)
        self.assertAlmostEqual(report.balanced_accuracy, 1.0)

    def test_confusion_off_by_one(self) -> None:
        from component_analysis.ml.core.metrics import (
            build_confusion,
            report_from_confusion,
        )

        y_true = [0, 1, 2, 2]
        y_pred = [0, 1, 2, 1]
        cm = build_confusion(y_true, y_pred, n_classes=3)
        report = report_from_confusion(cm, ["a", "b", "c"])
        self.assertAlmostEqual(report.accuracy, 0.75)
        self.assertEqual(int(cm[2, 1]), 1)

    def test_ece_calibrated_one_hot(self) -> None:
        from component_analysis.ml.core.metrics import (
            brier_score,
            expected_calibration_error,
        )

        # Confidence 1.0 always correct ⇒ ECE = 0, Brier = 0
        probs = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
        self.assertEqual(expected_calibration_error([0, 1], probs), 0.0)
        self.assertEqual(brier_score([0, 1], probs, n_classes=2), 0.0)

    def test_ece_overconfident_wrong(self) -> None:
        from component_analysis.ml.core.metrics import expected_calibration_error

        # Always confident in wrong class ⇒ large ECE
        probs = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float64)
        ece = expected_calibration_error([1, 1], probs)
        self.assertGreater(ece, 0.9)


class CalibrationTests(unittest.TestCase):
    def test_apply_temperature_softens(self) -> None:
        from component_analysis.ml.core.calibration import apply_temperature

        logits = np.array([[10.0, 0.0]], dtype=np.float32)
        p1 = apply_temperature(logits, 1.0)
        p2 = apply_temperature(logits, 2.0)
        self.assertGreater(float(p1[0, 0]), float(p2[0, 0]))  # higher T => less confident

    def test_fit_temperature_runs(self) -> None:
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not available")
        from component_analysis.ml.core.calibration import fit_temperature

        # Build mildly over-confident logits — T should land >= 1.
        rng = np.random.default_rng(0)
        targets = list(range(0, 2)) * 32
        logits = rng.standard_normal(size=(len(targets), 2)).astype(np.float32) * 3.0
        for i, y in enumerate(targets):
            logits[i, y] += 4.0
        T = fit_temperature(logits, targets)
        self.assertGreaterEqual(T, 0.5)
        self.assertLessEqual(T, 5.0)

    def test_fit_per_class_thresholds_basic(self) -> None:
        from component_analysis.ml.core.calibration import fit_per_class_thresholds

        # Three classes, two well-separated, one ambiguous: tuner should
        # at minimum return finite thresholds within [floor, 0.95].
        probs = np.array(
            [
                [0.95, 0.03, 0.02],  # class 0
                [0.90, 0.05, 0.05],  # class 0
                [0.05, 0.90, 0.05],  # class 1
                [0.40, 0.10, 0.50],  # class 2 (ambiguous)
                [0.35, 0.15, 0.50],  # class 2 (ambiguous)
            ],
            dtype=np.float32,
        )
        targets = [0, 0, 1, 2, 2]
        thr = fit_per_class_thresholds(
            probs, targets, ["a", "b", "c"], floor=0.30, grid=11
        )
        for v in thr.values():
            self.assertGreaterEqual(v, 0.30 - 1e-9)
            self.assertLessEqual(v, 0.95 + 1e-9)


class SplitsTests(unittest.TestCase):
    def test_grouped_split_no_leakage(self) -> None:
        from component_analysis.ml.core.splits import grouped_split

        # 6 groups × 3 records each.
        records = [
            type("R", (), {"sample_id": f"g{g}", "row_id": f"g{g}-{i}"})()
            for g in range(6)
            for i in range(3)
        ]
        split = grouped_split(
            records,
            group_key=lambda r: r.sample_id,
            row_key=lambda r: r.row_id,
            val_ratio=0.33,
            seed=0,
        )
        train_groups = {r.sample_id for r in split.train}
        val_groups = {r.sample_id for r in split.val}
        self.assertEqual(train_groups & val_groups, set())  # no leakage

    def test_grouped_kfold_covers_all_records(self) -> None:
        from component_analysis.ml.core.splits import grouped_kfold

        records = [
            type("R", (), {"sample_id": f"g{g}"})()
            for g in range(8)
            for _ in range(2)
        ]
        seen_val = 0
        for train, val in grouped_kfold(
            records, group_key=lambda r: r.sample_id, n_splits=4, seed=0
        ):
            self.assertGreater(len(train), 0)
            self.assertGreater(len(val), 0)
            train_groups = {r.sample_id for r in train}
            val_groups = {r.sample_id for r in val}
            self.assertEqual(train_groups & val_groups, set())
            seen_val += len(val)
        # Each record should appear in exactly one val fold.
        self.assertEqual(seen_val, len(records))


class LossesTests(unittest.TestCase):
    def test_soft_ce_matches_ce_on_one_hot(self) -> None:
        try:
            import torch
            import torch.nn.functional as F
        except ImportError:
            self.skipTest("torch not available")
        from component_analysis.ml.core.losses import (
            one_hot_with_smoothing,
            soft_cross_entropy,
        )

        torch.manual_seed(0)
        logits = torch.randn(8, 4)
        y = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
        ce = F.cross_entropy(logits, y)
        soft_y = one_hot_with_smoothing(y, n_classes=4)
        soft_ce = soft_cross_entropy(logits, soft_y)
        self.assertAlmostEqual(float(ce.item()), float(soft_ce.item()), places=5)

    def test_focal_zero_gamma_equals_weighted_per_sample_mean(self) -> None:
        # With gamma=0 focal loss simplifies to the per-sample weighted CE
        # averaged over the batch (NOT torch's CE which divides by sum(w)).
        try:
            import torch
            import torch.nn.functional as F
        except ImportError:
            self.skipTest("torch not available")
        from component_analysis.ml.core.losses import focal_cross_entropy

        torch.manual_seed(0)
        logits = torch.randn(16, 3)
        y = torch.tensor([0, 1, 2] * 5 + [0])
        w = torch.tensor([0.5, 1.0, 2.0])

        focal = focal_cross_entropy(logits, y, class_weight=w, gamma=0.0)
        per_sample = F.cross_entropy(logits, y, reduction="none")
        ref = (per_sample * w[y]).mean()
        self.assertAlmostEqual(float(focal.item()), float(ref.item()), places=5)

    def test_focal_high_gamma_drops_easy(self) -> None:
        # If predictions are nearly perfect, focal should be lower than CE
        # because the modulation (1-p_t)^gamma is near zero on easy samples.
        try:
            import torch
            import torch.nn.functional as F
        except ImportError:
            self.skipTest("torch not available")
        from component_analysis.ml.core.losses import focal_cross_entropy

        logits = torch.tensor([[10.0, 0.0], [10.0, 0.0]])
        y = torch.tensor([0, 0])
        ce = F.cross_entropy(logits, y)
        focal = focal_cross_entropy(logits, y, gamma=2.0)
        self.assertLess(float(focal.item()), float(ce.item()))

    def test_class_weights_floor(self) -> None:
        from component_analysis.ml.core.losses import class_weights_from_counts

        w = class_weights_from_counts([10, 1000], floor=0.4)
        self.assertGreaterEqual(min(w), 0.4 - 1e-9)


class ModelsTests(unittest.TestCase):
    def test_tabular_state_dict_keys(self) -> None:
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not available")
        from component_analysis.ml.core.models import build_tabular_mlp

        m = build_tabular_mlp(
            in_dim=33, hidden_sizes=[128, 64], dropout=0.2, num_classes=4
        )
        keys = list(m.state_dict().keys())
        # First Linear, BN, then second Linear, BN, then head.
        self.assertIn("body.0.weight", keys)
        self.assertIn("body.1.running_mean", keys)
        self.assertIn("body.4.weight", keys)
        self.assertIn("head.weight", keys)

    def test_hybrid_state_dict_keys(self) -> None:
        try:
            import torch  # noqa: F401
            import torchvision  # noqa: F401
        except ImportError:
            self.skipTest("torch/torchvision not available")
        from component_analysis.ml.core.models import build_hybrid_resnet18

        m = build_hybrid_resnet18(
            num_classes=4, morph_dim=29, hybrid_enabled=True, pretrained=False
        )
        keys = list(m.state_dict().keys())
        self.assertTrue(any(k.startswith("backbone.conv1") for k in keys))
        self.assertIn("morph_branch.0.weight", keys)
        self.assertIn("fusion.0.weight", keys)
        self.assertIn("main_head.weight", keys)
        self.assertIn("crystal_head.weight", keys)


if __name__ == "__main__":
    unittest.main()
