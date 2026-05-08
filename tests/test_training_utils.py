"""Tests for the training-time quality helpers (EMA, MixUp, soft-CE, cosine LR)."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
for _p in (_SRC_ROOT, _REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _torch_available() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


@unittest.skipUnless(_torch_available(), "torch not available")
class TestModelEMA(unittest.TestCase):
    def test_ema_tracks_live_weights(self) -> None:
        import torch
        import torch.nn as nn

        from component_analysis.ml.training_utils import ModelEMA

        torch.manual_seed(0)
        model = nn.Linear(4, 2)
        ema = ModelEMA(model, decay=0.5)

        # Initially identical (deepcopy).
        for k, v in ema.module.state_dict().items():
            self.assertTrue(torch.allclose(v, model.state_dict()[k]))

        # Mutate live weights, then update EMA. The shadow should sit
        # halfway (decay=0.5) between the old shadow value and the new
        # live value.
        old_shadow = {k: v.clone() for k, v in ema.module.state_dict().items()}
        with torch.no_grad():
            for p in model.parameters():
                p.add_(1.0)
        ema.update(model)

        live_state = model.state_dict()
        for k, ema_v in ema.module.state_dict().items():
            if not ema_v.dtype.is_floating_point:
                continue
            expected = 0.5 * old_shadow[k] + 0.5 * live_state[k]
            self.assertTrue(torch.allclose(ema_v, expected, atol=1e-6), k)


@unittest.skipUnless(_torch_available(), "torch not available")
class TestSoftCrossEntropy(unittest.TestCase):
    def test_one_hot_targets_match_torch_ce(self) -> None:
        import torch
        import torch.nn as nn

        from component_analysis.ml.training_utils import soft_cross_entropy

        torch.manual_seed(0)
        logits = torch.randn(8, 4)
        y = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
        soft = torch.zeros(8, 4)
        soft[range(8), y] = 1.0

        ce_ref = nn.functional.cross_entropy(logits, y, reduction="mean")
        ce_soft = soft_cross_entropy(logits, soft, reduction="mean")
        self.assertTrue(torch.allclose(ce_ref, ce_soft, atol=1e-6))

    def test_class_weight_matches_weighted_ce(self) -> None:
        import torch
        import torch.nn as nn

        from component_analysis.ml.training_utils import soft_cross_entropy

        torch.manual_seed(1)
        logits = torch.randn(16, 3)
        y = torch.randint(0, 3, (16,))
        w = torch.tensor([0.5, 1.0, 2.0])

        soft = torch.zeros(16, 3)
        soft[range(16), y] = 1.0

        ce_ref = nn.functional.cross_entropy(logits, y, weight=w, reduction="mean")
        # soft_cross_entropy reduction="mean" is unweighted-by-batch-size mean
        # of per-sample weighted losses. To match torch's weighted CE (which
        # divides by sum of weights), reduce by sum and normalize ourselves.
        per_sample = soft_cross_entropy(logits, soft, class_weight=w, reduction="none")
        per_sample_w = per_sample
        weight_per_sample = w[y]
        ce_ours = per_sample_w.sum() / weight_per_sample.sum()
        self.assertTrue(torch.allclose(ce_ref, ce_ours, atol=1e-5))

    def test_soft_targets_have_lower_loss_when_logits_match(self) -> None:
        # Sanity: peaky logits aligned with the soft target should have
        # smaller loss than the same logits aligned with a different mode.
        import torch

        from component_analysis.ml.training_utils import soft_cross_entropy

        logits = torch.tensor([[5.0, 0.0, 0.0]])
        soft_aligned = torch.tensor([[1.0, 0.0, 0.0]])
        soft_misaligned = torch.tensor([[0.0, 1.0, 0.0]])
        a = float(soft_cross_entropy(logits, soft_aligned).item())
        b = float(soft_cross_entropy(logits, soft_misaligned).item())
        self.assertLess(a, b)


@unittest.skipUnless(_torch_available(), "torch not available")
class TestMixupBatch(unittest.TestCase):
    def test_alpha_zero_is_identity(self) -> None:
        import torch

        from component_analysis.ml.training_utils import mixup_batch

        torch.manual_seed(0)
        x = torch.randn(6, 8)
        y = torch.tensor([0, 1, 2, 0, 1, 2])
        x_mix, y_mix = mixup_batch(x, y, alpha=0.0, num_classes=3)
        self.assertTrue(torch.allclose(x, x_mix))
        # one-hot
        self.assertEqual(y_mix.shape, (6, 3))
        for i in range(6):
            self.assertEqual(float(y_mix[i, int(y[i])].item()), 1.0)
            self.assertEqual(float(y_mix[i].sum().item()), 1.0)

    def test_mixup_targets_sum_to_one(self) -> None:
        import torch

        from component_analysis.ml.training_utils import mixup_batch

        torch.manual_seed(123)
        x = torch.randn(32, 4)
        y = torch.randint(0, 4, (32,))
        for _ in range(5):
            _, y_mix = mixup_batch(x, y, alpha=0.4, num_classes=4)
            self.assertEqual(y_mix.shape, (32, 4))
            sums = y_mix.sum(dim=1)
            self.assertTrue(torch.allclose(sums, torch.ones(32), atol=1e-5))


@unittest.skipUnless(_torch_available(), "torch not available")
class TestCosineSchedule(unittest.TestCase):
    def test_warmup_then_cosine_to_min_lr(self) -> None:
        import torch

        from component_analysis.ml.training_utils import cosine_schedule_with_warmup

        opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=1.0)
        sch = cosine_schedule_with_warmup(
            opt, total_steps=100, warmup_steps=10, min_lr_ratio=0.05
        )
        # Step 0 should be ~ 1/10 of base
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 0.1, places=5)
        # Walk through warmup
        for _ in range(10):
            opt.step()
            sch.step()
        # After warmup we should be exactly at base lr
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 1.0, places=5)
        # Walk through cosine. At total_steps the scheduler floors at min_lr_ratio.
        for _ in range(95):
            opt.step()
            sch.step()
        self.assertLess(opt.param_groups[0]["lr"], 0.1)
        self.assertGreaterEqual(opt.param_groups[0]["lr"], 0.05 - 1e-6)
        # Mid-cosine, lr should be roughly between base*min_lr_ratio and base
        opt.param_groups[0]["lr"] = 1.0  # placate linter
        opt2 = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=1.0)
        sch2 = cosine_schedule_with_warmup(
            opt2, total_steps=100, warmup_steps=10, min_lr_ratio=0.05
        )
        for _ in range(55):  # 10 warmup + 45 decay = halfway through cosine
            opt2.step()
            sch2.step()
        mid = opt2.param_groups[0]["lr"]
        # Halfway through cosine, lr ~ 0.5 * (1 + cos(pi/2)) * (1-0.05) + 0.05 = 0.525
        self.assertAlmostEqual(mid, 0.525, delta=0.05)
        self.assertTrue(0.05 < mid < 1.0)
        # Reference math is sane
        self.assertAlmostEqual(0.5 * (1 + math.cos(math.pi * 0.5)), 0.5)


if __name__ == "__main__":
    unittest.main()
