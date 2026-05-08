"""Tests for the modern model artifact format (safetensors + JSON sidecars).

Covers:
  * tabular MLP: save -> safetensors load and legacy .pt load both produce
    bit-identical state_dicts and identical forward outputs.
  * ONNX export of the tabular MLP: ONNX Runtime inference matches the
    PyTorch logits to within float32 tolerance.
  * The artifact loader auto-detects model directory vs legacy .pt files.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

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


def _onnx_available() -> bool:
    try:
        import onnxruntime  # noqa: F401

        return True
    except ImportError:
        return False


@unittest.skipUnless(_torch_available(), "torch not available")
class TestArtifactRoundTrip(unittest.TestCase):
    def _make_tabular(self, in_dim: int, hidden: list[int], n_classes: int):
        import torch
        import torch.nn as nn

        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden:
            layers.extend(
                [
                    nn.Linear(prev, h),
                    nn.BatchNorm1d(h),
                    nn.ReLU(inplace=True),
                    nn.Dropout(0.0),
                ]
            )
            prev = h

        class _MLP(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.body = nn.Sequential(*layers)
                self.head = nn.Linear(prev, n_classes)

            def forward(self, x):
                return self.head(self.body(x))

        torch.manual_seed(0)
        return _MLP()

    def test_tabular_save_loads_match_legacy_pt(self) -> None:
        import torch

        from component_analysis.ml.artifact import (
            ARTIFACT_FILENAMES,
            is_model_directory,
            load_tabular_mlp,
            save_tabular_mlp,
        )

        in_dim, hidden, classes = 33, [64, 32], ["a", "b", "c", "d"]
        model = self._make_tabular(in_dim=in_dim, hidden=hidden, n_classes=len(classes))
        model.eval()
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "run"
            save_tabular_mlp(
                run_dir=run_dir,
                model=model,
                classes=classes,
                feature_columns=[f"f{i:02d}" for i in range(in_dim)],
                feature_mean=[0.0] * in_dim,
                feature_std=[1.0] * in_dim,
                in_dim=in_dim,
                hidden_sizes=hidden,
                dropout=0.0,
                temperature_main=1.23,
                confidence_threshold=0.5,
                metrics={"smoke": True},
                training_config={"seed": 0},
                write_legacy_pt=True,
                write_onnx=False,
            )
            self.assertTrue(is_model_directory(run_dir))
            for f in (
                ARTIFACT_FILENAMES["weights"],
                ARTIFACT_FILENAMES["config"],
                ARTIFACT_FILENAMES["preprocessor"],
                ARTIFACT_FILENAMES["classes"],
                ARTIFACT_FILENAMES["calibration"],
                ARTIFACT_FILENAMES["model_card"],
                ARTIFACT_FILENAMES["legacy_pt"],
            ):
                self.assertTrue((run_dir / f).exists(), f)

            cfg = json.loads((run_dir / ARTIFACT_FILENAMES["config"]).read_text(encoding="utf-8"))
            self.assertEqual(cfg["arch"], "tabular_mlp_v1")
            self.assertEqual(cfg["in_dim"], in_dim)

            # Bit-for-bit comparison between safetensors and legacy .pt.
            from safetensors.torch import load_file as safetensors_load_file

            legacy = torch.load(
                str(run_dir / ARTIFACT_FILENAMES["legacy_pt"]),
                map_location="cpu",
                weights_only=False,
            )
            safe_state = safetensors_load_file(
                str(run_dir / ARTIFACT_FILENAMES["weights"]), device="cpu"
            )
            for k in legacy["model_state_dict"]:
                a = legacy["model_state_dict"][k].detach().to(dtype=torch.float64)
                b = safe_state[k].detach().to(dtype=torch.float64)
                self.assertEqual(a.shape, b.shape, k)
                self.assertEqual(float((a - b).abs().max().item()), 0.0, k)

            # Auto-detect both paths and verify forward outputs match.
            art_dir = load_tabular_mlp(run_dir)
            art_pt = load_tabular_mlp(run_dir / ARTIFACT_FILENAMES["legacy_pt"])
            # When .pt path is inside a model dir, loader resolves to dir; that's
            # the production behavior. Compare outputs against the original.
            self.assertEqual(art_dir.classes, classes)
            self.assertEqual(art_pt.classes, classes)
            self.assertAlmostEqual(art_dir.calibration["temperature_main"], 1.23, places=5)

            torch.manual_seed(42)
            x = torch.randn(7, in_dim)
            with torch.no_grad():
                y_orig = model(x)
                y_safe = art_dir.model(x)
                y_legacy = art_pt.model(x)
            self.assertLess(float((y_orig - y_safe).abs().max()), 1e-6)
            self.assertLess(float((y_orig - y_legacy).abs().max()), 1e-6)

    @unittest.skipUnless(_onnx_available(), "onnxruntime not available")
    def test_tabular_onnx_matches_pytorch(self) -> None:
        import onnxruntime as ort
        import torch

        from component_analysis.ml.artifact import (
            ARTIFACT_FILENAMES,
            save_tabular_mlp,
        )

        in_dim, hidden, classes = 16, [32], ["x", "y"]
        model = self._make_tabular(in_dim=in_dim, hidden=hidden, n_classes=len(classes))
        model.eval()
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "run"
            save_tabular_mlp(
                run_dir=run_dir,
                model=model,
                classes=classes,
                feature_columns=[f"f{i}" for i in range(in_dim)],
                feature_mean=[0.0] * in_dim,
                feature_std=[1.0] * in_dim,
                in_dim=in_dim,
                hidden_sizes=hidden,
                dropout=0.0,
                temperature_main=1.0,
                confidence_threshold=0.5,
                write_legacy_pt=False,
                write_onnx=True,
            )
            onnx_path = run_dir / ARTIFACT_FILENAMES["onnx"]
            self.assertTrue(onnx_path.exists(), "ONNX export should have been written")

            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            torch.manual_seed(7)
            x = torch.randn(3, in_dim)
            with torch.no_grad():
                y_pt = model(x).numpy()
            y_onnx = sess.run(None, {"features": x.numpy().astype(np.float32)})[0]
            self.assertEqual(y_onnx.shape, y_pt.shape)
            self.assertLess(float(np.abs(y_pt - y_onnx).max()), 1e-4)


@unittest.skipUnless(_torch_available(), "torch not available")
class TestArtifactDirectoryDetection(unittest.TestCase):
    def test_is_model_directory_negative_cases(self) -> None:
        from component_analysis.ml.artifact import is_model_directory, resolve_artifact_dir

        with tempfile.TemporaryDirectory() as td:
            empty = Path(td) / "empty"
            empty.mkdir()
            self.assertFalse(is_model_directory(empty))
            self.assertIsNone(resolve_artifact_dir(empty))

            partial = Path(td) / "partial"
            partial.mkdir()
            (partial / "model.safetensors").write_bytes(b"")
            # Missing config.json -> not a valid model directory.
            self.assertFalse(is_model_directory(partial))


if __name__ == "__main__":
    unittest.main()
