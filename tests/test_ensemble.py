"""Tests for the K-seed ensemble training and probability-averaged inference."""

from __future__ import annotations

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
        import torch as _t  # noqa: F401

        return True
    except ImportError:
        return False


# A synthetic VolcAsh-style CSV writer that the existing pipeline can read.
def _make_synthetic_volcash_csv(out_path: Path, n_per_class: int = 10) -> None:
    from component_analysis.ml.backend_pipeline import (  # type: ignore[attr-defined]  # noqa: E402
        VOLCASH_MAIN_CLASSES,
        VOLCASH_NUMERIC_FEATURES,
    )

    rng = np.random.default_rng(0)
    classes = list(VOLCASH_MAIN_CLASSES)
    rows: list[dict] = []
    sample_codes = ["SMP-A", "SMP-B", "SMP-C", "SMP-D"]
    for ci, _cls in enumerate(classes):
        for j in range(n_per_class):
            sid = sample_codes[(ci * n_per_class + j) % len(sample_codes)]
            row = {
                "Image filenames": f"{sid}-DB1_1_01_{ci}_{j}_mf_5x_phi0phi1_ZZ.png",
                "altered material": "100" if classes[ci] == "altered material" else "0",
                "free crystal": "100" if classes[ci] == "free crystal" else "0",
                "juvenile": "100" if classes[ci] == "juvenile" else "0",
                "lithic": "100" if classes[ci] == "lithic" else "0",
            }
            for fk in VOLCASH_NUMERIC_FEATURES:
                v = float(rng.normal(loc=ci, scale=0.5))
                row[fk] = f"{v:.4f}".replace(".", ",")
            rows.append(row)

    header_cols = (
        ["Image filenames"] + classes + list(VOLCASH_NUMERIC_FEATURES)
    )
    descriptive = "Particle characterization;" + ";".join([""] * (len(header_cols) - 1))
    sub_descriptive = "main_type_proportions;" + ";".join([""] * (len(header_cols) - 1))
    lines = [descriptive, sub_descriptive, ";".join(header_cols)]
    for r in rows:
        lines.append(";".join(str(r.get(c, "")) for c in header_cols))
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@unittest.skipUnless(_torch_available(), "torch not available")
class TestEnsembleCsv(unittest.TestCase):
    def test_train_load_predict_roundtrip(self) -> None:
        from component_analysis.ml.ensemble import (  # type: ignore[attr-defined]
            load_ensemble,
            predict_ensemble_csv,
            train_ensemble_csv,
        )

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            csv_path = tmp / "fake.csv"
            _make_synthetic_volcash_csv(csv_path, n_per_class=8)

            ens_dir = tmp / "csv_ens"
            seeds = [11, 22]
            out = train_ensemble_csv(
                metadata_csv=csv_path,
                ensemble_dir=ens_dir,
                seeds=seeds,
                epochs=2,
                batch_size=8,
                use_gpu=False,
                device="cpu",
                write_onnx=False,
                use_ema=True,
                lr_schedule="cosine",
                warmup_epochs=1,
                early_stop_patience=2,
                weighted_sampler=False,
                exclude_mixed_samples=True,
            )
            self.assertEqual(out["ensemble_size"], 2)
            self.assertEqual(len(out["members"]), 2)
            self.assertTrue((ens_dir / "ensemble.json").exists())
            self.assertTrue((ens_dir / "member_0").is_dir())
            self.assertTrue((ens_dir / "member_1").is_dir())

            ens = load_ensemble(ens_dir)
            self.assertEqual(len(ens), 2)
            self.assertEqual(ens.arch, "tabular_mlp_v1")
            self.assertEqual(len(ens.classes), 4)

            in_dim = int(ens.members[0].config["in_dim"])
            X = np.random.default_rng(0).standard_normal((7, in_dim)).astype(np.float32)
            probs = predict_ensemble_csv(ens, X, use_temperature=True)
            self.assertEqual(probs.shape, (7, 4))
            row_sums = probs.sum(axis=1)
            self.assertTrue(
                np.allclose(row_sums, 1.0, atol=1e-5),
                f"rows do not sum to 1: {row_sums}",
            )
            # Ensemble probs should be the simple mean of the two members'
            # softmax outputs (verify against manual reproduction).
            import torch

            xt = torch.from_numpy(X)
            manual_probs = None
            for art in ens.members:
                with torch.no_grad():
                    art.model.eval()
                    logits = art.model(xt)
                    t = max(0.5, min(5.0, float(art.calibration["temperature_main"])))
                    p = torch.softmax(logits / t, dim=1).numpy()
                manual_probs = p if manual_probs is None else manual_probs + p
            manual_mean = manual_probs / 2.0
            self.assertLess(float(np.abs(manual_mean - probs).max()), 1e-5)


if __name__ == "__main__":
    unittest.main()
