from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from ml_backend_pipeline import (
    build_ml_dataset_from_classifications,
    predict_classes_from_checkpoint,
    train_classifier_from_dataset,
)


def _make_sample(root: Path, sample_id: str, class_rows: list[tuple[int, str, tuple[slice, slice]]]) -> None:
    h, w = 96, 96
    image = np.zeros((h, w, 3), dtype=np.uint8)
    labels = np.zeros((h, w), dtype=np.int32)
    assignments = []
    for label_id, class_name, (ys, xs) in class_rows:
        labels[ys, xs] = int(label_id)
        if class_name == "crystal":
            image[ys, xs] = (210, 210, 235)
            class_id = 1
        else:
            image[ys, xs] = (230, 120, 120)
            class_id = 2
        assignments.append({"label_id": int(label_id), "class_id": int(class_id), "class_name": class_name})
    image_path = root / f"{sample_id}_img.png"
    mask_path = root / f"{sample_id}_mask.tif"
    cv2.imwrite(str(image_path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(mask_path), labels.astype(np.uint16))
    payload = {
        "image": str(image_path),
        "input_mask": str(mask_path),
        "assignments": assignments,
    }
    (root / f"{sample_id}_classifications.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _torch_available() -> bool:
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401

        return True
    except Exception:
        return False


class TestMLBackendPipeline(unittest.TestCase):
    def test_dataset_builder_writes_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cls_root = tmp / "classification"
            cls_root.mkdir(parents=True, exist_ok=True)
            _make_sample(
                cls_root,
                "S1",
                [
                    (1, "crystal", (slice(10, 22), slice(10, 22))),
                    (2, "lithic", (slice(40, 55), slice(40, 55))),
                ],
            )
            ds_root = tmp / "dataset"
            summary = build_ml_dataset_from_classifications(
                classification_root=cls_root, dataset_root=ds_root, image_size=64
            )
            self.assertTrue((ds_root / "dataset_manifest.json").exists())
            self.assertEqual(summary["total_samples"], 2)
            manifest = json.loads((ds_root / "dataset_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(manifest["records"]), 2)
            self.assertIn("crystal", manifest["classes"])
            self.assertIn("lithic", manifest["classes"])

    @unittest.skipUnless(_torch_available(), "torch/torchvision not available")
    def test_group_split_has_no_sample_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cls_root = tmp / "classification"
            cls_root.mkdir(parents=True, exist_ok=True)
            for i in range(1, 6):
                _make_sample(
                    cls_root,
                    f"S{i}",
                    [
                        (1, "crystal", (slice(8, 22), slice(8, 22))),
                        (2, "lithic", (slice(36, 52), slice(36, 52))),
                    ],
                )
            ds_root = tmp / "dataset"
            summary = build_ml_dataset_from_classifications(
                classification_root=cls_root, dataset_root=ds_root, image_size=64
            )
            run_dir = tmp / "run"
            _ = train_classifier_from_dataset(
                dataset_images_root=Path(summary["dataset_images_root"]),
                run_dir=run_dir,
                epochs=1,
                batch_size=4,
                learning_rate=1e-3,
                use_gpu=False,
                seed=7,
            )
            split = json.loads((run_dir / "split_manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(split["split_hash"])
            train_ids = set(split["train_sample_ids"])
            val_ids = set(split["val_sample_ids"])
            self.assertTrue(train_ids)
            self.assertTrue(val_ids)
            self.assertEqual(set(), train_ids.intersection(val_ids))

    @unittest.skipUnless(_torch_available(), "torch/torchvision not available")
    def test_train_and_inference_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cls_root = tmp / "classification"
            cls_root.mkdir(parents=True, exist_ok=True)
            for i in range(1, 7):
                _make_sample(
                    cls_root,
                    f"S{i}",
                    [
                        (1, "crystal", (slice(8, 24), slice(8, 24))),
                        (2, "lithic", (slice(32, 50), slice(32, 50))),
                    ],
                )
            ds_root = tmp / "dataset"
            summary = build_ml_dataset_from_classifications(
                classification_root=cls_root, dataset_root=ds_root, image_size=64
            )
            run_dir = tmp / "run"
            metrics = train_classifier_from_dataset(
                dataset_images_root=Path(summary["dataset_images_root"]),
                run_dir=run_dir,
                epochs=1,
                batch_size=4,
                learning_rate=1e-3,
                use_gpu=False,
                seed=11,
            )
            ckpt = Path(metrics["checkpoint"])
            self.assertTrue(ckpt.exists())
            # Use one of the source examples for inference shape/schema checks.
            sample_json = json.loads((cls_root / "S1_classifications.json").read_text(encoding="utf-8"))
            payload = predict_classes_from_checkpoint(
                checkpoint_path=ckpt,
                image_path=Path(sample_json["image"]),
                mask_path=Path(sample_json["input_mask"]),
                class_catalog_names=["unlabeled", "crystal", "lithic", "unknown"],
                use_gpu=False,
            )
            self.assertIsNotNone(payload)
            assert payload is not None
            self.assertIn("grain_classes", payload)
            self.assertIn("confidence_threshold", payload)
            self.assertIn("needs_review_labels", payload)
            self.assertIn("confidence_histogram", payload)


if __name__ == "__main__":
    unittest.main()
