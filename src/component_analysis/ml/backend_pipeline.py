from __future__ import annotations

import hashlib
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from skimage import io


DEFAULT_MEAN = [0.485, 0.456, 0.406]
DEFAULT_STD = [0.229, 0.224, 0.225]


@dataclass
class CropRecord:
    sample_id: str
    class_name: str
    class_index: int
    label_id: int
    crop_path: str
    source_image: str
    source_mask: str


def _seed_everything(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))


def _normalize_to_uint8(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=-1)
    elif image.ndim == 3 and image.shape[2] > 3:
        image = image[..., :3]
    if image.dtype.kind in {"f"}:
        mx = float(np.nanmax(image)) if image.size else 1.0
        if mx <= 1.0:
            image = image * 255.0
    return np.clip(image, 0, 255).astype(np.uint8)


def _split_grouped(
    records: list[CropRecord],
    val_ratio: float,
    seed: int,
    fixed_holdout_groups: set[str] | None = None,
) -> tuple[list[CropRecord], list[CropRecord], list[CropRecord], dict]:
    fixed_holdout_groups = fixed_holdout_groups or set()
    grouped: dict[str, list[CropRecord]] = {}
    for rec in records:
        grouped.setdefault(rec.sample_id, []).append(rec)

    holdout: list[CropRecord] = []
    candidate_groups: list[str] = []
    for sid, items in grouped.items():
        if sid in fixed_holdout_groups:
            holdout.extend(items)
        else:
            candidate_groups.append(sid)
    candidate_groups = sorted(candidate_groups)
    holdout_relaxed = False
    if not candidate_groups and holdout:
        # A stale fixed holdout can block training entirely on small datasets.
        # Relax it so we can still train from already-labeled examples.
        holdout = []
        candidate_groups = sorted(grouped.keys())
        holdout_relaxed = True

    rng = random.Random(int(seed))
    rng.shuffle(candidate_groups)
    if len(candidate_groups) <= 1:
        val_groups = set(candidate_groups)
    else:
        val_n = max(1, int(round(len(candidate_groups) * float(val_ratio))))
        val_n = min(val_n, len(candidate_groups) - 1)
        val_groups = set(candidate_groups[:val_n])

    train: list[CropRecord] = []
    val: list[CropRecord] = []
    for sid in candidate_groups:
        target = val if sid in val_groups else train
        target.extend(grouped[sid])

    split_strategy = "grouped"
    if (not train or not val) and (len(train) + len(val) >= 2):
        # Fallback for tiny datasets (e.g., only one sample_id folder): split
        # at crop level to avoid empty train/val partitions.
        candidate_records = list(train) + list(val)
        rng.shuffle(candidate_records)
        val_n = max(1, int(round(len(candidate_records) * float(val_ratio))))
        val_n = min(val_n, len(candidate_records) - 1)
        val = list(candidate_records[:val_n])
        train = list(candidate_records[val_n:])
        split_strategy = "record_fallback"

    split_rows: list[dict[str, str | int]] = []
    for rec in train:
        split_rows.append({"crop_path": rec.crop_path, "sample_id": rec.sample_id, "split": "train"})
    for rec in val:
        split_rows.append({"crop_path": rec.crop_path, "sample_id": rec.sample_id, "split": "val"})
    for rec in holdout:
        split_rows.append({"crop_path": rec.crop_path, "sample_id": rec.sample_id, "split": "holdout"})
    split_rows = sorted(split_rows, key=lambda r: str(r["crop_path"]))
    split_hash = hashlib.sha256(
        json.dumps(split_rows, ensure_ascii=True, sort_keys=True).encode("utf-8")
    ).hexdigest()

    meta = {
        "split_strategy": split_strategy,
        "holdout_relaxed": bool(holdout_relaxed),
        "num_groups_total": int(len(grouped)),
        "num_groups_train": int(len({r.sample_id for r in train})),
        "num_groups_val": int(len({r.sample_id for r in val})),
        "num_groups_holdout": int(len({r.sample_id for r in holdout})),
        "split_hash": split_hash,
        "rows": split_rows,
    }
    return train, val, holdout, meta


def _build_confusion(y_true: list[int], y_pred: list[int], n_classes: int) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for yt, yp in zip(y_true, y_pred):
        if 0 <= yt < n_classes and 0 <= yp < n_classes:
            cm[int(yt), int(yp)] += 1
    return cm


def _metrics_from_confusion(cm: np.ndarray, class_names: list[str]) -> dict:
    n_classes = int(cm.shape[0])
    per_class: dict[str, dict[str, float | int]] = {}
    f1s: list[float] = []
    recalls: list[float] = []
    supports: list[int] = []
    total = int(np.sum(cm))
    correct = int(np.trace(cm))
    for i in range(n_classes):
        tp = int(cm[i, i])
        fp = int(np.sum(cm[:, i]) - tp)
        fn = int(np.sum(cm[i, :]) - tp)
        support = int(np.sum(cm[i, :]))
        precision = float(tp / max(1, tp + fp))
        recall = float(tp / max(1, tp + fn))
        f1 = float(2.0 * precision * recall / max(1e-12, precision + recall))
        f1s.append(f1)
        recalls.append(recall)
        supports.append(support)
        per_class[class_names[i]] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    weighted_f1 = float(
        np.sum(np.asarray(f1s, dtype=np.float64) * np.asarray(supports, dtype=np.float64))
        / max(1.0, float(np.sum(supports)))
    )
    balanced_acc = float(np.mean(recalls)) if recalls else 0.0
    accuracy = float(correct / max(1, total))
    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "balanced_accuracy": balanced_acc,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def build_ml_dataset_from_classifications(
    classification_root: Path,
    dataset_root: Path,
    image_size: int = 128,
    sync_artifact_cb: Callable[..., object] | None = None,
    model_version: str = "unknown",
) -> dict:
    if not classification_root.exists():
        raise FileNotFoundError(f"Classification folder not found: {classification_root}")

    dataset_root.mkdir(parents=True, exist_ok=True)
    images_root = dataset_root / "images"
    if images_root.exists():
        import shutil

        shutil.rmtree(images_root)
    images_root.mkdir(parents=True, exist_ok=True)

    json_files = sorted(classification_root.rglob("*_classifications.json"))
    if not json_files:
        raise RuntimeError("No classification JSON files found. Save classifications first.")

    counts_by_class: dict[str, int] = {}
    used_files = 0
    skipped = 0
    pad = 6
    manifest_rows: list[dict[str, str | int]] = []
    class_to_index: dict[str, int] = {}

    for js in json_files:
        try:
            payload = json.loads(js.read_text(encoding="utf-8"))
            image_path = Path(str(payload.get("image", "")))
            mask_path = Path(str(payload.get("input_mask", "")))
            assignments = payload.get("assignments", [])
            if not image_path.exists() or not mask_path.exists() or not assignments:
                skipped += 1
                continue
            img = _normalize_to_uint8(io.imread(str(image_path)))
            labels = np.squeeze(io.imread(str(mask_path)))
            if labels.ndim != 2:
                skipped += 1
                continue

            sample_id = js.stem.replace("_classifications", "")
            wrote_one = False
            for row in assignments:
                class_id = int(row.get("class_id", 0))
                class_name = str(row.get("class_name", "unlabeled")).strip().lower()
                label_id = int(row.get("label_id", 0))
                if class_id <= 0 or class_name == "unlabeled" or label_id <= 0:
                    continue
                ys, xs = np.where(labels == label_id)
                if ys.size == 0:
                    continue
                y0 = max(0, int(ys.min()) - pad)
                y1 = min(labels.shape[0], int(ys.max()) + 1 + pad)
                x0 = max(0, int(xs.min()) - pad)
                x1 = min(labels.shape[1], int(xs.max()) + 1 + pad)
                crop = img[y0:y1, x0:x1].copy()
                local = labels[y0:y1, x0:x1] == label_id
                crop[~local] = 0
                crop = cv2.resize(crop, (image_size, image_size), interpolation=cv2.INTER_AREA)

                cls_dir = images_root / class_name
                cls_dir.mkdir(parents=True, exist_ok=True)
                out_name = f"{sample_id}_lbl{label_id:05d}.png"
                crop_out = cls_dir / out_name
                cv2.imwrite(str(crop_out), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
                if sync_artifact_cb is not None:
                    sync_artifact_cb(
                        local_path=crop_out,
                        sample_id=sample_id,
                        category="crops",
                        segment_id=label_id,
                        user_label=class_name,
                        model_version=model_version,
                    )
                if class_name not in class_to_index:
                    class_to_index[class_name] = len(class_to_index)
                counts_by_class[class_name] = counts_by_class.get(class_name, 0) + 1
                manifest_rows.append(
                    {
                        "sample_id": sample_id,
                        "class_name": class_name,
                        "class_index": int(class_to_index[class_name]),
                        "label_id": int(label_id),
                        "crop_path": str(crop_out),
                        "source_image": str(image_path),
                        "source_mask": str(mask_path),
                    }
                )
                wrote_one = True
            if wrote_one:
                used_files += 1
        except Exception:
            skipped += 1

    class_names = sorted(counts_by_class.keys())
    if len(class_names) < 2:
        raise RuntimeError(
            "Need at least 2 labeled classes to train. "
            "Please classify grains in at least two rock types."
        )

    class_to_index = {name: i for i, name in enumerate(class_names)}
    for row in manifest_rows:
        row["class_index"] = int(class_to_index[str(row["class_name"])])

    manifest = {
        "classes": class_names,
        "class_to_index": class_to_index,
        "records": manifest_rows,
    }
    manifest_path = dataset_root / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    summary = {
        "classification_root": str(classification_root),
        "dataset_root": str(dataset_root),
        "dataset_images_root": str(images_root),
        "dataset_manifest": str(manifest_path),
        "classification_files_used": used_files,
        "classification_files_skipped": skipped,
        "total_samples": int(len(manifest_rows)),
        "classes": class_names,
        "counts_by_class": counts_by_class,
        "image_size": int(image_size),
    }
    (dataset_root / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def build_ml_dataset_from_labeled_images(
    image_root: Path,
    dataset_root: Path,
    image_size: int = 128,
    label_extractor: Callable[[Path], str | None] | None = None,
    progress_cb: Callable[[int, str], None] | None = None,
) -> dict:
    """Build a trainable dataset from flat image files with labels in filenames.

    Default label convention: final underscore token in filename stem.
    Example: "sample_001_AHh.png" -> class "ahh".
    """
    image_root = Path(image_root).expanduser().resolve()
    if not image_root.exists():
        raise FileNotFoundError(f"Image dataset folder not found: {image_root}")

    dataset_root.mkdir(parents=True, exist_ok=True)
    images_root = dataset_root / "images"
    if images_root.exists():
        import shutil

        shutil.rmtree(images_root)
    images_root.mkdir(parents=True, exist_ok=True)

    def _default_extract_label(fp: Path) -> str | None:
        token = fp.stem.split("_")[-1].strip().lower()
        token = "".join(ch if (ch.isalnum() or ch in {"-", "_"}) else "_" for ch in token).strip("_")
        return token or None

    extract = label_extractor or _default_extract_label
    image_exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
    files = sorted(p for p in image_root.rglob("*") if p.is_file() and p.suffix.lower() in image_exts)
    if not files:
        raise RuntimeError("No image files found in selected folder.")
    total_files = len(files)
    if progress_cb is not None:
        progress_cb(2, f"Preparing external dataset ({total_files} image files found)...")

    counts_by_class: dict[str, int] = {}
    used_files = 0
    skipped = 0
    manifest_rows: list[dict[str, str | int]] = []
    class_to_index: dict[str, int] = {}

    for idx, fp in enumerate(files, start=1):
        try:
            cls = extract(fp)
            cls = str(cls or "").strip().lower()
            if not cls:
                skipped += 1
                continue
            img = _normalize_to_uint8(io.imread(str(fp)))
            if img.ndim != 3 or img.shape[2] < 3:
                skipped += 1
                continue
            img = cv2.resize(img[..., :3], (int(image_size), int(image_size)), interpolation=cv2.INTER_AREA)
            cls_dir = images_root / cls
            cls_dir.mkdir(parents=True, exist_ok=True)
            out_name = fp.name
            out_path = cls_dir / out_name
            if out_path.exists():
                out_name = f"{fp.stem}_{hashlib.sha1(str(fp).encode('utf-8')).hexdigest()[:8]}{fp.suffix.lower()}"
                out_path = cls_dir / out_name
            cv2.imwrite(str(out_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

            if cls not in class_to_index:
                class_to_index[cls] = len(class_to_index)
            counts_by_class[cls] = counts_by_class.get(cls, 0) + 1
            manifest_rows.append(
                {
                    "sample_id": str(fp.stem),
                    "class_name": cls,
                    "class_index": int(class_to_index[cls]),
                    "label_id": 1,
                    "crop_path": str(out_path),
                    "source_image": str(fp),
                    "source_mask": "",
                }
            )
            used_files += 1
        except Exception:
            skipped += 1
        if progress_cb is not None and (idx % 25 == 0 or idx == total_files):
            pct = max(2, min(98, int(round(2 + 96.0 * (idx / max(1, total_files))))))
            progress_cb(
                pct,
                f"Building dataset from external images... {idx}/{total_files}",
            )

    class_names = sorted(counts_by_class.keys())
    if len(class_names) < 2:
        raise RuntimeError("Need at least 2 classes in external dataset to train.")

    class_to_index = {name: i for i, name in enumerate(class_names)}
    for row in manifest_rows:
        row["class_index"] = int(class_to_index[str(row["class_name"])])

    manifest = {
        "classes": class_names,
        "class_to_index": class_to_index,
        "records": manifest_rows,
    }
    manifest_path = dataset_root / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    summary = {
        "source_type": "external_labeled_images",
        "source_root": str(image_root),
        "dataset_root": str(dataset_root),
        "dataset_images_root": str(images_root),
        "dataset_manifest": str(manifest_path),
        "files_used": int(used_files),
        "files_skipped": int(skipped),
        "total_samples": int(len(manifest_rows)),
        "classes": class_names,
        "counts_by_class": counts_by_class,
        "image_size": int(image_size),
    }
    if progress_cb is not None:
        progress_cb(100, "External dataset manifest ready.")
    (dataset_root / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def train_classifier_from_dataset(
    dataset_images_root: Path,
    run_dir: Path,
    epochs: int = 8,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    use_gpu: bool = True,
    progress_cb: Callable[[int, str], None] | None = None,
    seed: int = 42,
    val_ratio: float = 0.2,
    weighted_sampler: bool = True,
    warmup_epochs: int = 2,
    early_stop_patience: int = 5,
    confidence_threshold: float = 0.65,
    fixed_holdout_samples: set[str] | None = None,
    registry_path: Path | None = None,
) -> dict:
    try:
        import torch
        import torch.nn as nn
        from PIL import Image
        from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
        from torchvision import models, transforms
    except Exception as exc:
        raise RuntimeError(
            "Training backend requires torch + torchvision. "
            "Install them in this environment before training."
        ) from exc

    def _notify(pct: int, msg: str) -> None:
        if progress_cb:
            progress_cb(int(pct), str(msg))

    _seed_everything(seed)
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass

    dataset_images_root = Path(dataset_images_root)
    manifest_path = dataset_images_root.parent / "dataset_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Dataset manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    classes = [str(x) for x in manifest.get("classes", [])]
    raw_records = manifest.get("records", [])
    records: list[CropRecord] = [
        CropRecord(
            sample_id=str(r["sample_id"]),
            class_name=str(r["class_name"]),
            class_index=int(r["class_index"]),
            label_id=int(r["label_id"]),
            crop_path=str(r["crop_path"]),
            source_image=str(r["source_image"]),
            source_mask=str(r["source_mask"]),
        )
        for r in raw_records
        if Path(str(r.get("crop_path", ""))).exists()
    ]

    if len(classes) < 2:
        raise RuntimeError("Need at least two classes to train.")
    if len(records) < 10:
        raise RuntimeError("Not enough labeled grains to train. Label at least ~10 grains.")

    train_records, val_records, holdout_records, split_meta = _split_grouped(
        records=records,
        val_ratio=float(val_ratio),
        seed=int(seed),
        fixed_holdout_groups=fixed_holdout_samples,
    )
    if not train_records or not val_records:
        raise RuntimeError("Grouped split produced an empty train or val set.")

    mean = list(DEFAULT_MEAN)
    std = list(DEFAULT_STD)
    train_transform = transforms.Compose(
        [
            transforms.Resize((160, 160)),
            transforms.RandomResizedCrop(128, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.25),
            transforms.RandomApply(
                [transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.02)],
                p=0.35,
            ),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.12),
            transforms.RandomRotation(degrees=12),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    val_transform = transforms.Compose(
        [
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    class GrainDataset(Dataset):
        def __init__(self, rows: list[CropRecord], transform):
            self.rows = list(rows)
            self.transform = transform

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, index: int):
            row = self.rows[index]
            img = Image.open(row.crop_path).convert("RGB")
            x = self.transform(img)
            y = int(row.class_index)
            return x, y

    train_ds = GrainDataset(train_records, train_transform)
    val_ds = GrainDataset(val_records, val_transform)
    holdout_ds = GrainDataset(holdout_records, val_transform) if holdout_records else None

    train_class_counts = np.zeros(len(classes), dtype=np.int64)
    for row in train_records:
        train_class_counts[int(row.class_index)] += 1
    class_weights_np = 1.0 / np.maximum(train_class_counts.astype(np.float64), 1.0)
    class_weights_np = class_weights_np / max(1e-12, np.mean(class_weights_np))

    sampler = None
    if weighted_sampler:
        per_sample_weight = [float(class_weights_np[int(r.class_index)]) for r in train_records]
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(per_sample_weight, dtype=torch.double),
            num_samples=len(per_sample_weight),
            replacement=True,
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=int(batch_size),
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=0,
    )
    val_loader = DataLoader(val_ds, batch_size=int(batch_size), shuffle=False, num_workers=0)
    holdout_loader = (
        DataLoader(holdout_ds, batch_size=int(batch_size), shuffle=False, num_workers=0)
        if holdout_ds is not None
        else None
    )

    device = torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")
    _notify(5, f"Training on device: {device}")

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model = model.to(device)

    for p in model.parameters():
        p.requires_grad = False
    for p in model.fc.parameters():
        p.requires_grad = True

    criterion = nn.CrossEntropyLoss(
        weight=torch.as_tensor(class_weights_np, dtype=torch.float32, device=device)
    )
    head_optimizer = torch.optim.Adam(model.fc.parameters(), lr=float(learning_rate))
    full_optimizer = torch.optim.Adam(model.parameters(), lr=float(learning_rate) * 0.25)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        full_optimizer, mode="max", factor=0.5, patience=2
    )

    def _eval(loader: DataLoader) -> dict:
        model.eval()
        y_true: list[int] = []
        y_pred: list[int] = []
        with torch.no_grad():
            for x, y in loader:
                x = x.to(device)
                y = y.to(device)
                out = model(x)
                pred = out.argmax(dim=1)
                y_true.extend(y.cpu().numpy().astype(int).tolist())
                y_pred.extend(pred.cpu().numpy().astype(int).tolist())
        cm = _build_confusion(y_true=y_true, y_pred=y_pred, n_classes=len(classes))
        return _metrics_from_confusion(cm=cm, class_names=classes)

    run_dir.mkdir(parents=True, exist_ok=True)
    best_primary = -1.0
    best_epoch = 0
    wait = 0
    history: list[dict[str, float | int | dict]] = []

    _notify(10, "Starting training...")
    for epoch in range(1, int(epochs) + 1):
        if epoch == int(warmup_epochs) + 1:
            for p in model.parameters():
                p.requires_grad = True
        optimizer = head_optimizer if epoch <= int(warmup_epochs) else full_optimizer

        model.train()
        train_loss = 0.0
        train_correct = 0
        train_seen = 0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item()) * int(x.size(0))
            pred = out.argmax(dim=1)
            train_correct += int((pred == y).sum().item())
            train_seen += int(x.size(0))

        train_acc = float(train_correct) / float(max(1, train_seen))
        avg_loss = float(train_loss) / float(max(1, train_seen))
        val_metrics = _eval(val_loader)
        primary = float(val_metrics["macro_f1"])
        if epoch > int(warmup_epochs):
            scheduler.step(primary)
        current_lr = (
            float(full_optimizer.param_groups[0]["lr"])
            if epoch > int(warmup_epochs)
            else float(head_optimizer.param_groups[0]["lr"])
        )

        history.append(
            {
                "epoch": int(epoch),
                "train_loss": avg_loss,
                "train_acc": train_acc,
                "lr": current_lr,
                "val": val_metrics,
            }
        )
        _notify(
            10 + int(85 * (epoch / max(1, epochs))),
            (
                f"Epoch {epoch}/{epochs} | loss={avg_loss:.4f} | "
                f"train_acc={train_acc:.3f} | val_macro_f1={primary:.3f} | "
                f"val_acc={float(val_metrics['accuracy']):.3f}"
            ),
        )

        if primary > best_primary:
            best_primary = primary
            best_epoch = int(epoch)
            wait = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": classes,
                    "arch": "resnet18",
                    "image_size": 128,
                    "normalize_mean": mean,
                    "normalize_std": std,
                    "confidence_threshold": float(confidence_threshold),
                    "best_val_macro_f1": float(best_primary),
                    "best_epoch": int(best_epoch),
                    "seed": int(seed),
                },
                run_dir / "best_model.pt",
            )
        else:
            wait += 1
            if wait >= int(early_stop_patience):
                _notify(
                    96,
                    f"Early stopping at epoch {epoch}. Best val macro-F1={best_primary:.3f}",
                )
                break

    best_ckpt = torch.load(str(run_dir / "best_model.pt"), map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.eval()

    final_val_metrics = _eval(val_loader)
    holdout_metrics = _eval(holdout_loader) if holdout_loader is not None else None

    split_manifest = {
        "train_sample_ids": sorted({r.sample_id for r in train_records}),
        "val_sample_ids": sorted({r.sample_id for r in val_records}),
        "holdout_sample_ids": sorted({r.sample_id for r in holdout_records}),
        "split_strategy": str(split_meta.get("split_strategy", "grouped")),
        "holdout_relaxed": bool(split_meta.get("holdout_relaxed", False)),
        "rows": split_meta["rows"],
        "split_hash": split_meta["split_hash"],
    }
    (run_dir / "split_manifest.json").write_text(
        json.dumps(split_manifest, indent=2), encoding="utf-8"
    )

    metrics = {
        "epochs_requested": int(epochs),
        "epochs_ran": int(len(history)),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "device": str(device),
        "num_classes": int(len(classes)),
        "classes": classes,
        "num_samples_total": int(len(records)),
        "num_samples_train": int(len(train_records)),
        "num_samples_val": int(len(val_records)),
        "num_samples_holdout": int(len(holdout_records)),
        "split_strategy": str(split_meta.get("split_strategy", "grouped")),
        "holdout_relaxed": bool(split_meta.get("holdout_relaxed", False)),
        "class_distribution_train": {
            classes[i]: int(train_class_counts[i]) for i in range(len(classes))
        },
        "class_weights_train": {
            classes[i]: float(class_weights_np[i]) for i in range(len(classes))
        },
        "weighted_sampler": bool(weighted_sampler),
        "best_epoch": int(best_epoch),
        "best_val_macro_f1": float(best_primary),
        "final_val_metrics": final_val_metrics,
        "holdout_metrics": holdout_metrics,
        "split_hash": split_meta["split_hash"],
        "seed": int(seed),
        "history": history,
        "checkpoint": str(run_dir / "best_model.pt"),
        "config": {
            "val_ratio": float(val_ratio),
            "warmup_epochs": int(warmup_epochs),
            "early_stop_patience": int(early_stop_patience),
            "confidence_threshold": float(confidence_threshold),
            "normalize_mean": mean,
            "normalize_std": std,
        },
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    if registry_path is not None:
        registry_path = Path(registry_path)
        registry_path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "run_dir": str(run_dir),
            "split_hash": str(split_meta["split_hash"]),
            "best_val_macro_f1": float(best_primary),
            "val_accuracy": float(final_val_metrics["accuracy"]),
            "num_samples_train": int(len(train_records)),
            "num_samples_val": int(len(val_records)),
            "num_samples_holdout": int(len(holdout_records)),
            "classes": classes,
        }
        with registry_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=True) + "\n")

    _notify(
        100,
        f"Training complete. Best val macro-F1: {best_primary:.3f} (epoch {best_epoch})",
    )
    return metrics


def predict_classes_from_checkpoint(
    checkpoint_path: Path,
    image_path: Path,
    mask_path: Path,
    class_catalog_names: list[str],
    use_gpu: bool = True,
    progress_cb: Callable[[int, str], None] | None = None,
    confidence_threshold: float | None = None,
) -> dict | None:
    try:
        import torch
        import torch.nn as nn
        from torchvision import models
    except Exception:
        return None

    def _notify(pct: int, msg: str) -> None:
        if progress_cb:
            progress_cb(int(pct), str(msg))

    labels = np.squeeze(io.imread(str(mask_path)))
    if labels.ndim != 2:
        return None
    labels = labels.astype(np.int32, copy=False)
    max_lbl = int(labels.max())
    if max_lbl <= 0:
        return None

    img = _normalize_to_uint8(io.imread(str(image_path)))
    ckpt = torch.load(str(checkpoint_path), map_location="cpu")
    model_classes = [str(x).strip().lower() for x in ckpt.get("classes", [])]
    if len(model_classes) < 2:
        return None

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(model_classes))
    model.load_state_dict(ckpt["model_state_dict"])
    device = torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")
    model = model.to(device)
    model.eval()

    threshold = (
        float(confidence_threshold)
        if confidence_threshold is not None
        else float(ckpt.get("confidence_threshold", 0.65))
    )
    catalog_map = {str(n).strip().lower(): i for i, n in enumerate(class_catalog_names)}
    normalize_mean = np.array(ckpt.get("normalize_mean", DEFAULT_MEAN), dtype=np.float32).reshape(1, 1, 3)
    normalize_std = np.array(ckpt.get("normalize_std", DEFAULT_STD), dtype=np.float32).reshape(1, 1, 3)

    grain_classes = np.zeros(max_lbl + 1, dtype=np.uint8)
    confidences: dict[str, float] = {}
    needs_review_labels: list[int] = []
    label_ids = np.unique(labels[labels > 0]).astype(int).tolist()
    if not label_ids:
        return None

    _notify(5, "Running model inference for class suggestions...")
    batch_tensors = []
    batch_labels: list[int] = []

    def _crop_label_patch(label_id: int, out_size: int = 128, pad: int = 6) -> np.ndarray | None:
        ys, xs = np.where(labels == int(label_id))
        if ys.size == 0:
            return None
        y0 = max(0, int(ys.min()) - pad)
        y1 = min(labels.shape[0], int(ys.max()) + 1 + pad)
        x0 = max(0, int(xs.min()) - pad)
        x1 = min(labels.shape[1], int(xs.max()) + 1 + pad)
        crop = img[y0:y1, x0:x1].copy()
        local = labels[y0:y1, x0:x1] == int(label_id)
        crop[~local] = 0
        return cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA)

    def _flush_batch() -> None:
        if not batch_tensors:
            return
        x = torch.stack(batch_tensors, dim=0).to(device)
        with torch.no_grad():
            out = model(x)
            prob = torch.softmax(out, dim=1)
            conf, idx = torch.max(prob, dim=1)
        for li, pidx, cf in zip(batch_labels, idx.cpu().numpy(), conf.cpu().numpy()):
            cf_val = float(cf)
            cls_name = model_classes[int(pidx)]
            cid = int(catalog_map.get(cls_name, 0))
            if cf_val < threshold:
                cid = 0
                needs_review_labels.append(int(li))
            grain_classes[int(li)] = np.uint8(cid)
            confidences[str(int(li))] = cf_val
        batch_tensors.clear()
        batch_labels.clear()

    total = len(label_ids)
    for i, lid in enumerate(label_ids, start=1):
        crop = _crop_label_patch(label_id=lid, out_size=128, pad=6)
        if crop is None:
            continue
        x = crop.astype(np.float32) / 255.0
        x = (x - normalize_mean) / normalize_std
        x = np.transpose(x, (2, 0, 1))
        batch_tensors.append(torch.from_numpy(x))
        batch_labels.append(int(lid))
        if len(batch_tensors) >= 64:
            _flush_batch()
        if i % 50 == 0 or i == total:
            _notify(5 + int(90 * (i / max(1, total))), f"Classifying grains... {i}/{total}")
    _flush_batch()

    conf_values = np.asarray(list(confidences.values()), dtype=np.float32)
    if conf_values.size:
        hist_counts, hist_bins = np.histogram(conf_values, bins=10, range=(0.0, 1.0))
        hist = {"bins": [float(x) for x in hist_bins.tolist()], "counts": [int(x) for x in hist_counts.tolist()]}
    else:
        hist = {"bins": [], "counts": []}

    payload = {
        "model_checkpoint": str(checkpoint_path),
        "model_classes": model_classes,
        "catalog_classes": [str(x) for x in class_catalog_names],
        "suggested_count": int(np.sum(grain_classes > 0)),
        "total_labels": int(total),
        "avg_confidence": float(np.mean(conf_values)) if conf_values.size else 0.0,
        "confidences_by_label": confidences,
        "confidence_threshold": float(threshold),
        "needs_review_labels": needs_review_labels,
        "confidence_histogram": hist,
        "grain_classes": grain_classes,
    }
    return payload
