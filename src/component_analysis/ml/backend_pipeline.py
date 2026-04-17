from __future__ import annotations

import hashlib
import json
import random
import re
import time
import warnings
from dataclasses import dataclass, field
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
    morph_features: list[float] = field(default_factory=list)
    csv_features: list[float] = field(default_factory=list)
    aux_categorical: list[float] = field(default_factory=list)
    crystal_target: int = -1  # -1 ignored, 0 dark/angular, 1 clear/square-ish
    sample_weight: float = 1.0
    label_source: str = "explicit"  # explicit|inferred_subtype|inferred_appearance
    phi_bin: str = ""  # e.g. phi1phi2 for VolcAsh; empty for other datasets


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


def _to_float(value: object) -> float:
    txt = str(value or "").strip()
    if not txt:
        return 0.0
    txt = txt.replace(",", ".")
    try:
        return float(txt)
    except Exception:
        return 0.0


def _norm_text(value: object) -> str:
    return " ".join(str(value or "").strip().lower().replace("_", " ").split())


def _safe_mask_for_crop(crop_rgb: np.ndarray, local_mask: np.ndarray | None = None) -> np.ndarray:
    if local_mask is not None:
        m = np.asarray(local_mask).astype(bool)
    else:
        # For datasets without explicit segmentation masks, infer foreground from non-black pixels.
        m = np.any(np.asarray(crop_rgb) > 0, axis=2)
    if m.size == 0 or not np.any(m):
        m = np.ones(crop_rgb.shape[:2], dtype=bool)
    return m


def _extract_crop_features(crop_rgb: np.ndarray, local_mask: np.ndarray | None = None) -> list[float]:
    """
    Compute a compact morphology+color descriptor from a particle crop.

    This is intentionally lightweight and shared by both training and inference so the
    model can learn beyond pure RGB textures (e.g., shape + color statistics).
    """
    img = _normalize_to_uint8(crop_rgb)
    mask = _safe_mask_for_crop(img, local_mask=local_mask)
    h, w = img.shape[:2]
    area = float(np.sum(mask))
    area_frac = float(area / max(1.0, float(h * w)))

    ys, xs = np.where(mask)
    if ys.size == 0:
        y0, y1, x0, x1 = 0, h, 0, w
    else:
        y0, y1 = int(np.min(ys)), int(np.max(ys)) + 1
        x0, x1 = int(np.min(xs)), int(np.max(xs)) + 1
    bh = max(1, y1 - y0)
    bw = max(1, x1 - x0)
    bbox_area = float(bh * bw)
    aspect = float(bw / max(1.0, float(bh)))
    fill_ratio = float(area / max(1.0, bbox_area))

    mask_u8 = (mask.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cnt = max(contours, key=cv2.contourArea)
        perimeter = float(cv2.arcLength(cnt, True))
        cnt_area = float(cv2.contourArea(cnt))
        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        convexity = float(cnt_area / max(1e-6, hull_area))
        circularity = float((4.0 * np.pi * cnt_area) / max(1e-6, perimeter * perimeter))
        peri_norm = float(perimeter / max(1.0, np.sqrt(max(cnt_area, 1.0))))
        # Crystal cue: angular shapes approximate to few polygon vertices.
        epsilon = 0.02 * perimeter
        approx = cv2.approxPolyDP(cnt, epsilon, True)
        corner_count = float(len(approx))
        # Rectangularity via min-area rectangle fit.
        if cnt_area > 0:
            _, (rw, rh), _ = cv2.minAreaRect(cnt)
            rect_area = float(rw * rh)
            rectangularity = float(cnt_area / max(1e-6, rect_area))
            elongation = float(max(rw, rh) / max(1e-6, min(rw, rh)))
        else:
            rectangularity = 0.0
            elongation = 1.0
    else:
        convexity = 0.0
        circularity = 0.0
        peri_norm = 0.0
        corner_count = 0.0
        rectangularity = 0.0
        elongation = 1.0

    pix = img[mask]
    rgb_mean = np.mean(pix, axis=0).astype(np.float32)
    rgb_std = np.std(pix, axis=0).astype(np.float32)

    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    hsv_pix = hsv[mask]
    hsv_mean = np.mean(hsv_pix, axis=0).astype(np.float32)
    hsv_std = np.std(hsv_pix, axis=0).astype(np.float32)

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    gray_fg = gray[mask].astype(np.float32)
    gray_std = float(np.std(gray_fg))
    gray_mean = float(np.mean(gray_fg)) if gray_fg.size else 0.0
    lap_var = float(np.var(cv2.Laplacian(gray, cv2.CV_32F)[mask]))

    # Crystal cues derived from appearance:
    # - Reflectivity: bright highlights (plagioclase/transparent crystals).
    # - Darkness: very dark pixel fraction (pyroxene/amphibole/olivine).
    # - Low saturation: crystals typically look monochromatic vs colorful lithics.
    # - Color uniformity: crystals are uniform; lithics/weathered are mottled.
    # - Edge sharpness: crystal boundaries are sharp vs rounded vesicular particles.
    reflectivity = float(np.mean(gray_fg > 200.0)) if gray_fg.size else 0.0
    darkness = float(np.mean(gray_fg < 55.0)) if gray_fg.size else 0.0
    bimodality = float(reflectivity + darkness)  # crystals lean bimodal (clear or dark)
    color_uniformity = float(1.0 - (gray_std / max(1.0, gray_mean + gray_std)))
    sat_vals = hsv_pix[:, 1].astype(np.float32) if hsv_pix.size else np.zeros(1, dtype=np.float32)
    low_sat_frac = float(np.mean(sat_vals < 40.0)) if sat_vals.size else 0.0
    # Edge sharpness via gradient on mask boundary.
    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(sobel_x * sobel_x + sobel_y * sobel_y)
    boundary = cv2.Canny(mask_u8, 40, 120) > 0
    edge_sharpness = float(np.mean(grad_mag[boundary])) if np.any(boundary) else 0.0

    feat = [
        area_frac,
        aspect,
        fill_ratio,
        convexity,
        circularity,
        peri_norm,
        float(rgb_mean[0]),
        float(rgb_mean[1]),
        float(rgb_mean[2]),
        float(rgb_std[0]),
        float(rgb_std[1]),
        float(rgb_std[2]),
        float(hsv_mean[0]),
        float(hsv_mean[1]),
        float(hsv_mean[2]),
        float(hsv_std[0]),
        float(hsv_std[1]),
        float(hsv_std[2]),
        gray_std,
        lap_var,
        # Crystal-specific cues
        corner_count,
        rectangularity,
        elongation,
        reflectivity,
        darkness,
        bimodality,
        color_uniformity,
        low_sat_frac,
        edge_sharpness,
    ]
    return feat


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
                morph_features = _extract_crop_features(crop_rgb=crop, local_mask=local)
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
                        "morph_features": morph_features,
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
            morph_features = _extract_crop_features(crop_rgb=img, local_mask=None)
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
                    "morph_features": morph_features,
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


def build_ml_dataset_from_volcash_metadata(
    image_root: Path,
    metadata_csv: Path,
    dataset_root: Path,
    image_size: int = 128,
    progress_cb: Callable[[int, str], None] | None = None,
    exclude_mixed_samples: bool = True,
    min_confidence_for_hard_label: float = 0.75,
) -> dict:
    """Build trainable dataset from VolcAshDB metadata + image folder.

    The VolcAsh CSV has a 2-line descriptive header and uses ';' as separator
    with decimal commas. We read the third line as columns (header=2).
    """
    try:
        import pandas as pd
    except Exception as exc:
        raise RuntimeError("pandas is required to read VolcAsh metadata CSV.") from exc

    image_root = Path(image_root).expanduser().resolve()
    metadata_csv = Path(metadata_csv).expanduser().resolve()
    if not image_root.exists():
        raise FileNotFoundError(f"Image dataset folder not found: {image_root}")
    if not metadata_csv.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {metadata_csv}")

    dataset_root.mkdir(parents=True, exist_ok=True)
    images_root = dataset_root / "images"
    if images_root.exists():
        import shutil

        shutil.rmtree(images_root)
    images_root.mkdir(parents=True, exist_ok=True)

    if progress_cb is not None:
        progress_cb(2, "Loading VolcAsh metadata CSV...")

    df = pd.read_csv(metadata_csv, sep=";", header=2, dtype=str, encoding="utf-8", low_memory=False)
    needed_cols = {"Image filenames", "altered material", "free crystal", "juvenile", "lithic"}
    missing = [c for c in needed_cols if c not in df.columns]
    if missing:
        raise RuntimeError(
            "VolcAsh metadata is missing required columns: " + ", ".join(sorted(missing))
        )

    # Build a fast filename->path lookup, prioritizing only names referenced by metadata.
    image_exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
    needed_names: set[str] = set()
    for raw in df["Image filenames"].tolist():
        nm = str(raw or "").strip()
        if nm:
            needed_names.add(Path(nm).name)

    if progress_cb is not None:
        progress_cb(4, f"Scanning image folder for metadata filenames ({len(needed_names)} targets)...")

    image_by_name: dict[str, Path] = {}
    scanned_files = 0
    for fp in image_root.rglob("*"):
        if not fp.is_file():
            continue
        if fp.suffix.lower() not in image_exts:
            continue
        scanned_files += 1
        # Keep first hit per filename for deterministic behavior.
        if fp.name in needed_names and fp.name not in image_by_name:
            image_by_name[fp.name] = fp
        if progress_cb is not None and (scanned_files % 1500 == 0):
            matched = len(image_by_name)
            tgt = max(1, len(needed_names))
            pct = min(25, 5 + int(round(20.0 * (matched / float(tgt)))))
            progress_cb(pct, f"Indexing images... matched {matched}/{len(needed_names)} metadata filenames")
        if len(image_by_name) >= len(needed_names):
            break

    if not image_by_name:
        raise RuntimeError(f"No image files found in selected folder: {image_root}")
    if progress_cb is not None:
        progress_cb(26, f"Image index ready ({len(image_by_name)} matched files). Building labeled dataset...")

    main_class_names = ["altered material", "free crystal", "juvenile", "lithic"]
    class_to_index = {c: i for i, c in enumerate(main_class_names)}

    cat_cols = ["sub_type", "color", "edge", "crystallinity", "shape", "weathering_sign", "luster"]
    for c in cat_cols:
        if c not in df.columns:
            df[c] = ""
    # Exclude context/metadata columns; keep only particle shape, texture, color features.
    numeric_exclude = set(
        [
            "Image filenames",
            "volc_name",
            "eruptive_style",
            "volc_lat",
            "volc_lon",
            "afe_date",
            "afe_lat",
            "afe_lon",
            "temperature_lower_bound",
            "temperature_upper_bound",
            "oxygen_fugacity",
            "experiment_duration",
            "instrument",
            "magnification",
            "type",
            "gsLow",
            "gsUp",
            *main_class_names,
            *cat_cols,
        ]
    )
    numeric_cols: list[str] = []
    for col in df.columns:
        if col in numeric_exclude:
            continue
        series_num = df[col].astype(str).str.replace(",", ".", regex=False)
        parsed = np.array([_to_float(x) for x in series_num.tolist()], dtype=np.float32)
        non_empty = np.sum(series_num.str.strip() != "")
        if non_empty > 0 and np.std(parsed) > 0:
            numeric_cols.append(col)
    # Keep the classic 33 descriptors first when present; then append extras.
    preferred = [
        "aspect_rat",
        "circularity_cioni",
        "circularity_dellino",
        "compactness",
        "convexity",
        "elongation",
        "rectangularity",
        "roundness",
        "solidity",
        "asm",
        "contrast",
        "correlation",
        "dissimilarity",
        "energy",
        "homogeneity",
        "blue_mean",
        "blue_std",
        "blue_mode",
        "green_mean",
        "green_std",
        "green_mode",
        "red_mean",
        "red_std",
        "red_mode",
        "hue_mean",
        "hue_std",
        "hue_mode",
        "saturation_mean",
        "saturation_std",
        "saturation_mode",
        "value_mean",
        "value_std",
        "value_mode",
        "hydro_alter_degree",
    ]
    ordered_numeric = [c for c in preferred if c in numeric_cols] + [c for c in numeric_cols if c not in preferred]
    numeric_cols = ordered_numeric

    # Build compact categorical vocabularies for auxiliary features.
    cat_vocabs: dict[str, list[str]] = {}
    for col in cat_cols:
        vals = [_norm_text(v) for v in df[col].tolist()]
        vals = [v for v in vals if v]
        if not vals:
            cat_vocabs[col] = []
            continue
        vc = {}
        for v in vals:
            vc[v] = vc.get(v, 0) + 1
        top = sorted(vc.items(), key=lambda kv: kv[1], reverse=True)[:16]
        cat_vocabs[col] = [k for k, _ in top]

    crystal_dark_tokens = {"pyroxene", "amphibole", "dark", "black"}
    crystal_clear_tokens = {"plagioclase", "olivine", "transparent", "clear", "white"}
    subtype_to_main = {
        "hydrothermally altered material": "altered material",
        "weathered material": "altered material",
        "standard juvenile": "juvenile",
        "coated juvenile particles": "juvenile",
        "standard lithic": "lithic",
        "recycled juvenile particles": "lithic",
        "plagioclase": "free crystal",
        "pyroxene": "free crystal",
        "amphibole": "free crystal",
        "olivine": "free crystal",
        "s-group mineral": "free crystal",
    }

    def _infer_main_class(row_obj: dict) -> tuple[str | None, str, list[float] | None]:
        """Return (class_name, label_source, soft_probs). soft_probs is [p_altered, p_crystal, p_juvenile, p_lithic] or None."""
        scores = {
            "altered material": _to_float(row_obj.get("altered material")),
            "free crystal": _to_float(row_obj.get("free crystal")),
            "juvenile": _to_float(row_obj.get("juvenile")),
            "lithic": _to_float(row_obj.get("lithic")),
        }
        total = sum(scores.values()) or 1.0
        probs = [scores[c] / total for c in main_class_names]
        best_name, best_score = max(scores.items(), key=lambda kv: kv[1])
        if best_score > 0.0:
            # Mixed sample: e.g. 60% juvenile, 40% lithic -> label noise if we pick juvenile
            if exclude_mixed_samples and (best_score / total) < min_confidence_for_hard_label:
                return None, "skipped_mixed", probs
            return best_name, "explicit", probs

        sub = _norm_text(row_obj.get("sub_type", ""))
        if sub in subtype_to_main:
            mapped = subtype_to_main[sub]
            # Mineral sub_types (plagioclase/pyroxene/amphibole/olivine/s-group) are
            # ground-truth crystal labels from the VolcAsh schema, not guesses.
            if mapped == "free crystal":
                return mapped, "explicit_subtype", None
            return mapped, "inferred_subtype", None

        # Appearance fallback: crystals tend to be angular and/or distinctly dark or clear.
        # Relaxed from previous rule (AND of edge+color) to OR with strong cues so we
        # don't discard obvious crystal candidates (e.g. a transparent grain with a
        # slightly irregular outline).
        color_txt = _norm_text(row_obj.get("color", ""))
        edge_txt = _norm_text(row_obj.get("edge", ""))
        luster_txt = _norm_text(row_obj.get("luster", ""))
        cryst_txt = _norm_text(row_obj.get("crystallinity", ""))
        angular_edge = any(t in edge_txt for t in ["angular", "square", "rect", "sharp"])
        crystal_color = any(t in color_txt for t in ["black", "dark", "transparent", "clear", "white", "colorless"])
        vitreous = any(t in luster_txt for t in ["vitreous", "glassy", "metallic"])
        highly_crystalline = any(t in cryst_txt for t in ["hypocrystalline", "holocrystalline", "crystalline"])
        cues = int(angular_edge) + int(crystal_color) + int(vitreous) + int(highly_crystalline)
        if cues >= 2:
            return "free crystal", "inferred_appearance", None

        return None, "skipped", None

    def _infer_crystal_target(row_obj: dict, cls_name: str) -> int:
        if cls_name != "free crystal":
            return -1
        sub = _norm_text(row_obj.get("sub_type", ""))
        color_txt = _norm_text(row_obj.get("color", ""))
        edge_txt = _norm_text(row_obj.get("edge", ""))
        merged = f"{sub} {color_txt} {edge_txt}"
        if any(t in merged for t in crystal_dark_tokens):
            return 0
        if any(t in merged for t in crystal_clear_tokens):
            return 1
        return -1

    def _phi_bin_from_name(name: str) -> str | None:
        m = re.search(r"(phi\d+phi\d+)", str(name).lower())
        return m.group(1) if m else None

    def _sample_code_from_volcash_filename(name: str) -> str:
        """Extract sample_code from VolcAsh filename to prevent train/test leakage.

        Particles from the same physical sample (slide) share a sample_code.
        Example: CIN-11-DB15_1_01_4_215_mf_5x_phi1phi2_LLtrmcn.png -> CIN-11-DB15_1_01
        Pattern: VOLC-DB#_#_##_NUM_NUM_mf_...  (sample_code is before _NUM_NUM_mf)
        """
        stem = str(Path(name).stem)
        # Match _digit_digit_mf or _digit_digits_mf (particle id before _mf_)
        m = re.match(r"^(.+?)_\d+_\d+_mf", stem, re.IGNORECASE)
        if m:
            return m.group(1)
        # Fallback: use full stem (each particle = own sample, no grouping)
        return stem

    counts_by_class: dict[str, int] = {k: 0 for k in main_class_names}
    used_files = 0
    skipped = 0
    skipped_mixed = 0
    missing_images = 0
    inferred_rows = 0
    explicit_rows = 0
    manifest_rows: list[dict[str, str | int]] = []

    rows = df.to_dict(orient="records")
    total_rows = len(rows)
    for idx, row in enumerate(rows, start=1):
        filename = str(row.get("Image filenames", "")).strip()
        if not filename:
            skipped += 1
            continue
        image_path = image_by_name.get(Path(filename).name)
        if image_path is None:
            missing_images += 1
            continue
        cls, label_source, _soft_probs = _infer_main_class(row)
        if cls is None:
            skipped += 1
            if label_source == "skipped_mixed":
                skipped_mixed += 1
            continue
        phi_bin = _phi_bin_from_name(filename)
        if phi_bin is None:
            skipped += 1
            continue
        try:
            img = _normalize_to_uint8(io.imread(str(image_path)))
            if img.ndim != 3 or img.shape[2] < 3:
                skipped += 1
                continue
            morph_features = _extract_crop_features(crop_rgb=img, local_mask=None)
            csv_features = [_to_float(row.get(col, "")) for col in numeric_cols]

            aux_cat: list[float] = []
            for col in cat_cols:
                vocab = cat_vocabs.get(col, [])
                txt = _norm_text(row.get(col, ""))
                if vocab:
                    one_hot = [1.0 if txt == tok else 0.0 for tok in vocab]
                    if txt not in vocab:
                        one_hot.append(1.0)  # unknown bucket
                    else:
                        one_hot.append(0.0)
                    aux_cat.extend(one_hot)
                else:
                    aux_cat.extend([0.0])

            img = cv2.resize(img[..., :3], (int(image_size), int(image_size)), interpolation=cv2.INTER_AREA)
        except Exception:
            skipped += 1
            continue

        cls_dir = images_root / f"{phi_bin}__{cls.replace(' ', '_')}"
        cls_dir.mkdir(parents=True, exist_ok=True)
        out_name = Path(filename).name
        out_path = cls_dir / out_name
        if out_path.exists():
            out_name = (
                f"{Path(filename).stem}_"
                f"{hashlib.sha1(str(image_path).encode('utf-8')).hexdigest()[:8]}"
                f"{Path(filename).suffix.lower()}"
            )
            out_path = cls_dir / out_name
        cv2.imwrite(str(out_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

        counts_by_class[cls] = counts_by_class.get(cls, 0) + 1
        crystal_target = _infer_crystal_target(row, cls_name=cls)
        base_weight = {
            "explicit": 1.0,
            "explicit_subtype": 1.0,  # mineral name = ground-truth crystal label
            "inferred_subtype": 0.75,
            "inferred_appearance": 0.5,
        }.get(label_source, 0.55)
        # Nudge free crystal class upward: it is a minority class that the model
        # systematically under-predicts unless over-sampled at training time.
        class_multiplier = 1.15 if cls == "free crystal" else 1.0
        sample_weight = float(base_weight * class_multiplier)
        if label_source in ("explicit", "explicit_subtype"):
            explicit_rows += 1
        else:
            inferred_rows += 1
        sample_code = _sample_code_from_volcash_filename(filename)
        manifest_rows.append(
            {
                "sample_id": sample_code,
                "class_name": cls,
                "class_index": int(class_to_index[cls]),
                "label_id": 1,
                "crop_path": str(out_path),
                "source_image": str(image_path),
                "source_mask": "",
                "morph_features": morph_features,
                "csv_features": csv_features,
                "aux_categorical": aux_cat,
                "crystal_target": int(crystal_target),
                "sample_weight": float(sample_weight),
                "label_source": str(label_source),
                "phi_bin": str(phi_bin),
            }
        )
        used_files += 1
        if progress_cb is not None and (idx % 100 == 0 or idx == total_rows):
            pct = max(28, min(98, int(round(28 + 70.0 * (idx / max(1, total_rows))))))
            progress_cb(pct, f"Building VolcAsh dataset... {idx}/{total_rows}")

    present_classes = [c for c in main_class_names if counts_by_class.get(c, 0) > 0]
    if len(present_classes) < 2:
        raise RuntimeError(
            "Need at least 2 classes from VolcAsh metadata to train. "
            "Check image root and metadata pairing."
        )

    manifest = {
        "classes": present_classes,
        "class_to_index": {c: i for i, c in enumerate(present_classes)},
        "numeric_feature_columns": list(numeric_cols),
        "categorical_feature_columns": list(cat_cols),
        "categorical_vocabularies": cat_vocabs,
        "crystal_subtype_classes": ["free_crystal_dark", "free_crystal_clear"],
        "records": [],
    }
    for row in manifest_rows:
        cls = str(row["class_name"])
        if cls not in manifest["class_to_index"]:
            continue
        row["class_index"] = int(manifest["class_to_index"][cls])
        manifest["records"].append(row)

    manifest_path = dataset_root / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    summary = {
        "source_type": "volcash_metadata_csv",
        "source_root": str(image_root),
        "metadata_csv": str(metadata_csv),
        "dataset_root": str(dataset_root),
        "dataset_images_root": str(images_root),
        "dataset_manifest": str(manifest_path),
        "metadata_rows": int(total_rows),
        "files_used": int(len(manifest["records"])),
        "files_skipped": int(skipped),
        "files_skipped_mixed": int(skipped_mixed),
        "missing_images": int(missing_images),
        "explicit_rows": int(explicit_rows),
        "inferred_rows": int(inferred_rows),
        "exclude_mixed_samples": bool(exclude_mixed_samples),
        "min_confidence_for_hard_label": float(min_confidence_for_hard_label),
        "total_samples": int(len(manifest["records"])),
        "classes": present_classes,
        "counts_by_class": {k: int(v) for k, v in counts_by_class.items() if k in present_classes},
        "image_size": int(image_size),
        "num_numeric_features": int(len(numeric_cols)),
        "num_aux_categorical_features": int(
            sum((len(v) + 1) if v else 1 for v in cat_vocabs.values())
        ),
    }
    if progress_cb is not None:
        progress_cb(100, "VolcAsh dataset manifest ready.")
    (dataset_root / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def train_classifier_from_dataset(
    dataset_images_root: Path,
    run_dir: Path,
    epochs: int = 20,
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
    train_per_phi_bin: bool = False,
    phi_bin_filter: str | None = None,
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
            morph_features=[
                float(x) for x in (r.get("morph_features", []) or [])
            ],
            csv_features=[float(x) for x in (r.get("csv_features", []) or [])],
            aux_categorical=[float(x) for x in (r.get("aux_categorical", []) or [])],
            crystal_target=int(r.get("crystal_target", -1)),
            sample_weight=float(r.get("sample_weight", 1.0)),
            label_source=str(r.get("label_source", "explicit")),
            phi_bin=str(r.get("phi_bin", "")),
        )
        for r in raw_records
        if Path(str(r.get("crop_path", ""))).exists()
    ]

    if phi_bin_filter:
        records = [r for r in records if r.phi_bin == phi_bin_filter]
        if len(records) < 10:
            raise RuntimeError(
                f"Not enough records for phi_bin={phi_bin_filter!r} ({len(records)}). "
                "Need at least 10 labeled grains per phi bin."
            )

    if train_per_phi_bin and any(r.phi_bin for r in records):
        phi_bins = sorted({r.phi_bin for r in records if r.phi_bin})
        if not phi_bins:
            train_per_phi_bin = False
        else:
            all_metrics: dict[str, dict] = {}
            for pb in phi_bins:
                sub_records = [r for r in records if r.phi_bin == pb]
                if len(sub_records) < 10:
                    if progress_cb:
                        progress_cb(0, f"Skipping phi_bin={pb}: only {len(sub_records)} samples")
                    continue
                sub_run_dir = run_dir / f"phi_bin_{pb}"
                sub_cb = (
                    (lambda pct, msg, _pb=pb: progress_cb(pct, f"[{_pb}] {msg}"))
                    if progress_cb
                    else None
                )
                m = train_classifier_from_dataset(
                    dataset_images_root=dataset_images_root,
                    run_dir=sub_run_dir,
                    epochs=epochs,
                    batch_size=batch_size,
                    learning_rate=learning_rate,
                    use_gpu=use_gpu,
                    progress_cb=sub_cb,
                    seed=seed,
                    val_ratio=val_ratio,
                    weighted_sampler=weighted_sampler,
                    warmup_epochs=warmup_epochs,
                    early_stop_patience=early_stop_patience,
                    confidence_threshold=confidence_threshold,
                    fixed_holdout_samples=fixed_holdout_samples,
                    registry_path=registry_path,
                    train_per_phi_bin=False,
                    phi_bin_filter=pb,
                )
                all_metrics[pb] = m
            return {"per_phi_bin": all_metrics, "phi_bins_trained": list(all_metrics.keys())}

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

    # Build a unified tabular feature vector: crop features + CSV numeric + categorical encoding.
    def _full_feat(row: CropRecord) -> list[float]:
        return list(row.morph_features or []) + list(row.csv_features or []) + list(row.aux_categorical or [])

    crop_feat_dim = int(len(train_records[0].morph_features or [])) if train_records else 0
    csv_feat_dim = int(len(train_records[0].csv_features or [])) if train_records else 0
    aux_feat_dim = int(len(train_records[0].aux_categorical or [])) if train_records else 0
    feature_dims = [len(_full_feat(r)) for r in train_records]
    morph_dim = int(feature_dims[0]) if feature_dims else 0
    use_hybrid = bool(morph_dim > 0 and all(d == morph_dim for d in feature_dims))
    if use_hybrid:
        train_feat_arr = np.asarray([_full_feat(r) for r in train_records], dtype=np.float32)
        feat_mean = train_feat_arr.mean(axis=0)
        feat_std = train_feat_arr.std(axis=0)
        feat_std = np.where(feat_std <= 1e-8, 1.0, feat_std).astype(np.float32)
    else:
        feat_mean = np.zeros((0,), dtype=np.float32)
        feat_std = np.ones((0,), dtype=np.float32)
        morph_dim = 0

    class GrainDataset(Dataset):
        def __init__(self, rows: list[CropRecord], transform):
            self.rows = list(rows)
            self.transform = transform

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, index: int):
            row = self.rows[index]
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="Palette images with Transparency expressed in bytes should be converted to RGBA images",
                    category=UserWarning,
                )
                img = Image.open(row.crop_path)
                if img.mode == "P" and ("transparency" in getattr(img, "info", {})):
                    img = img.convert("RGBA").convert("RGB")
                else:
                    img = img.convert("RGB")
            x = self.transform(img)
            y = int(row.class_index)
            crystal_t = int(row.crystal_target)
            sample_w = float(row.sample_weight)
            feat_raw = _full_feat(row)
            if use_hybrid and morph_dim > 0 and len(feat_raw) == morph_dim:
                f = (np.asarray(feat_raw, dtype=np.float32) - feat_mean) / feat_std
            else:
                f = np.zeros((morph_dim,), dtype=np.float32)
            return x, torch.from_numpy(f.astype(np.float32)), y, crystal_t, sample_w

    train_ds = GrainDataset(train_records, train_transform)
    val_ds = GrainDataset(val_records, val_transform)
    holdout_ds = GrainDataset(holdout_records, val_transform) if holdout_records else None

    train_class_counts = np.zeros(len(classes), dtype=np.int64)
    for row in train_records:
        train_class_counts[int(row.class_index)] += 1
    class_weights_np = 1.0 / np.maximum(train_class_counts.astype(np.float64), 1.0)
    class_weights_np = class_weights_np / max(1e-12, np.mean(class_weights_np))
    # Preserve lithic (often majority): floor weights so no class is over-suppressed.
    class_weights_np = np.maximum(class_weights_np, 0.35)
    class_weights_np = class_weights_np / max(1e-12, np.mean(class_weights_np))

    sampler = None
    if weighted_sampler:
        per_sample_weight = [
            float(class_weights_np[int(r.class_index)] * max(0.05, float(r.sample_weight)))
            for r in train_records
        ]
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

    class _HybridResNet18(nn.Module):
        def __init__(self, num_classes: int, morph_feature_dim: int, hybrid_enabled: bool):
            super().__init__()
            base = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            feat_dim = int(base.fc.in_features)
            base.fc = nn.Identity()
            self.backbone = base
            self.hybrid_enabled = bool(hybrid_enabled and morph_feature_dim > 0)
            self.morph_feature_dim = int(morph_feature_dim if self.hybrid_enabled else 0)
            if self.hybrid_enabled:
                self.morph_branch = nn.Sequential(
                    nn.Linear(self.morph_feature_dim, 128),
                    nn.ReLU(inplace=True),
                    nn.Dropout(0.25),
                    nn.Linear(128, 64),
                    nn.ReLU(inplace=True),
                )
                head_in = feat_dim + 64
            else:
                self.morph_branch = None
                head_in = feat_dim
            self.fusion = nn.Sequential(
                nn.Linear(head_in, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.25),
            )
            self.main_head = nn.Linear(256, int(num_classes))
            self.crystal_head = nn.Linear(256, 2)

        def forward(
            self, x_img: "torch.Tensor", x_feat: "torch.Tensor | None" = None
        ) -> tuple["torch.Tensor", "torch.Tensor"]:
            img_feat = self.backbone(x_img)
            if self.hybrid_enabled:
                if x_feat is None:
                    x_feat = torch.zeros(
                        (x_img.shape[0], self.morph_feature_dim),
                        dtype=img_feat.dtype,
                        device=img_feat.device,
                    )
                morph = self.morph_branch(x_feat)
                z = torch.cat([img_feat, morph], dim=1)
            else:
                z = img_feat
            fused = self.fusion(z)
            return self.main_head(fused), self.crystal_head(fused)

    model = _HybridResNet18(
        num_classes=len(classes),
        morph_feature_dim=morph_dim,
        hybrid_enabled=use_hybrid,
    ).to(device)

    for p in model.parameters():
        p.requires_grad = False
    if hasattr(model, "main_head"):
        for p in model.main_head.parameters():
            p.requires_grad = True
    if hasattr(model, "crystal_head"):
        for p in model.crystal_head.parameters():
            p.requires_grad = True
    if hasattr(model, "fusion"):
        for p in model.fusion.parameters():
            p.requires_grad = True
    if getattr(model, "hybrid_enabled", False) and getattr(model, "morph_branch", None) is not None:
        for p in model.morph_branch.parameters():
            p.requires_grad = True

    class_weight_t = torch.as_tensor(class_weights_np, dtype=torch.float32, device=device)

    def _focal_ce(logits: "torch.Tensor", targets: "torch.Tensor", gamma: float = 1.5) -> "torch.Tensor":
        ce = nn.functional.cross_entropy(logits, targets, weight=class_weight_t, reduction="none")
        pt = torch.exp(-ce)
        return ((1.0 - pt) ** gamma) * ce

    head_params = list(model.main_head.parameters()) + list(model.crystal_head.parameters()) + list(model.fusion.parameters())
    if getattr(model, "hybrid_enabled", False) and getattr(model, "morph_branch", None) is not None:
        head_params = head_params + list(model.morph_branch.parameters())
    head_optimizer = torch.optim.Adam(head_params, lr=float(learning_rate))
    full_optimizer = torch.optim.Adam(model.parameters(), lr=float(learning_rate) * 0.25)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        full_optimizer, mode="max", factor=0.5, patience=2
    )

    def _eval(loader: DataLoader) -> dict:
        model.eval()
        y_true: list[int] = []
        y_pred: list[int] = []
        y_true_cr: list[int] = []
        y_pred_cr: list[int] = []
        probs_main: list[np.ndarray] = []
        with torch.no_grad():
            for x, f, y, crystal_t, _sample_w in loader:
                x = x.to(device)
                f = f.to(device)
                y = y.to(device)
                crystal_t = crystal_t.to(device)
                out_main, out_crystal = model(x, f)
                pred = out_main.argmax(dim=1)
                y_true.extend(y.cpu().numpy().astype(int).tolist())
                y_pred.extend(pred.cpu().numpy().astype(int).tolist())
                probs_main.extend(torch.softmax(out_main, dim=1).cpu().numpy().tolist())
                crystal_mask = crystal_t >= 0
                if torch.any(crystal_mask):
                    cr_true = crystal_t[crystal_mask]
                    cr_pred = out_crystal[crystal_mask].argmax(dim=1)
                    y_true_cr.extend(cr_true.cpu().numpy().astype(int).tolist())
                    y_pred_cr.extend(cr_pred.cpu().numpy().astype(int).tolist())
        cm = _build_confusion(y_true=y_true, y_pred=y_pred, n_classes=len(classes))
        out = _metrics_from_confusion(cm=cm, class_names=classes)
        out["main_confusion_matrix"] = cm.astype(int).tolist()
        if y_true_cr:
            cr_cm = _build_confusion(y_true=y_true_cr, y_pred=y_pred_cr, n_classes=2)
            out["crystal_subtype_metrics"] = _metrics_from_confusion(
                cm=cr_cm, class_names=["free_crystal_dark", "free_crystal_clear"]
            )
            out["crystal_subtype_confusion_matrix"] = cr_cm.astype(int).tolist()
        else:
            out["crystal_subtype_metrics"] = None
            out["crystal_subtype_confusion_matrix"] = [[0, 0], [0, 0]]
        out["raw_probabilities"] = probs_main
        out["raw_targets"] = y_true
        return out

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
        train_main_loss = 0.0
        train_crystal_loss = 0.0
        train_correct = 0
        train_seen = 0
        for x, f, y, crystal_t, sample_w in train_loader:
            x = x.to(device)
            f = f.to(device)
            y = y.to(device)
            crystal_t = crystal_t.to(device)
            sample_w = sample_w.to(device=device, dtype=torch.float32)
            optimizer.zero_grad()
            out_main, out_crystal = model(x, f)
            main_loss = _focal_ce(out_main, y, gamma=1.5) * sample_w
            main_loss = main_loss.mean()
            crystal_mask = crystal_t >= 0
            if torch.any(crystal_mask):
                crystal_loss = nn.functional.cross_entropy(
                    out_crystal[crystal_mask],
                    crystal_t[crystal_mask],
                    reduction="mean",
                )
            else:
                crystal_loss = torch.zeros((), device=device, dtype=torch.float32)
            loss = main_loss + 0.4 * crystal_loss
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item()) * int(x.size(0))
            train_main_loss += float(main_loss.item()) * int(x.size(0))
            train_crystal_loss += float(crystal_loss.item()) * int(x.size(0))
            pred = out_main.argmax(dim=1)
            train_correct += int((pred == y).sum().item())
            train_seen += int(x.size(0))

        train_acc = float(train_correct) / float(max(1, train_seen))
        avg_loss = float(train_loss) / float(max(1, train_seen))
        avg_main_loss = float(train_main_loss) / float(max(1, train_seen))
        avg_crystal_loss = float(train_crystal_loss) / float(max(1, train_seen))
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
                "train_main_loss": avg_main_loss,
                "train_crystal_loss": avg_crystal_loss,
                "train_acc": train_acc,
                "lr": current_lr,
                "val": {k: v for k, v in val_metrics.items() if k not in {"raw_probabilities", "raw_targets"}},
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
                    "arch": "hybrid_resnet18_multitask",
                    "image_size": 128,
                    "normalize_mean": mean,
                    "normalize_std": std,
                    "hybrid_model": bool(use_hybrid),
                    "morph_feature_dim": int(morph_dim),
                    "crop_feature_dim": int(crop_feat_dim),
                    "csv_feature_dim": int(csv_feat_dim),
                    "aux_feature_dim": int(aux_feat_dim),
                    "feature_mean": feat_mean.tolist(),
                    "feature_std": feat_std.tolist(),
                    "crystal_subtype_classes": ["free_crystal_dark", "free_crystal_clear"],
                    "temperature_main": 1.0,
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

    _notify(97, "Calibrating confidence on validation split...")
    final_val_metrics = _eval(val_loader)
    holdout_metrics = _eval(holdout_loader) if holdout_loader is not None else None

    def _ece_brier(targets: list[int], probs: np.ndarray, n_bins: int = 15) -> tuple[float, float]:
        if probs.size == 0 or not targets:
            return 0.0, 0.0
        y = np.asarray(targets, dtype=np.int64)
        conf = np.max(probs, axis=1)
        pred = np.argmax(probs, axis=1)
        correct = (pred == y).astype(np.float64)
        ece = 0.0
        for b in range(n_bins):
            lo = b / n_bins
            hi = (b + 1) / n_bins
            m = (conf >= lo) & (conf < hi) if b < (n_bins - 1) else (conf >= lo) & (conf <= hi)
            if np.any(m):
                ece += float(np.mean(m) * abs(np.mean(correct[m]) - np.mean(conf[m])))
        onehot = np.eye(len(classes), dtype=np.float64)[y]
        brier = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))
        return float(ece), float(brier)

    val_targets = [int(x) for x in final_val_metrics.pop("raw_targets", [])]
    val_probs_raw = np.asarray(final_val_metrics.pop("raw_probabilities", []), dtype=np.float64)
    temp_main = 1.0
    ece_before, brier_before = _ece_brier(val_targets, val_probs_raw)
    ece_after, brier_after = ece_before, brier_before
    if val_probs_raw.size and val_targets:
        logits_raw = np.log(np.clip(val_probs_raw, 1e-8, 1.0))
        logits_t = torch.as_tensor(logits_raw, dtype=torch.float32, device=device)
        targets_t = torch.as_tensor(val_targets, dtype=torch.long, device=device)
        temp_param = torch.nn.Parameter(torch.ones([], dtype=torch.float32, device=device))
        opt_t = torch.optim.LBFGS([temp_param], lr=0.1, max_iter=50)

        def _closure():
            opt_t.zero_grad()
            t = torch.clamp(temp_param, min=0.5, max=5.0)
            loss = nn.functional.cross_entropy(logits_t / t, targets_t)
            loss.backward()
            return loss

        try:
            opt_t.step(_closure)
            temp_main = float(torch.clamp(temp_param.detach(), min=0.5, max=5.0).item())
            probs_cal = torch.softmax(logits_t / float(temp_main), dim=1).detach().cpu().numpy()
            ece_after, brier_after = _ece_brier(val_targets, probs_cal)
        except Exception:
            temp_main = 1.0

    best_ckpt["temperature_main"] = float(temp_main)
    torch.save(best_ckpt, run_dir / "best_model.pt")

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

    holdout_targets: list[int] = []
    holdout_probs_raw = np.zeros((0, len(classes)), dtype=np.float64)
    if holdout_metrics is not None:
        holdout_targets = [int(x) for x in holdout_metrics.pop("raw_targets", [])]
        holdout_probs_raw = np.asarray(holdout_metrics.pop("raw_probabilities", []), dtype=np.float64)

    val_probs_cal = np.zeros((0, len(classes)), dtype=np.float64)
    if val_probs_raw.size:
        logits_raw = np.log(np.clip(val_probs_raw, 1e-8, 1.0))
        val_probs_cal = np.exp(logits_raw / max(1e-6, float(temp_main)))
        val_probs_cal = val_probs_cal / np.clip(np.sum(val_probs_cal, axis=1, keepdims=True), 1e-8, None)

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
        "hybrid_model": bool(use_hybrid),
        "morph_feature_dim": int(morph_dim),
        "best_epoch": int(best_epoch),
        "best_val_macro_f1": float(best_primary),
        "temperature_main": float(temp_main),
        "calibration": {
            "ece_before": float(ece_before),
            "ece_after": float(ece_after),
            "brier_before": float(brier_before),
            "brier_after": float(brier_after),
            "val_samples": int(len(val_targets)),
        },
        "final_val_metrics": final_val_metrics,
        "holdout_metrics": holdout_metrics,
        "main_confusion_matrix_val": final_val_metrics.get("main_confusion_matrix", []),
        "crystal_subtype_confusion_matrix_val": final_val_metrics.get("crystal_subtype_confusion_matrix", []),
        "avg_confidence_val_before": float(np.mean(np.max(val_probs_raw, axis=1))) if val_probs_raw.size else 0.0,
        "avg_confidence_val_after": float(np.mean(np.max(val_probs_cal, axis=1))) if val_probs_cal.size else 0.0,
        "avg_confidence_holdout_before": float(np.mean(np.max(holdout_probs_raw, axis=1)))
        if holdout_probs_raw.size
        else 0.0,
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
        (
            f"Training + calibration complete. Best val macro-F1: {best_primary:.3f} "
            f"(epoch {best_epoch}), temperature={temp_main:.2f}"
        ),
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

    hybrid_enabled = bool(ckpt.get("hybrid_model", False))
    morph_dim = int(ckpt.get("morph_feature_dim", 0))
    # Legacy checkpoints may not record the crop dim; default to 20 (pre-crystal).
    crop_feat_dim_ckpt = int(ckpt.get("crop_feature_dim", 20))
    temperature_main = float(ckpt.get("temperature_main", 1.0))
    crystal_subtype_names = [str(x) for x in ckpt.get("crystal_subtype_classes", ["free_crystal_dark", "free_crystal_clear"])]
    feat_mean = np.asarray(ckpt.get("feature_mean", []), dtype=np.float32)
    feat_std = np.asarray(ckpt.get("feature_std", []), dtype=np.float32)
    if feat_mean.size != morph_dim or feat_std.size != morph_dim:
        morph_dim = 0
        hybrid_enabled = False
        feat_mean = np.zeros((0,), dtype=np.float32)
        feat_std = np.ones((0,), dtype=np.float32)
    else:
        feat_std = np.where(feat_std <= 1e-8, 1.0, feat_std).astype(np.float32)

    class _HybridResNet18(nn.Module):
        def __init__(self, num_classes: int, morph_feature_dim: int, hybrid_enabled_model: bool):
            super().__init__()
            base = models.resnet18(weights=None)
            feat_dim = int(base.fc.in_features)
            base.fc = nn.Identity()
            self.backbone = base
            self.hybrid_enabled = bool(hybrid_enabled_model and morph_feature_dim > 0)
            self.morph_feature_dim = int(morph_feature_dim if self.hybrid_enabled else 0)
            if self.hybrid_enabled:
                self.morph_branch = nn.Sequential(
                    nn.Linear(self.morph_feature_dim, 128),
                    nn.ReLU(inplace=True),
                    nn.Dropout(0.25),
                    nn.Linear(128, 64),
                    nn.ReLU(inplace=True),
                )
                head_in = feat_dim + 64
            else:
                self.morph_branch = None
                head_in = feat_dim
            self.fusion = nn.Sequential(
                nn.Linear(head_in, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.25),
            )
            self.main_head = nn.Linear(256, int(num_classes))
            self.crystal_head = nn.Linear(256, 2)

        def forward(
            self, x_img: "torch.Tensor", x_feat: "torch.Tensor | None" = None
        ) -> tuple["torch.Tensor", "torch.Tensor"]:
            img_feat = self.backbone(x_img)
            if self.hybrid_enabled:
                if x_feat is None:
                    x_feat = torch.zeros(
                        (x_img.shape[0], self.morph_feature_dim),
                        dtype=img_feat.dtype,
                        device=img_feat.device,
                    )
                morph = self.morph_branch(x_feat)
                z = torch.cat([img_feat, morph], dim=1)
            else:
                z = img_feat
            fused = self.fusion(z)
            return self.main_head(fused), self.crystal_head(fused)

    model = _HybridResNet18(
        num_classes=len(model_classes),
        morph_feature_dim=morph_dim,
        hybrid_enabled_model=hybrid_enabled,
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    device = torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")
    model = model.to(device)
    model.eval()

    threshold = (
        float(confidence_threshold)
        if confidence_threshold is not None
        else float(ckpt.get("confidence_threshold", 0.65))
    )
    # Per-class thresholds: minority/hard classes need a lower bar to actually
    # surface a prediction. Free crystal is systematically under-predicted
    # because it is a smaller class and has intra-class variability
    # (dark pyroxene vs. clear plagioclase), so we accept slightly lower
    # confidences before sending to review.
    per_class_threshold_overrides = {
        "free crystal": max(0.45, threshold - 0.15),
        "altered material": max(0.50, threshold - 0.10),
    }
    per_class_threshold: dict[int, float] = {}
    for i, name in enumerate(model_classes):
        key = str(name).strip().lower()
        per_class_threshold[i] = float(per_class_threshold_overrides.get(key, threshold))
    catalog_map = {str(n).strip().lower(): i for i, n in enumerate(class_catalog_names)}
    normalize_mean = np.array(ckpt.get("normalize_mean", DEFAULT_MEAN), dtype=np.float32).reshape((1, 1, 3))
    normalize_std = np.array(ckpt.get("normalize_std", DEFAULT_STD), dtype=np.float32).reshape((1, 1, 3))

    grain_classes = np.zeros(max_lbl + 1, dtype=np.uint8)
    confidences: dict[str, float] = {}
    subtype_suggestions: dict[str, dict[str, float | str]] = {}
    needs_review_labels: list[int] = []
    label_ids = np.unique(labels[labels > 0]).astype(int).tolist()
    if not label_ids:
        return None

    _notify(5, "Running model inference for class suggestions...")
    batch_tensors = []
    batch_features = []
    batch_labels: list[int] = []

    def _crop_label_patch(label_id: int, out_size: int = 128, pad: int = 6) -> tuple[np.ndarray, np.ndarray] | None:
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
        crop_rs = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA)
        mask_rs = cv2.resize(
            (local.astype(np.uint8) * 255),
            (out_size, out_size),
            interpolation=cv2.INTER_NEAREST,
        ) > 0
        return crop_rs, mask_rs

    def _flush_batch() -> None:
        if not batch_tensors:
            return
        x = torch.stack(batch_tensors, dim=0).to(device)
        if morph_dim > 0:
            f = torch.stack(batch_features, dim=0).to(device)
        else:
            f = torch.zeros((x.shape[0], 0), dtype=x.dtype, device=device)
        with torch.no_grad():
            out_main, out_crystal = model(x, f)
            t = max(0.5, min(5.0, float(temperature_main)))
            prob = torch.softmax(out_main / t, dim=1)
            prob_crystal = torch.softmax(out_crystal, dim=1)
            conf, idx = torch.max(prob, dim=1)
        prob_np = prob.cpu().numpy()
        try:
            free_idx = next(
                i for i, n in enumerate(model_classes) if str(n).strip().lower() == "free crystal"
            )
        except StopIteration:
            free_idx = -1
        free_threshold = float(per_class_threshold.get(free_idx, threshold)) if free_idx >= 0 else threshold
        for bi, (li, pidx, cf) in enumerate(zip(batch_labels, idx.cpu().numpy(), conf.cpu().numpy())):
            cf_val = float(cf)
            pidx_i = int(pidx)
            cls_name = model_classes[pidx_i]
            cid = int(catalog_map.get(cls_name, 0))
            cls_threshold = float(per_class_threshold.get(pidx_i, threshold))
            # Free-crystal rescue: if top prediction fails its own threshold,
            # or if free crystal is nearly as confident as the winner, prefer it
            # (this class is systematically under-predicted).
            if free_idx >= 0 and pidx_i != free_idx:
                free_prob = float(prob_np[bi, free_idx])
                top_failed = cf_val < cls_threshold
                very_close = free_prob >= 0.90 * cf_val
                if free_prob >= free_threshold and (top_failed or very_close):
                    pidx_i = free_idx
                    cf_val = free_prob
                    cls_name = model_classes[pidx_i]
                    cid = int(catalog_map.get(cls_name, 0))
                    cls_threshold = free_threshold
            if cf_val < cls_threshold:
                cid = 0
                needs_review_labels.append(int(li))
            grain_classes[int(li)] = np.uint8(cid)
            confidences[str(int(li))] = cf_val
        for bi, li in enumerate(batch_labels):
            subtype_prob = prob_crystal[bi].cpu().numpy().astype(float).tolist()
            subtype_idx = int(np.argmax(subtype_prob)) if subtype_prob else 0
            subtype_suggestions[str(int(li))] = {
                "name": str(crystal_subtype_names[subtype_idx]) if subtype_idx < len(crystal_subtype_names) else "free_crystal_dark",
                "confidence": float(max(subtype_prob) if subtype_prob else 0.0),
                "probs": [float(x) for x in subtype_prob],
            }
        batch_tensors.clear()
        batch_features.clear()
        batch_labels.clear()

    total = len(label_ids)
    for i, lid in enumerate(label_ids, start=1):
        crop_payload = _crop_label_patch(label_id=lid, out_size=128, pad=6)
        if crop_payload is None:
            continue
        crop, local_mask = crop_payload
        x = crop.astype(np.float32) / 255.0
        x = (x - normalize_mean) / normalize_std
        x = np.transpose(x, (2, 0, 1))
        batch_tensors.append(torch.from_numpy(x))
        if morph_dim > 0:
            crop_feat = np.asarray(_extract_crop_features(crop_rgb=crop, local_mask=local_mask), dtype=np.float32)
            raw_feat = np.array(feat_mean, dtype=np.float32, copy=True) if feat_mean.size == morph_dim else np.zeros((morph_dim,), dtype=np.float32)
            # Only overwrite the slots the checkpoint expects to be populated by
            # _extract_crop_features. If the installed code produces MORE features
            # than the checkpoint was trained with, truncate; if it produces fewer,
            # leave the remaining slots at their training-time means.
            n = min(int(crop_feat.size), int(crop_feat_dim_ckpt), int(morph_dim))
            if n > 0:
                raw_feat[:n] = crop_feat[:n]
            f_np = (raw_feat - feat_mean) / feat_std
            batch_features.append(torch.from_numpy(f_np.astype(np.float32)))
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
        "hybrid_model": bool(hybrid_enabled),
        "morph_feature_dim": int(morph_dim),
        "temperature_main": float(temperature_main),
        "catalog_classes": [str(x) for x in class_catalog_names],
        "suggested_count": int(np.sum(grain_classes > 0)),
        "total_labels": int(total),
        "avg_confidence": float(np.mean(conf_values)) if conf_values.size else 0.0,
        "confidences_by_label": confidences,
        "crystal_subtype_suggestions": subtype_suggestions,
        "confidence_threshold": float(threshold),
        "needs_review_labels": needs_review_labels,
        "confidence_histogram": hist,
        "grain_classes": grain_classes,
    }
    return payload
