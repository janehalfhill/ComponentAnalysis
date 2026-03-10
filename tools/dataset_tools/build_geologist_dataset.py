from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from skimage import io
from skimage.measure import regionprops
from skimage.transform import resize


def _to_uint8_rgb(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        image = np.stack([image, image, image], axis=-1)
    elif image.ndim == 3 and image.shape[2] > 3:
        image = image[..., :3]
    if image.dtype == np.uint8:
        return image
    arr = image.astype(np.float32)
    lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
    if hi > lo:
        arr = (arr - lo) / (hi - lo) * 255.0
    return np.clip(arr, 0, 255).astype(np.uint8)


def _square_crop_bounds(minr: int, minc: int, maxr: int, maxc: int, h: int, w: int, pad: int) -> tuple[int, int, int, int]:
    minr = max(0, minr - pad)
    minc = max(0, minc - pad)
    maxr = min(h, maxr + pad)
    maxc = min(w, maxc + pad)
    ch = maxr - minr
    cw = maxc - minc
    side = max(ch, cw)
    cy = (minr + maxr) // 2
    cx = (minc + maxc) // 2
    r0 = max(0, cy - side // 2)
    c0 = max(0, cx - side // 2)
    r1 = min(h, r0 + side)
    c1 = min(w, c0 + side)
    # Keep the crop square even when a side hits the image boundary.
    side2 = min(r1 - r0, c1 - c0)
    r1 = r0 + side2
    c1 = c0 + side2
    return r0, c0, r1, c1


def _discover_image_for_sample(sample_dir: Path) -> Path | None:
    counts_json = sample_dir / "03_counts" / f"{sample_dir.name}_rock_counts.json"
    if counts_json.exists():
        try:
            payload = json.loads(counts_json.read_text(encoding="utf-8"))
            working = payload.get("working_image")
            original = payload.get("image")
            for cand in (working, original):
                if cand:
                    p = Path(cand)
                    if p.exists():
                        return p
        except Exception:
            pass
    # If counts metadata is missing, fall back to the temporary working image.
    candidates = list((sample_dir / "_tmp").glob("**/*_working.png"))
    return candidates[0] if candidates else None


def _draw_center_number(image: np.ndarray, number: int) -> np.ndarray:
    out = image.copy()
    text = str(number)
    h, w = out.shape[:2]
    # Scale label text with patch size so numbers stay readable.
    font_scale = max(0.5, min(1.2, w / 420.0))
    thickness = max(1, int(round(font_scale * 2)))
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    x = (w - tw) // 2
    y = (h + th) // 2

    # Draw a dark halo first so yellow text stays legible on bright patches.
    cv2.rectangle(
        out,
        (x - 5, y - th - 4),
        (x + tw + 5, y + baseline + 4),
        (0, 0, 0),
        thickness=-1,
    )
    cv2.putText(out, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 220, 255), thickness, cv2.LINE_AA)
    return out


def build_dataset(outputs_root: Path, dataset_root: Path, patch_size: int = 299, padding: int = 16) -> Path:
    unlabeled_root = dataset_root / "unlabeled"
    review_root = dataset_root / "review"
    if unlabeled_root.exists():
        shutil.rmtree(unlabeled_root)
    unlabeled_root.mkdir(parents=True, exist_ok=True)
    review_root.mkdir(parents=True, exist_ok=True)

    class_names = ["ash", "pumice", "lithic", "crystal", "glass", "unknown"]
    for cls in class_names:
        (dataset_root / "labeled" / cls).mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    mask_files = sorted(outputs_root.glob("*/04_finetune/*_finetuned_labels.tif"))

    for mask_path in mask_files:
        sample_dir = mask_path.parent.parent
        sample_id = sample_dir.name
        image_path = _discover_image_for_sample(sample_dir)
        if image_path is None or not image_path.exists():
            continue

        image = _to_uint8_rgb(io.imread(str(image_path)))
        labels = io.imread(str(mask_path))
        if labels.ndim != 2:
            labels = np.squeeze(labels)
        if labels.ndim != 2:
            continue

        h, w = labels.shape
        out_sample = unlabeled_root / sample_id
        out_sample.mkdir(parents=True, exist_ok=True)

        props = sorted(regionprops(labels), key=lambda p: int(p.label))
        for idx, prop in enumerate(props, start=1):
            minr, minc, maxr, maxc = prop.bbox
            r0, c0, r1, c1 = _square_crop_bounds(minr, minc, maxr, maxc, h, w, padding)
            crop = image[r0:r1, c0:c1]
            crop_mask = (labels[r0:r1, c0:c1] == prop.label).astype(np.uint8) * 255
            if crop.size == 0:
                continue

            crop = resize(crop, (patch_size, patch_size), preserve_range=True, anti_aliasing=True).astype(np.uint8)
            crop_mask = resize(crop_mask, (patch_size, patch_size), preserve_range=True, anti_aliasing=False).astype(np.uint8)
            crop_numbered = _draw_center_number(crop, idx)

            grain_id = f"grain_{idx:04d}"
            img_file = out_sample / f"{grain_id}_n{idx:04d}.png"
            plain_img_file = out_sample / f"{grain_id}.png"
            mask_file = out_sample / f"{grain_id}_mask.png"
            io.imsave(str(img_file), crop_numbered, check_contrast=False)
            io.imsave(str(plain_img_file), crop, check_contrast=False)
            io.imsave(str(mask_file), crop_mask, check_contrast=False)

            rows.append(
                {
                    "sample_id": sample_id,
                    "grain_number": int(idx),
                    "grain_id": grain_id,
                    "label_id": int(prop.label),
                    "area_px": int(prop.area),
                    "bbox_minr": int(minr),
                    "bbox_minc": int(minc),
                    "bbox_maxr": int(maxr),
                    "bbox_maxc": int(maxc),
                    "patch_image": str(img_file.resolve()),
                    "patch_image_plain": str(plain_img_file.resolve()),
                    "patch_mask": str(mask_file.resolve()),
                    "class_label": "",
                    "review_notes": "",
                }
            )

    manifest = review_root / "manifest_unlabeled.csv"
    fieldnames = [
        "sample_id",
        "grain_number",
        "grain_id",
        "label_id",
        "area_px",
        "bbox_minr",
        "bbox_minc",
        "bbox_maxr",
        "bbox_maxc",
        "patch_image",
        "patch_image_plain",
        "patch_mask",
        "class_label",
        "review_notes",
    ]
    with manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build geologist-friendly dataset folders from rock_outputs.")
    parser.add_argument("--outputs-root", default="rock_outputs", help="Folder containing per-image output subfolders.")
    parser.add_argument("--dataset-root", default="geology_dataset", help="Target dataset folder.")
    parser.add_argument("--patch-size", type=int, default=299, help="Output patch size (square).")
    parser.add_argument("--padding", type=int, default=16, help="Padding around each grain bbox before crop.")
    args = parser.parse_args()

    manifest = build_dataset(
        outputs_root=Path(args.outputs_root).expanduser().resolve(),
        dataset_root=Path(args.dataset_root).expanduser().resolve(),
        patch_size=args.patch_size,
        padding=args.padding,
    )
    print(f"Dataset ready. Manifest: {manifest}")


if __name__ == "__main__":
    main()
