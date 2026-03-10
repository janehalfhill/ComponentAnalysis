#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile as tiff


def main() -> int:
    parser = argparse.ArgumentParser(description="Napari add/delete review tool.")
    parser.add_argument("--image", required=True, type=str)
    parser.add_argument("--base-mask", required=True, type=str)
    parser.add_argument("--add-mask-out", required=True, type=str)
    parser.add_argument("--delete-mask-out", required=True, type=str)
    parser.add_argument("--meta-out", required=True, type=str)
    args = parser.parse_args()

    try:
        import napari
        from qtpy.QtWidgets import QWidget, QVBoxLayout, QPushButton, QLabel, QMessageBox
    except Exception as exc:
        print(f"Failed to import napari/qt: {exc}")
        return 2

    image = tiff.imread(str(args.image))
    base_mask = tiff.imread(str(args.base_mask))
    if base_mask.ndim != 2:
        base_mask = np.squeeze(base_mask)
    if base_mask.ndim != 2:
        raise ValueError("Base mask must be 2D.")

    add_mask = np.zeros_like(base_mask, dtype=np.uint8)
    del_mask = np.zeros_like(base_mask, dtype=np.uint8)

    saved = {"value": False}
    viewer = napari.Viewer(title="Napari Review")
    viewer.add_image(image, name="image")
    base = viewer.add_labels(base_mask.astype(np.int32), name="base_labels", opacity=0.45)
    try:
        base.editable = False
    except Exception:
        pass
    add_layer = viewer.add_labels(add_mask.astype(np.int32), name="add_rocks", opacity=0.5)
    del_layer = viewer.add_labels(del_mask.astype(np.int32), name="delete_rocks", opacity=0.5)
    add_layer.selected_label = 1
    del_layer.selected_label = 1

    info = (
        "Use only these layers:\n"
        "- add_rocks: paint missing rocks\n"
        "- delete_rocks: paint hallucinated rocks\n"
        "- base_labels is read-only reference\n"
        "Click Save Review when done."
    )
    panel = QWidget()
    layout = QVBoxLayout(panel)
    layout.addWidget(QLabel(info))
    save_btn = QPushButton("Save Review")
    close_btn = QPushButton("Close Without Saving")
    layout.addWidget(save_btn)
    layout.addWidget(close_btn)
    viewer.window.add_dock_widget(panel, area="right", name="Review")

    add_out = Path(args.add_mask_out)
    del_out = Path(args.delete_mask_out)
    meta_out = Path(args.meta_out)
    add_out.parent.mkdir(parents=True, exist_ok=True)
    del_out.parent.mkdir(parents=True, exist_ok=True)
    meta_out.parent.mkdir(parents=True, exist_ok=True)

    def _save() -> None:
        add_bin = (add_layer.data > 0).astype(np.uint8)
        del_bin = (del_layer.data > 0).astype(np.uint8)
        tiff.imwrite(str(add_out), add_bin)
        tiff.imwrite(str(del_out), del_bin)
        meta_out.write_text(
            json.dumps(
                {
                    "saved": True,
                    "add_mask": str(add_out),
                    "delete_mask": str(del_out),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        saved["value"] = True
        viewer.close()

    def _close() -> None:
        answer = QMessageBox.question(
            viewer.window._qt_window,
            "Close Without Saving",
            "Close review without saving?",
        )
        if answer == QMessageBox.Yes:
            meta_out.write_text(json.dumps({"saved": False}, indent=2), encoding="utf-8")
            viewer.close()

    save_btn.clicked.connect(_save)
    close_btn.clicked.connect(_close)
    napari.run()
    return 0 if saved["value"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
