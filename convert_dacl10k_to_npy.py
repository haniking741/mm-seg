#!/usr/bin/env python3
"""
Convert DACL10k v2 (JPG + LabelMe JSON) to .npy for train1.py.

Layout:
  DATA_ROOT/images/{train,validation,testdev}/*.jpg
  DATA_ROOT/annotations/{train,validation}/*.json

Writes .npy next to each .jpg and each .json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

CLASSES = {
    "Crack": 0,
    "Wetspot": 1,
    "ExposedRebars": 2,
    "ACrack": 3,
    "Rust": 4,
    "Bearing": 5,
    "Efflorescence": 6,
    "Graffiti": 7,
    "EJoint": 8,
    "Rockpocket": 9,
    "Weathering": 10,
    "Drainage": 11,
    "WConccor": 12,
    "PEquipment": 13,
    "Hollowareas": 14,
    "JTape": 15,
    "Cavity": 16,
    "Spalling": 17,
    "Restformwork": 18,
}


def annot_to_mask(data: dict) -> np.ndarray:
    height = int(data["imageHeight"])
    width = int(data["imageWidth"])
    masks = np.zeros((height, width, 19), dtype=np.uint8)
    for shape in data.get("shapes", []):
        label = shape.get("label")
        if label not in CLASSES:
            print(f"Warning: unknown label {label!r} — skipped", file=sys.stderr)
            continue
        ch = CLASSES[label]
        pts = np.array(shape["points"], dtype=np.int32).reshape((-1, 1, 2))
        masks[:, :, ch] = cv2.fillPoly(masks[:, :, ch].copy(), [pts], 1)
    return masks


def json_path_for_image(jpg_path: Path, data_root: Path) -> Path:
    rel = jpg_path.relative_to(data_root / "images")
    return data_root / "annotations" / rel.with_suffix(".json")


def convert_one(jpg_path: Path, data_root: Path, resize: int | None, use_rgb: bool) -> None:
    img = cv2.imread(str(jpg_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read: {jpg_path}")

    if use_rgb:
        img = img[:, :, ::-1]

    if resize is not None:
        img = cv2.resize(img, (resize, resize), interpolation=cv2.INTER_LINEAR)

    np.save(jpg_path.with_suffix(".npy"), img)

    json_path = json_path_for_image(jpg_path, data_root)
    if not json_path.is_file():
        return

    with open(json_path, encoding="utf-8") as f:
        annot = json.load(f)

    mask = annot_to_mask(annot)
    if resize is not None:
        mask = cv2.resize(mask, (resize, resize), interpolation=cv2.INTER_NEAREST)

    np.save(json_path.with_suffix(".npy"), mask)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--resize", type=int, default=None, help="e.g. 512, or omit for full size")
    p.add_argument("--bgr", action="store_true", help="save BGR instead of RGB")
    args = p.parse_args()

    data_root = Path(args.data_root).resolve()
    images_root = data_root / "images"
    if not images_root.is_dir():
        sys.exit(f"Missing: {images_root}")

    jpgs = sorted(images_root.glob("*/*.jpg"))
    if not jpgs:
        sys.exit(f"No JPG under {images_root}")

    use_rgb = not args.bgr
    for jpg_path in tqdm(jpgs, desc="convert"):
        convert_one(jpg_path, data_root, args.resize, use_rgb)

    print(f"Done: {len(jpgs)} images processed.")


if __name__ == "__main__":
    main()