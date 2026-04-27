#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def _largest_center_component(mask: np.ndarray) -> np.ndarray:
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return mask

    h, w = mask.shape[:2]
    center = np.array([w / 2.0, h / 2.0], dtype=np.float32)

    best_label = 1
    best_score = -1e18
    img_area = float(h * w)
    for label in range(1, num_labels):
        area = float(stats[label, cv2.CC_STAT_AREA])
        if area < 0.01 * img_area:
            continue
        c = centroids[label].astype(np.float32)
        dist = float(np.linalg.norm(c - center))
        score = area - 2.0 * dist
        if score > best_score:
            best_score = score
            best_label = label

    out = np.zeros_like(mask)
    out[labels == best_label] = 255
    return out


def _box_foreground_mask(image_bgr: np.ndarray) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    grabcut_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)

    # Centered rectangle prior: box is expected near image center.
    rw = int(w * 0.72)
    rh = int(h * 0.72)
    x = (w - rw) // 2
    y = (h - rh) // 2
    rect = (x, y, rw, rh)

    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(image_bgr, grabcut_mask, rect, bg_model, fg_model, 5, cv2.GC_INIT_WITH_RECT)

    fg = np.where(
        (grabcut_mask == cv2.GC_FGD) | (grabcut_mask == cv2.GC_PR_FGD), 255, 0
    ).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel, iterations=1)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel, iterations=2)
    fg = _largest_center_component(fg)
    fg = cv2.GaussianBlur(fg, (7, 7), 0)
    return fg


def clean_box_frames(input_dir: Path, output_dir: Path, max_images: int | None, every_n: int) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(input_dir.glob("*.jpg"))
    if every_n > 1:
        paths = paths[::every_n]
    if max_images is not None:
        paths = paths[:max_images]

    kept = 0
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            continue

        # Mild denoise first to stabilize segmentation on low-light frames.
        den = cv2.fastNlMeansDenoisingColored(img, None, 4, 4, 7, 21)
        mask = _box_foreground_mask(den)

        # Composite object on dark gray background for consistent features.
        bg = np.full_like(den, 18, dtype=np.uint8)
        alpha = (mask.astype(np.float32) / 255.0)[..., None]
        comp = (den.astype(np.float32) * alpha + bg.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)

        # Slight local contrast enhancement without oversharpening.
        lab = cv2.cvtColor(comp, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        l = clahe.apply(l)
        out = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

        out_name = f"clean_{p.name}"
        cv2.imwrite(str(output_dir / out_name), out)
        kept += 1

    return kept


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean box frames by suppressing background clutter.")
    parser.add_argument("--input", default="dataset_ready/frames", help="Input frames directory")
    parser.add_argument("--output", default="box_frames_cleaned_v2", help="Output directory for cleaned frames")
    parser.add_argument("--max-images", type=int, default=40, help="Maximum frames to process")
    parser.add_argument("--every-n", type=int, default=1, help="Use every Nth frame")
    args = parser.parse_args()

    count = clean_box_frames(
        input_dir=Path(args.input),
        output_dir=Path(args.output),
        max_images=args.max_images,
        every_n=args.every_n,
    )
    print(f"Cleaned frames written: {count}")
    print(f"Output directory: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
