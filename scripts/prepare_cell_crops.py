"""Crop tables from full-page images using table YOLO labels."""
import argparse
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def yolo_to_xyxy(line: str, w: int, h: int) -> list[int]:
    parts = line.strip().split()
    if len(parts) < 5:
        return None
    _, cx, cy, bw, bh = map(float, parts[:5])
    x1 = int((cx - bw / 2) * w)
    y1 = int((cy - bh / 2) * h)
    x2 = int((cx + bw / 2) * w)
    y2 = int((cy + bh / 2) * h)
    return [max(0, x1), max(0, y1), min(w, x2), min(h, y2)]


def crop_with_pad(img, bbox, pad_ratio=0.02):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = bbox
    pw = int((x2 - x1) * pad_ratio)
    ph = int((y2 - y1) * pad_ratio)
    x1 = max(0, x1 - pw)
    y1 = max(0, y1 - ph)
    x2 = min(w, x2 + pw)
    y2 = min(h, y2 + ph)
    return img[y1:y2, x1:x2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", type=Path, default=ROOT / "data" / "table_detection" / "staging" / "images")
    p.add_argument("--labels", type=Path, default=ROOT / "data" / "table_detection" / "staging" / "labels")
    p.add_argument("--out", type=Path, default=ROOT / "data" / "cell_detection" / "staging" / "images")
    p.add_argument("--pad-ratio", type=float, default=0.02)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    count = 0
    for img_path in sorted(args.images.iterdir()):
        if img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        lbl_path = args.labels / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        for i, line in enumerate(lbl_path.read_text(encoding="utf-8").splitlines()):
            bbox = yolo_to_xyxy(line, w, h)
            if bbox is None:
                continue
            crop = crop_with_pad(img, bbox, args.pad_ratio)
            out_name = f"{img_path.stem}_table{i}{img_path.suffix}"
            cv2.imwrite(str(args.out / out_name), crop)
            count += 1

    print(f"Wrote {count} crops to {args.out}")


if __name__ == "__main__":
    main()
