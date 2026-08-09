"""Validate YOLO labels and optionally visualize."""
import argparse
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def parse_yolo_line(line: str):
    parts = line.strip().split()
    if len(parts) < 5:
        return None
    cls = int(float(parts[0]))
    cx, cy, w, h = map(float, parts[1:5])
    return cls, cx, cy, w, h


def xyxy_from_yolo(cx, cy, w, h, iw, ih):
    x1 = int((cx - w / 2) * iw)
    y1 = int((cy - h / 2) * ih)
    x2 = int((cx + w / 2) * iw)
    y2 = int((cy + h / 2) * ih)
    return x1, y1, x2, y2

from typing import Optional
def validate(images_dir: Path, labels_dir: Path,visualize: Optional[Path] = None):
    errors = []
    images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)

    for img_path in images:
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            errors.append(f"Missing label: {lbl_path.name}")
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            errors.append(f"Unreadable image: {img_path}")
            continue
        ih, iw = img.shape[:2]
        vis = img.copy() if visualize else None

        for ln, line in enumerate(lbl_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            parsed = parse_yolo_line(line)
            if parsed is None:
                errors.append(f"{lbl_path.name}:{ln} bad format")
                continue
            cls, cx, cy, w, h = parsed
            if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1):
                errors.append(f"{lbl_path.name}:{ln} coords out of range")
            if visualize is not None:
                x1, y1, x2, y2 = xyxy_from_yolo(cx, cy, w, h, iw, ih)
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)

        if visualize is not None and vis is not None:
            visualize.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(visualize / img_path.name), vis)

    # orphan labels
    for lbl in labels_dir.glob("*.txt"):
        if not any((images_dir / f"{lbl.stem}{ext}").exists() for ext in IMAGE_EXTS):
            errors.append(f"Orphan label: {lbl.name}")

    return errors


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["table", "cell"], required=True)
    p.add_argument("--split", choices=["staging", "train", "val"], default="staging")
    p.add_argument("--visualize", type=Path, default=None)
    args = p.parse_args()

    base = ROOT / "data" / f"{args.dataset}_detection"
    images_dir = base / "images" / args.split if args.split != "staging" else base / "staging" / "images"
    labels_dir = base / "labels" / args.split if args.split != "staging" else base / "staging" / "labels"

    errors = validate(images_dir, labels_dir, args.visualize)
    if errors:
        print("ERRORS:")
        for e in errors:
            print(" ", e)
        raise SystemExit(1)
    print(f"OK: {args.dataset}/{args.split}")


if __name__ == "__main__":
    main()
