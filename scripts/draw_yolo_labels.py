"""Overlay YOLO table and/or cell boxes on an image."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2

from src.dataset.yolo_viz import draw_from_label_files

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def find_image(images_dir: Path, stem: str) -> Path | None:
    for ext in IMAGE_EXTS:
        p = images_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def resolve_stem_labels(yolo_dir: Path, stem: str) -> tuple[Path | None, Path | None]:
    table = yolo_dir / f"{stem}_table.txt"
    cell = yolo_dir / f"{stem}_cell.txt"
    single = yolo_dir / f"{stem}.txt"
    table_path = table if table.exists() else None
    cell_path = cell if cell.exists() else None
    if table_path is None and cell_path is None and single.exists():
        return None, single
    return table_path, cell_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Draw YOLO table/cell boxes on an image.")
    p.add_argument("--image", type=Path, help="Source image path")
    p.add_argument("--stem", type=str, help="Image/label stem (e.g. cTDaR_t10000)")
    p.add_argument("--yolo-dir", type=Path, help="Directory with {stem}_table.txt / {stem}_cell.txt")
    p.add_argument("--images-dir", type=Path, help="Directory to find {stem}.jpg when --image omitted")
    p.add_argument("--table-label", type=Path, help="YOLO label file for table box(es)")
    p.add_argument("--cell-label", type=Path, help="YOLO label file for cell box(es)")
    p.add_argument("--label", type=Path, help="Single YOLO label file (drawn as cells)")
    p.add_argument("--out", type=Path, required=True, help="Output image path")
    p.add_argument("--show", action="store_true", help="Open preview window")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    stem = args.stem
    image_path = args.image
    table_label = args.table_label
    cell_label = args.cell_label
    label = args.label

    if stem and args.yolo_dir:
        t, c = resolve_stem_labels(args.yolo_dir, stem)
        table_label = table_label or t
        cell_label = cell_label or c

    if image_path is None:
        if stem and args.images_dir:
            image_path = find_image(args.images_dir, stem)
        if image_path is None:
            print("ERROR: provide --image or --stem with --images-dir")
            return 1

    if table_label is None and cell_label is None and label is None:
        print("ERROR: provide --table-label/--cell-label, --label, or --stem with --yolo-dir")
        return 1

    img = cv2.imread(str(image_path))
    if img is None:
        print(f"ERROR: cannot read image {image_path}")
        return 1

    vis = draw_from_label_files(
        img,
        table_label=table_label,
        cell_label=cell_label,
        label=label,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), vis)
    h, w = vis.shape[:2]
    print(f"Wrote {args.out} ({w}x{h})")
    print(f"  image: {image_path}")
    if table_label:
        print(f"  table: {table_label}")
    if cell_label:
        print(f"  cell:  {cell_label}")
    if label:
        print(f"  label: {label}")

    if args.show:
        cv2.imshow("yolo labels", vis)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
