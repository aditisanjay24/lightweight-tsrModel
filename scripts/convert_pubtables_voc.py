"""Convert PubTables1M-Structure VOC XML to YOLO cell labels (cropped tables)."""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2

from src.dataset.pubtables_parse import pubtables_xml_to_yolo_cells

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def find_image(images_dir: Path, stem: str) -> Path | None:
    for ext in IMAGE_EXTS:
        p = images_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def main() -> None:
    p = argparse.ArgumentParser(
        description="PubTables Structure VOC → YOLO cell labels on cropped table images.",
        epilog="""
PubTables XML uses table row / table column / table spanning cell — not per-cell boxes.
This script derives cell boxes by row×column intersection (with spanning-cell merge for headers).

Use for cell_detection only (image is already a table crop).
        """,
    )
    p.add_argument("--xml", type=Path, required=True)
    p.add_argument("--image", type=Path, help="Cropped table image (default: same stem in --images-dir)")
    p.add_argument("--images-dir", type=Path)
    p.add_argument("--out-label", type=Path, help="Write YOLO .txt here")
    p.add_argument("--staging", action="store_true", help="Copy to cell_detection/staging")
    p.add_argument("--prefix", type=str, default="pubtables_")
    p.add_argument("--no-spanning", action="store_true", help="Raw row×col grid only")
    p.add_argument("--visualize", type=Path, help="Save QA overlay image")
    args = p.parse_args()

    stem = args.xml.stem
    img_path = args.image
    if img_path is None and args.images_dir:
        img_path = find_image(args.images_dir, stem)
    if img_path is None or not img_path.exists():
        raise SystemExit("Provide --image or --images-dir with matching filename")

    lines, stats, xml_w, xml_h = pubtables_xml_to_yolo_cells(
        args.xml, use_spanning=not args.no_spanning
    )

    img = cv2.imread(str(img_path))
    if img is None:
        raise SystemExit(f"Cannot read {img_path}")
    ih, iw = img.shape[:2]
    if (iw, ih) != (xml_w, xml_h):
        print(f"  note: xml size {xml_w}x{xml_h} vs image {iw}x{ih}")

    out_stem = f"{args.prefix}{stem}"
    if args.out_label:
        out_lbl = args.out_label
    elif args.staging:
        out_lbl = ROOT / "data" / "cell_detection" / "staging" / "labels" / f"{out_stem}.txt"
    else:
        out_lbl = args.xml.parent / f"{out_stem}.txt"

    out_lbl.parent.mkdir(parents=True, exist_ok=True)
    out_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    if args.staging:
        out_img = ROOT / "data" / "cell_detection" / "staging" / "images" / f"{out_stem}{img_path.suffix.lower()}"
        out_img.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(img_path, out_img)
        print(f"  staging image: {out_img}")
    print(f"  label: {out_lbl}  ({len(lines)} cells)")
    print(
        f"  grid: {stats.rows} rows x {stats.columns} cols -> "
        f"{stats.cells_from_grid} intersections, "
        f"{stats.cells_from_spanning} spanning merges -> {stats.cells_written} cells"
    )

    if args.visualize:
        from src.dataset.yolo_viz import draw_from_label_files

        vis = draw_from_label_files(img, label=out_lbl)
        args.visualize.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.visualize), vis)
        print(f"  QA: {args.visualize}")


if __name__ == "__main__":
    main()
