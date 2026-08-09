"""Import paired VOC YOLO labels (full-page) into table + cell detection staging."""
from __future__ import annotations

import argparse
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2

from src.dataset.yolo_staging import PageStagingStats, parse_yolo_boxes, process_page_yolo_to_staging

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
TABLE_SUFFIX = "_table.txt"


@dataclass
class ImportStats:
    pages: int = 0
    table_pages: int = 0
    cell_crops: int = 0
    cells_written: int = 0
    cells_dropped: int = 0
    skipped_no_image: int = 0
    skipped_no_table: int = 0
    skipped_no_cells: int = 0
    missing_cell_labels: int = 0

    def add_page(self, page: PageStagingStats) -> None:
        self.table_pages += page.table_pages
        self.cell_crops += page.cell_crops
        self.cells_written += page.cells_written
        self.cells_dropped += page.cells_dropped
        self.skipped_no_table += page.skipped_no_table
        self.skipped_no_cells += page.skipped_no_cells


def find_image(images_dir: Path, stem: str) -> Path | None:
    for ext in IMAGE_EXTS:
        p = images_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def discover_table_stems(yolo_dir: Path) -> list[str]:
    stems: list[str] = []
    for path in sorted(yolo_dir.glob(f"*{TABLE_SUFFIX}")):
        stems.append(path.name[: -len(TABLE_SUFFIX)])
    return stems


def clear_staging(table_staging: Path, cell_staging: Path) -> None:
    for base in (table_staging, cell_staging):
        for sub in ("images", "labels"):
            d = base / sub
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)


def import_voc_yolo_staging(
    yolo_dir: Path,
    images_dir: Path,
    table_img_out: Path,
    table_lbl_out: Path,
    cell_img_out: Path,
    cell_lbl_out: Path,
    prefix: str = "voc_",
    pad_ratio: float = 0.02,
    dry_run: bool = False,
) -> ImportStats:
    stats = ImportStats()
    stems = discover_table_stems(yolo_dir)
    if not stems:
        raise SystemExit(f"No *{TABLE_SUFFIX} files in {yolo_dir}")

    for stem in stems:
        stats.pages += 1
        table_path = yolo_dir / f"{stem}{TABLE_SUFFIX}"
        cell_path = yolo_dir / f"{stem}_cell.txt"

        img_path = find_image(images_dir, stem)
        if img_path is None:
            stats.skipped_no_image += 1
            print(f"  SKIP no image for {stem} (looked in {images_dir})")
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            stats.skipped_no_image += 1
            print(f"  SKIP unreadable image {img_path}")
            continue

        table_boxes = parse_yolo_boxes(table_path.read_text(encoding="utf-8"))
        if cell_path.exists():
            cell_boxes = parse_yolo_boxes(cell_path.read_text(encoding="utf-8"))
        else:
            cell_boxes = []
            stats.missing_cell_labels += 1
            print(f"  WARN no cell labels for {stem}")

        out_stem = f"{prefix}{stem}"
        page_stats = process_page_yolo_to_staging(
            img,
            img_path,
            table_boxes,
            cell_boxes,
            out_stem,
            table_img_out,
            table_lbl_out,
            cell_img_out,
            cell_lbl_out,
            pad_ratio=pad_ratio,
            dry_run=dry_run,
        )
        stats.add_page(page_stats)

        if page_stats.table_pages:
            print(
                f"  {stem}: tables={len(table_boxes)} cell_crops={page_stats.cell_crops} "
                f"cells={page_stats.cells_written}"
            )

    return stats


def main() -> None:
    p = argparse.ArgumentParser(
        description="Import paired VOC YOLO labels into table + cell staging (crop transform).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Input layout (per page):
  {stem}_table.txt  — table box(es), full-page YOLO coords
  {stem}_cell.txt   — cell box(es), full-page YOLO coords

Example:
  python scripts\\import_voc_yolo_staging.py --yolo-dir data\\voc\\yolo --images-dir data\\voc\\images
        """,
    )
    p.add_argument("--yolo-dir", type=Path, default=ROOT / "data" / "voc" / "yolo")
    p.add_argument("--images-dir", type=Path, default=ROOT / "data" / "voc" / "images")
    p.add_argument("--prefix", type=str, default="voc_")
    p.add_argument("--pad-ratio", type=float, default=0.02)
    p.add_argument("--overwrite-staging", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    if not args.yolo_dir.is_dir():
        raise SystemExit(f"YOLO dir not found: {args.yolo_dir}")
    if not args.images_dir.is_dir():
        raise SystemExit(f"Images dir not found: {args.images_dir}")

    table_staging = ROOT / "data" / "table_detection" / "staging"
    cell_staging = ROOT / "data" / "cell_detection" / "staging"
    table_img_out = table_staging / "images"
    table_lbl_out = table_staging / "labels"
    cell_img_out = cell_staging / "images"
    cell_lbl_out = cell_staging / "labels"

    if args.overwrite_staging and not args.dry_run:
        clear_staging(table_staging, cell_staging)

    stats = import_voc_yolo_staging(
        args.yolo_dir,
        args.images_dir,
        table_img_out,
        table_lbl_out,
        cell_img_out,
        cell_lbl_out,
        prefix=args.prefix,
        pad_ratio=args.pad_ratio,
        dry_run=args.dry_run,
    )

    print(
        f"\nImport complete:\n"
        f"  pages scanned:     {stats.pages}\n"
        f"  table pages:       {stats.table_pages}\n"
        f"  cell crops:        {stats.cell_crops}\n"
        f"  cells written:     {stats.cells_written}\n"
        f"  cells dropped:     {stats.cells_dropped}\n"
        f"  skipped no image:  {stats.skipped_no_image}\n"
        f"  skipped no table:  {stats.skipped_no_table}\n"
        f"  skipped no cells:  {stats.skipped_no_cells}\n"
        f"  missing cell lbl:  {stats.missing_cell_labels}"
    )
    if not args.dry_run:
        print(
            f"\nNext: python scripts\\validate_yolo_labels.py --dataset table --split staging\n"
            f"      python scripts\\validate_yolo_labels.py --dataset cell --split staging\n"
            f"      python scripts\\split_train_val.py --dataset table\n"
            f"      python scripts\\split_train_val.py --dataset cell"
        )


if __name__ == "__main__":
    main()
