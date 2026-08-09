"""Convert Pascal VOC XML to table + cell YOLO datasets (cell coords on table crop)."""
from __future__ import annotations

import argparse
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2

from src.dataset.voc_parse import (
    CELL_NAMES,
    TABLE_NAMES,
    cells_in_table_crop_yolo,
    filter_objects,
    parse_voc_xml,
    split_voc_to_yolo,
    table_yolo_lines,
    voc_object_to_xyxy,
    write_yolo_files,
)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass
class ConvertStats:
    xml_files: int = 0
    table_pages: int = 0
    table_crops: int = 0
    cells_on_crop: int = 0
    cells_dropped: int = 0
    skipped_no_image: int = 0
    skipped_no_table: int = 0


def find_image(images_dir: Path, stem: str, filename_hint: str = "") -> Path | None:
    for name in (stem, Path(filename_hint).stem if filename_hint else ""):
        if not name:
            continue
        for ext in IMAGE_EXTS:
            p = images_dir / f"{name}{ext}"
            if p.exists():
                return p
    return None


def process_voc_staging(
    xml_path: Path,
    images_dir: Path,
    table_img_out: Path,
    table_lbl_out: Path,
    cell_img_out: Path,
    cell_lbl_out: Path,
    pad_ratio: float,
    prefix: str,
    stats: ConvertStats,
    page_only: bool = False,
) -> None:
    ann = parse_voc_xml(xml_path)
    stats.xml_files += 1

    img_path = find_image(images_dir, xml_path.stem, ann.filename)
    if img_path is None:
        stats.skipped_no_image += 1
        print(f"  SKIP no image for {xml_path.name} (looked in {images_dir})")
        return

    img = cv2.imread(str(img_path))
    if img is None:
        stats.skipped_no_image += 1
        return

    ih, iw = img.shape[:2]
    if iw != ann.width or ih != ann.height:
        print(f"  note: {xml_path.name} size xml={ann.width}x{ann.height} image={iw}x{ih}")

    stem = f"{prefix}{xml_path.stem}"
    suffix = img_path.suffix.lower()

    # --- table_detection: full page + table boxes (class 0) ---
    t_lines = table_yolo_lines(ann)
    if t_lines:
        stats.table_pages += 1
        table_img_out.mkdir(parents=True, exist_ok=True)
        table_lbl_out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(img_path, table_img_out / f"{stem}{suffix}")
        (table_lbl_out / f"{stem}.txt").write_text("\n".join(t_lines) + "\n", encoding="utf-8")

    if page_only:
        # Optional: also write page-space cell.txt for inspection
        return

    table_objs = filter_objects(ann.objects, TABLE_NAMES)
    cell_objs = filter_objects(ann.objects, CELL_NAMES)

    if not table_objs:
        stats.skipped_no_table += 1
        if cell_objs:
            print(f"  WARN {xml_path.name}: {len(cell_objs)} cells but no table/bordered/borderless box")
        return

    cell_img_out.mkdir(parents=True, exist_ok=True)
    cell_lbl_out.mkdir(parents=True, exist_ok=True)

    for t_idx, table_obj in enumerate(table_objs):
        table_xy = voc_object_to_xyxy(table_obj, iw, ih)
        cell_lines, (cx1, cy1, cx2, cy2) = cells_in_table_crop_yolo(
            cell_objs, table_xy, iw, ih, pad_ratio
        )
        assigned = len(cell_lines)
        total_cells = len(cell_objs)
        stats.cells_dropped += max(0, total_cells - assigned) if t_idx == 0 else 0

        if not cell_lines:
            print(f"  WARN {xml_path.name} table{t_idx}: no cells inside table crop")
            continue

        crop = img[cy1:cy2, cx1:cx2]
        crop_stem = f"{stem}_table{t_idx}"
        cv2.imwrite(str(cell_img_out / f"{crop_stem}{suffix}"), crop)
        (cell_lbl_out / f"{crop_stem}.txt").write_text(
            "\n".join(cell_lines) + "\n", encoding="utf-8"
        )
        stats.table_crops += 1
        stats.cells_on_crop += assigned
        print(
            f"  {xml_path.name} table{t_idx}: crop {crop.shape[1]}x{crop.shape[0]}  "
            f"cells={assigned}"
        )


def process_voc_split_only(
    xml_path: Path,
    table_out: Path,
    cell_out: Path,
    stem: str,
    crop_cells: bool,
    images_dir: Path | None,
    pad_ratio: float,
) -> None:
    """Write separate table and cell label folders (optional crop transform for cells)."""
    ann = parse_voc_xml(xml_path)
    table_out.mkdir(parents=True, exist_ok=True)
    cell_out.mkdir(parents=True, exist_ok=True)

    table_lines = table_yolo_lines(ann)
    (table_out / f"{stem}.txt").write_text(
        "\n".join(table_lines) + ("\n" if table_lines else ""),
        encoding="utf-8",
    )

    if not crop_cells:
        _, cell_lines = split_voc_to_yolo(ann)
        (cell_out / f"{stem}.txt").write_text(
            "\n".join(cell_lines) + ("\n" if cell_lines else ""),
            encoding="utf-8",
        )
        print(f"{xml_path.name}  table={len(table_lines)}  cell(page)={len(cell_lines)}")
        return

    if images_dir is None:
        raise SystemExit("--images-dir required when using --crop-cells")

    img_path = find_image(images_dir, xml_path.stem, ann.filename)
    if img_path is None:
        raise SystemExit(f"No image for {xml_path.name} in {images_dir}")

    img = cv2.imread(str(img_path))
    if img is None:
        raise SystemExit(f"Cannot read {img_path}")

    ih, iw = img.shape[:2]
    table_objs = filter_objects(ann.objects, TABLE_NAMES)
    cell_objs = filter_objects(ann.objects, CELL_NAMES)

    if not table_objs:
        print(f"{xml_path.name}  table=0  cell crop skipped (no table box)")
        return

    for t_idx, table_obj in enumerate(table_objs):
        table_xy = voc_object_to_xyxy(table_obj, iw, ih)
        cell_lines, _ = cells_in_table_crop_yolo(cell_objs, table_xy, iw, ih, pad_ratio)
        out_name = f"{stem}_table{t_idx}.txt" if len(table_objs) > 1 else f"{stem}.txt"
        (cell_out / out_name).write_text(
            "\n".join(cell_lines) + ("\n" if cell_lines else ""),
            encoding="utf-8",
        )
    print(f"{xml_path.name}  table={len(table_lines)}  cell crops={len(table_objs)}")


def main():
    p = argparse.ArgumentParser(
        description="Pascal VOC XML → YOLO table + cell labels (cells on table crop).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Name mapping (case-insensitive):
  table labels  ←  table, bordered, borderless   (full-page coords, class 0)
  cell labels   ←  cell                           (crop coords, class 0)

Modes:
  --staging          Write data/table_detection/staging + data/cell_detection/staging
                     (copies images, crops per table, transforms cell coords)

  --table-out DIR
  --cell-out DIR     Separate label folders; add --crop-cells + --images-dir for crop coords

  --out DIR          Legacy: {stem}_table.txt and {stem}_cell.txt in one folder (page coords)

Example (recommended for training):
  python scripts\\voc_to_yolo.py --xml-dir data\\voc\\annotations --images-dir data\\voc\\images --staging

Example (labels only, separate folders):
  python scripts\\voc_to_yolo.py --xml sample.xml --images-dir imgs \\
      --table-out data\\voc\\yolo\\table_labels --cell-out data\\voc\\yolo\\cell_labels --crop-cells
        """,
    )
    p.add_argument("--xml", type=Path, help="Single VOC .xml file")
    p.add_argument("--xml-dir", type=Path, help="Folder of .xml files")
    p.add_argument("--images-dir", type=Path, help="Folder with page images (required for crop)")
    p.add_argument("--staging", action="store_true", help="Write project staging datasets")
    p.add_argument("--table-out", type=Path, help="Output folder for table .txt labels")
    p.add_argument("--cell-out", type=Path, help="Output folder for cell .txt labels (on crop)")
    p.add_argument("--out", type=Path, help="Legacy combined output directory")
    p.add_argument("--pad-ratio", type=float, default=0.02)
    p.add_argument("--prefix", type=str, default="")
    p.add_argument("--crop-cells", action="store_true", help="Transform cells to table crop (with --table-out)")
    p.add_argument("--flat-names", action="store_true", help="Legacy: write table.txt and cell.txt")
    args = p.parse_args()

    xml_files: list[Path] = []
    if args.xml:
        xml_files = [args.xml]
    elif args.xml_dir:
        xml_files = sorted(args.xml_dir.glob("*.xml"))
        if not xml_files:
            raise SystemExit(f"No .xml in {args.xml_dir}")
    else:
        raise SystemExit("Provide --xml or --xml-dir")

    print(f"Table names: {sorted(TABLE_NAMES)}")
    print(f"Cell names:  {sorted(CELL_NAMES)}")

    if args.staging:
        if not args.images_dir:
            raise SystemExit("--images-dir required with --staging")
        table_img = ROOT / "data" / "table_detection" / "staging" / "images"
        table_lbl = ROOT / "data" / "table_detection" / "staging" / "labels"
        cell_img = ROOT / "data" / "cell_detection" / "staging" / "images"
        cell_lbl = ROOT / "data" / "cell_detection" / "staging" / "labels"
        stats = ConvertStats()
        for xml_path in xml_files:
            process_voc_staging(
                xml_path,
                args.images_dir,
                table_img,
                table_lbl,
                cell_img,
                cell_lbl,
                args.pad_ratio,
                args.prefix,
                stats,
            )
        print(
            f"\nStaging complete:\n"
            f"  table pages: {stats.table_pages}\n"
            f"  cell crops:  {stats.table_crops}\n"
            f"  cells:       {stats.cells_on_crop}\n"
            f"  skipped:     no_image={stats.skipped_no_image} no_table={stats.skipped_no_table}\n"
            f"Next: python scripts\\split_train_val.py --dataset table\n"
            f"      python scripts\\split_train_val.py --dataset cell"
        )
        return

    if args.table_out and args.cell_out:
        for xml_path in xml_files:
            stem = args.prefix + xml_path.stem
            process_voc_split_only(
                xml_path,
                args.table_out,
                args.cell_out,
                stem,
                args.crop_cells,
                args.images_dir,
                args.pad_ratio,
            )
        print(f"\nTable labels: {args.table_out}")
        print(f"Cell labels:  {args.cell_out}")
        return

    if args.out:
        for xml_path in xml_files:
            ann = parse_voc_xml(xml_path)
            table_lines, cell_lines = split_voc_to_yolo(ann)
            write_yolo_files(
                table_lines,
                cell_lines,
                args.out,
                stem=args.prefix + xml_path.stem,
                flat_names=args.flat_names and len(xml_files) == 1,
            )
            print(f"{xml_path.name}  table={len(table_lines)}  cell(page)={len(cell_lines)}")
        print(f"\nWrote page-space labels to {args.out} (use --staging or --crop-cells for crops)")
        return

    raise SystemExit("Set --staging, or --table-out + --cell-out, or --out")


if __name__ == "__main__":
    main()
