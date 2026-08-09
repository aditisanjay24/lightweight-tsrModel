"""Import cTDaR / ICDAR structure XML into table + cell detection staging."""
from __future__ import annotations

import argparse
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2

from src.dataset.ctdar_parse import parse_ctdar_xml, table_yolo_lines
from src.dataset.yolo_geom import (
    box_center_inside,
    crop_bounds_with_pad,
    format_yolo_line,
    transform_box_page_to_crop,
    xyxy_to_yolo,
)
from src.dataset.yolo_staging import crop_stem_for_table

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass
class ImportStats:
    xml_files: int = 0
    table_pages: int = 0
    table_boxes: int = 0
    cell_crops: int = 0
    cells_written: int = 0
    cells_dropped: int = 0
    skipped_no_image: int = 0
    skipped_no_table: int = 0
    skipped_no_cells: int = 0


def find_image(images_dir: Path, stem: str, filename_hint: str = "") -> Path | None:
    names: list[str] = []
    for name in (stem, Path(filename_hint).stem if filename_hint else ""):
        if name and name not in names:
            names.append(name)

    for name in names:
        for ext in IMAGE_EXTS:
            p = images_dir / f"{name}{ext}"
            if p.exists():
                return p

    # ICDAR supplement nests images under TrainSet/, TestSet/TrackA/, etc.
    for name in names:
        for ext in IMAGE_EXTS:
            matches = sorted(images_dir.rglob(f"{name}{ext}"))
            if matches:
                return matches[0]
    return None


def cells_in_table_crop_yolo(
    cells: list,
    table_xyxy: tuple,
    crop_x1: int,
    crop_y1: int,
    crop_w: int,
    crop_h: int,
) -> tuple[list[str], int]:
    lines: list[str] = []
    dropped = 0
    for cell in cells:
        x1, y1, x2, y2 = cell.xyxy
        cell_xy = (x1, y1, x2, y2)
        if not box_center_inside(cell_xy, table_xyxy):
            continue
        local = transform_box_page_to_crop(cell_xy, crop_x1, crop_y1, crop_w, crop_h)
        if local is None:
            dropped += 1
            continue
        cx, cy, w, h = xyxy_to_yolo(*local, crop_w, crop_h)
        lines.append(format_yolo_line(0, cx, cy, w, h))
    return lines, dropped


def process_ctdar_staging(
    xml_path: Path,
    images_dir: Path,
    table_img_out: Path,
    table_lbl_out: Path,
    cell_img_out: Path,
    cell_lbl_out: Path,
    prefix: str,
    pad_ratio: float,
    stats: ImportStats,
    auto_scale: bool = True,
    dry_run: bool = False,
) -> None:
    img_path = find_image(images_dir, xml_path.stem, "")
    if img_path is None:
        doc_hint = parse_ctdar_xml(xml_path)
        img_path = find_image(images_dir, xml_path.stem, doc_hint.filename)
    if img_path is None:
        stats.skipped_no_image += 1
        print(f"  SKIP no image for {xml_path.name} (looked in {images_dir})")
        return

    img = cv2.imread(str(img_path))
    if img is None:
        stats.skipped_no_image += 1
        return

    ih, iw = img.shape[:2]
    if auto_scale:
        doc = parse_ctdar_xml(xml_path, img_w=iw, img_h=ih)
    else:
        doc = parse_ctdar_xml(xml_path)
    stats.xml_files += 1

    if doc.coord_scale != 1.0:
        print(f"  note: {xml_path.name} scaled coords x{doc.coord_scale:.4f} to fit {iw}x{ih}")

    stem = f"{prefix}{xml_path.stem}"
    suffix = img_path.suffix.lower()

    if not doc.tables:
        stats.skipped_no_table += 1
        print(f"  SKIP {xml_path.name}: no <table> with Coords")
        return

    t_lines = table_yolo_lines(doc.tables, iw, ih)
    stats.table_pages += 1
    stats.table_boxes += len(t_lines)

    if not dry_run:
        table_img_out.mkdir(parents=True, exist_ok=True)
        table_lbl_out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(img_path, table_img_out / f"{stem}{suffix}")
        (table_lbl_out / f"{stem}.txt").write_text("\n".join(t_lines) + "\n", encoding="utf-8")

    num_tables = len(doc.tables)
    for t_idx, table in enumerate(doc.tables):
        x1, y1, x2, y2 = crop_bounds_with_pad(table.xyxy, iw, ih, pad_ratio)
        crop_w, crop_h = x2 - x1, y2 - y1
        if crop_w <= 0 or crop_h <= 0:
            continue

        cell_lines, dropped = cells_in_table_crop_yolo(
            table.cells,
            table.xyxy,
            x1,
            y1,
            crop_w,
            crop_h,
        )
        stats.cells_dropped += dropped

        if not cell_lines:
            stats.skipped_no_cells += 1
            print(f"  WARN {xml_path.name} table{t_idx}: no cells in crop")
            continue

        crop_stem = crop_stem_for_table(stem, t_idx, num_tables)
        stats.cell_crops += 1
        stats.cells_written += len(cell_lines)

        if dry_run:
            continue

        cell_img_out.mkdir(parents=True, exist_ok=True)
        cell_lbl_out.mkdir(parents=True, exist_ok=True)
        crop = img[y1:y2, x1:x2]
        cv2.imwrite(str(cell_img_out / f"{crop_stem}{suffix}"), crop)
        (cell_lbl_out / f"{crop_stem}.txt").write_text(
            "\n".join(cell_lines) + "\n",
            encoding="utf-8",
        )

    print(
        f"  {xml_path.name}: tables={len(doc.tables)} "
        f"cells={sum(len(t.cells) for t in doc.tables)}"
    )


def clear_staging(table_staging: Path, cell_staging: Path) -> None:
    for base in (table_staging, cell_staging):
        for sub in ("images", "labels"):
            d = base / sub
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Import cTDaR/ICDAR structure XML into table + cell staging.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Input XML (per page):
  <document filename="page.jpg">
    <table><Coords points="x,y ..."/></table>
    <cell id="0"><Coords points="x,y ..."/></cell>
  </document>

Cell polygons are converted to axis-aligned YOLO boxes; cells are written on table crop.

Example:
  python scripts\\import_ctdar_xml.py --xml-dir data\\ctdar\\annotations --images-dir data\\ctdar\\images --staging
        """,
    )
    p.add_argument("--xml", type=Path, help="Single XML file")
    p.add_argument("--xml-dir", type=Path, help="Folder of .xml files")
    p.add_argument("--images-dir", type=Path, required=True)
    p.add_argument("--staging", action="store_true", help="Write to project staging folders")
    p.add_argument("--prefix", type=str, default="ctdar_")
    p.add_argument("--pad-ratio", type=float, default=0.02)
    p.add_argument("--overwrite-staging", action="store_true")
    p.add_argument("--no-auto-scale", action="store_true", help="Do not scale coords to image size")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--visualize", type=Path, help="With --xml: save cell QA overlay on crop")
    args = p.parse_args()

    xml_files: list[Path] = []
    if args.xml:
        xml_files = [args.xml]
    elif args.xml_dir:
        xml_files = sorted(args.xml_dir.rglob("*.xml"))
        if not xml_files:
            raise SystemExit(f"No .xml under {args.xml_dir}")
    else:
        raise SystemExit("Provide --xml or --xml-dir")

    if not args.images_dir.is_dir():
        raise SystemExit(f"Images dir not found: {args.images_dir}")

    table_img = ROOT / "data" / "table_detection" / "staging" / "images"
    table_lbl = ROOT / "data" / "table_detection" / "staging" / "labels"
    cell_img = ROOT / "data" / "cell_detection" / "staging" / "images"
    cell_lbl = ROOT / "data" / "cell_detection" / "staging" / "labels"

    if args.overwrite_staging and not args.dry_run:
        clear_staging(table_img.parent, cell_img.parent)

    stats = ImportStats()
    for xml_path in xml_files:
        process_ctdar_staging(
            xml_path,
            args.images_dir,
            table_img,
            table_lbl,
            cell_img,
            cell_lbl,
            args.prefix,
            args.pad_ratio,
            stats,
            auto_scale=not args.no_auto_scale,
            dry_run=args.dry_run and not args.visualize,
        )

    if args.visualize and len(xml_files) == 1:
        from src.dataset.yolo_viz import draw_from_label_files

        stem = f"{args.prefix}{xml_files[0].stem}"
        crop_path = cell_img / f"{stem}.jpg"
        if not crop_path.exists():
            for ext in IMAGE_EXTS:
                pth = cell_img / f"{stem}{ext}"
                if pth.exists():
                    crop_path = pth
                    break
            else:
                crop_path = cell_img / f"{stem}_table0.jpg"
        lbl_path = cell_lbl / f"{stem}.txt"
        if not lbl_path.exists():
            lbl_path = cell_lbl / f"{stem}_table0.txt"
        if crop_path.exists() and lbl_path.exists():
            img = cv2.imread(str(crop_path))
            vis = draw_from_label_files(img, label=lbl_path)
            args.visualize.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(args.visualize), vis)
            print(f"  QA: {args.visualize}")

    print(
        f"\nImport complete:\n"
        f"  xml files:         {stats.xml_files}\n"
        f"  table pages:       {stats.table_pages}\n"
        f"  table boxes:       {stats.table_boxes}\n"
        f"  cell crops:        {stats.cell_crops}\n"
        f"  cells written:     {stats.cells_written}\n"
        f"  cells dropped:     {stats.cells_dropped}\n"
        f"  skipped no image:  {stats.skipped_no_image}\n"
        f"  skipped no table:  {stats.skipped_no_table}\n"
        f"  skipped no cells:  {stats.skipped_no_cells}"
    )
    if not args.dry_run:
        print(
            f"\nNext: python scripts\\split_train_val.py --dataset table\n"
            f"      python scripts\\split_train_val.py --dataset cell"
        )


if __name__ == "__main__":
    main()
