"""Import Roboflow YOLO exports into table_detection and cell_detection staging."""
from __future__ import annotations

import argparse
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from typing import Dict, Iterable, List, Optional, Set, Tuple

import cv2
import yaml

from src.dataset.roboflow_pdf_import import (
    parse_pdf_label_lines,
    process_pdf_page,
    write_pdf_table_staging,
)
from src.dataset.yolo_geom import (
    box_center_inside,
    crop_bounds_with_pad,
    format_yolo_line,
    parse_yolo_line,
    transform_box_page_to_crop,
    xyxy_to_yolo,
    yolo_to_xyxy,
)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}

PRESETS = {
    "table-cell-detection": {
        "table_names": {"table"},
        "cell_names": {"cell"},
        "table_fallback_names": {"bordered", "borderless"},
        "layout": "full_page",
    },
    "table-extraction-pdf": {
        # Full pages: class 1 = bordered table, class 2 = cell boxes (see import_roboflow_pdf.py).
        "table_names": {"bordered"},
        "cell_names": {"cell", "borderless"},
        "table_fallback_names": set(),
        "layout": "pdf_full_page",
    },
}

SPLIT_ALIASES = {
    "train": ("train",),
    "valid": ("valid", "val"),
    "val": ("valid", "val"),
    "test": ("test",),
}


@dataclass
class AnnotatedBox:
    cls_id: int
    cls_name: str
    cx: float
    cy: float
    w: float
    h: float


@dataclass
class ImportStats:
    pages: int = 0
    table_images: int = 0
    cell_crops: int = 0
    cells_written: int = 0
    cells_dropped: int = 0
    skipped_no_table: int = 0
    skipped_no_cells: int = 0
    unreadable: int = 0
    missing_labels: int = 0


@dataclass
class PresetConfig:
    name: str
    table_names: Set[str]
    cell_names: Set[str]
    table_fallback_names: Set[str]
    layout: str


def load_data_yaml(source: Path) -> dict:
    yaml_path = source / "data.yaml"
    if not yaml_path.exists():
        raise SystemExit(f"Missing data.yaml in {source}")
    with yaml_path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if "names" not in data:
        raise SystemExit(f"data.yaml in {source} has no 'names' field")
    return data


def class_map_from_yaml(data: dict) -> Dict[int, str]:
    names = data["names"]
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    return {i: str(n) for i, n in enumerate(names)}


def infer_preset(class_names: Iterable[str]) -> str:
    names = set(class_names)
    if "table" in names:
        return "table-cell-detection"
    if "cell" in names and ({"bordered", "borderless"} & names):
        return "table-extraction-pdf"
    raise SystemExit(
        "Cannot auto-detect preset from class names: "
        f"{sorted(names)}. Use --preset table-cell-detection or table-extraction-pdf."
    )


def resolve_preset(name: str, class_id_to_name: Dict[int, str]) -> PresetConfig:
    if name == "auto":
        name = infer_preset(class_id_to_name.values())
    if name not in PRESETS:
        raise SystemExit(f"Unknown preset: {name}")
    cfg = PRESETS[name]
    return PresetConfig(
        name=name,
        table_names=set(cfg["table_names"]),
        cell_names=set(cfg["cell_names"]),
        table_fallback_names=set(cfg["table_fallback_names"]),
        layout=cfg["layout"],
    )


def yaml_split_path(source: Path, data: dict, split: str) -> Optional[Path]:
    key = "val" if split in ("valid", "val") else split
    rel = data.get(key) or data.get(split)
    if not rel:
        return None
    base = data.get("path", ".")
    base_path = Path(base)
    if not base_path.is_absolute():
        base_path = (source / base_path).resolve()
    return (base_path / rel).resolve()


def labels_dir_for_images(img_dir: Path) -> Path:
    name = img_dir.name.lower()
    if name == "images":
        lbl = img_dir.parent / "labels"
        if lbl.is_dir():
            return lbl
    text = str(img_dir)
    for old, new in (("\\images\\", "\\labels\\"), ("/images/", "/labels/"), ("\\images", "\\labels"), ("/images", "/labels")):
        candidate = Path(text.replace(old, new, 1))
        if candidate.is_dir():
            return candidate
    sibling = img_dir.parent / "labels"
    return sibling if sibling.is_dir() else img_dir.parent.parent / "labels" / img_dir.parent.name


def resolve_split_dirs(source: Path, data: dict, split: str) -> Optional[Tuple[Path, Path]]:
    yaml_img = yaml_split_path(source, data, split)
    if yaml_img and yaml_img.is_dir():
        lbl = labels_dir_for_images(yaml_img)
        if lbl.is_dir():
            return yaml_img, lbl

    for alias in SPLIT_ALIASES.get(split, (split,)):
        img_dir = source / alias / "images"
        lbl_dir = source / alias / "labels"
        if img_dir.is_dir():
            return img_dir, lbl_dir if lbl_dir.is_dir() else img_dir.parent / "labels"

        img_dir = source / "images" / alias
        lbl_dir = source / "labels" / alias
        if img_dir.is_dir():
            return img_dir, lbl_dir if lbl_dir.is_dir() else source / "labels" / alias

    return None


def parse_label_file(
    lbl_path: Path,
    class_id_to_name: Dict[int, str],
    preset: PresetConfig,
) -> Tuple[List[AnnotatedBox], List[AnnotatedBox], List[AnnotatedBox]]:
    table_boxes: List[AnnotatedBox] = []
    cell_boxes: List[AnnotatedBox] = []
    fallback_boxes: List[AnnotatedBox] = []

    if not lbl_path.exists():
        return table_boxes, cell_boxes, fallback_boxes

    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parsed = parse_yolo_line(line)
        if parsed is None:
            continue
        cls_id, cx, cy, w, h = parsed
        cls_name = class_id_to_name.get(cls_id, str(cls_id))
        box = AnnotatedBox(cls_id, cls_name, cx, cy, w, h)
        if cls_name in preset.table_names:
            table_boxes.append(box)
        elif cls_name in preset.cell_names:
            cell_boxes.append(box)
        elif cls_name in preset.table_fallback_names:
            fallback_boxes.append(box)

    if not table_boxes and fallback_boxes:
        table_boxes = fallback_boxes

    if preset.layout == "full_page" and table_boxes and fallback_boxes:
        # When explicit table boxes exist, ignore bordered/borderless envelopes.
        pass

    return table_boxes, cell_boxes, fallback_boxes


def table_boxes_for_staging(table_boxes: List[AnnotatedBox]) -> List[AnnotatedBox]:
    return table_boxes


def write_table_staging_full_page(
    img_path: Path,
    img,
    table_boxes: List[AnnotatedBox],
    out_img: Path,
    out_lbl: Path,
    stats: ImportStats,
    dry_run: bool,
) -> None:
    ih, iw = img.shape[:2]
    lines = []
    for box in table_boxes:
        lines.append(format_yolo_line(0, box.cx, box.cy, box.w, box.h))
    if not lines:
        return
    stats.table_images += 1
    if dry_run:
        return
    out_img.parent.mkdir(parents=True, exist_ok=True)
    out_lbl.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(img_path, out_img)
    out_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")


def process_full_page(
    img_path: Path,
    img,
    table_boxes: List[AnnotatedBox],
    cell_boxes: List[AnnotatedBox],
    prefix: str,
    pad_ratio: float,
    table_out_img: Path,
    table_out_lbl: Path,
    cell_img_dir: Path,
    cell_lbl_dir: Path,
    stats: ImportStats,
    dry_run: bool,
) -> None:
    ih, iw = img.shape[:2]
    staging_tables = table_boxes_for_staging(table_boxes)
    if staging_tables:
        write_table_staging_full_page(
            img_path, img, staging_tables, table_out_img, table_out_lbl, stats, dry_run
        )
    else:
        stats.skipped_no_table += 1

    if not table_boxes:
        return

    table_xyxy = [
        yolo_to_xyxy(b.cx, b.cy, b.w, b.h, iw, ih) for b in table_boxes
    ]

    for t_idx, (table_box, table_xy) in enumerate(zip(table_boxes, table_xyxy)):
        x1, y1, x2, y2 = crop_bounds_with_pad(table_xy, iw, ih, pad_ratio)
        crop_w, crop_h = x2 - x1, y2 - y1
        if crop_w <= 0 or crop_h <= 0:
            continue

        assigned_cells = []
        for cell in cell_boxes:
            cell_xy = yolo_to_xyxy(cell.cx, cell.cy, cell.w, cell.h, iw, ih)
            if box_center_inside(cell_xy, table_xy):
                assigned_cells.append(cell)

        if not assigned_cells:
            stats.skipped_no_cells += 1
            continue

        out_stem = f"{prefix}{img_path.stem}_table{t_idx}"
        out_img = cell_img_dir / f"{out_stem}{img_path.suffix.lower()}"
        out_lbl = cell_lbl_dir / f"{out_stem}.txt"

        cell_lines: List[str] = []
        for cell in assigned_cells:
            cell_xy = yolo_to_xyxy(cell.cx, cell.cy, cell.w, cell.h, iw, ih)
            local = transform_box_page_to_crop(cell_xy, x1, y1, crop_w, crop_h)
            if local is None:
                stats.cells_dropped += 1
                continue
            cx, cy, w, h = xyxy_to_yolo(*local, crop_w, crop_h)
            cell_lines.append(format_yolo_line(0, cx, cy, w, h))
            stats.cells_written += 1

        if not cell_lines:
            stats.skipped_no_cells += 1
            continue

        stats.cell_crops += 1
        if dry_run:
            continue

        cell_img_dir.mkdir(parents=True, exist_ok=True)
        cell_lbl_dir.mkdir(parents=True, exist_ok=True)
        crop = img[y1:y2, x1:x2]
        cv2.imwrite(str(out_img), crop)
        out_lbl.write_text("\n".join(cell_lines) + "\n", encoding="utf-8")


def clear_staging(table_staging: Path, cell_staging: Path) -> None:
    for base in (table_staging, cell_staging):
        for sub in ("images", "labels"):
            d = base / sub
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)


def import_roboflow(
    source: Path,
    preset_name: str,
    splits: List[str],
    prefix: str,
    pad_ratio: float,
    stats_only: bool,
    overwrite_staging: bool,
) -> ImportStats:
    data = load_data_yaml(source)
    class_id_to_name = class_map_from_yaml(data)
    preset = resolve_preset(preset_name, class_id_to_name)

    table_staging = ROOT / "data" / "table_detection" / "staging"
    cell_staging = ROOT / "data" / "cell_detection" / "staging"

    if overwrite_staging and not stats_only:
        clear_staging(table_staging, cell_staging)

    stats = ImportStats()
    dry_run = stats_only

    for split in splits:
        resolved = resolve_split_dirs(source, data, split)
        if resolved is None:
            print(f"  skip split '{split}': directory not found")
            continue
        img_dir, lbl_dir = resolved
        print(f"  {split}: {img_dir}")

        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue

            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                stats.missing_labels += 1
                continue

            img = cv2.imread(str(img_path))
            if img is None:
                stats.unreadable += 1
                continue

            stats.pages += 1

            out_stem = f"{prefix}{img_path.stem}"
            table_out_img = table_staging / "images" / f"{out_stem}{img_path.suffix.lower()}"
            table_out_lbl = table_staging / "labels" / f"{out_stem}.txt"

            if preset.layout == "pdf_full_page":
                table_boxes, cell_boxes = parse_pdf_label_lines(
                    lbl_path.read_text(encoding="utf-8")
                )
                if table_boxes and not cell_boxes and not stats_only:
                    print(f"  borders-only: {lbl_path.name}")
                if write_pdf_table_staging(
                    img_path, table_boxes, table_out_img, table_out_lbl, dry_run
                ):
                    stats.table_images += 1
                elif not table_boxes:
                    stats.skipped_no_table += 1

                page_stats = process_pdf_page(
                    img,
                    table_boxes,
                    cell_boxes,
                    out_stem,
                    img_path.suffix.lower(),
                    pad_ratio,
                    cell_staging / "images",
                    cell_staging / "labels",
                    dry_run,
                )
                stats.cell_crops += page_stats.table_crops
                stats.cells_written += page_stats.cells_written
                stats.cells_dropped += page_stats.cells_dropped
                stats.skipped_no_cells += page_stats.skipped_no_cells
                continue

            table_boxes, cell_boxes, _ = parse_label_file(lbl_path, class_id_to_name, preset)

            cell_out_img = cell_staging / "images" / f"{out_stem}{img_path.suffix.lower()}"
            cell_out_lbl = cell_staging / "labels" / f"{out_stem}.txt"

            if preset.layout == "full_page":
                process_full_page(
                    img_path,
                    img,
                    table_boxes,
                    cell_boxes,
                    prefix,
                    pad_ratio,
                    table_out_img,
                    table_out_lbl,
                    cell_staging / "images",
                    cell_staging / "labels",
                    stats,
                    dry_run,
                )
            else:
                raise SystemExit(f"Unknown preset layout: {preset.layout}")

    if not dry_run:
        (ROOT / "data" / "table_detection" / "classes.txt").write_text("table\n", encoding="utf-8")
        (ROOT / "data" / "cell_detection" / "classes.txt").write_text("cell\n", encoding="utf-8")

    return stats


def print_summary(dataset_name: str, preset: str, stats: ImportStats, stats_only: bool) -> None:
    mode = "stats-only" if stats_only else "imported"
    print(
        f"\n{dataset_name} ({preset}, {mode}):\n"
        f"  pages processed:     {stats.pages}\n"
        f"  table images:        {stats.table_images}\n"
        f"  cell crops:          {stats.cell_crops}\n"
        f"  cells written:       {stats.cells_written}\n"
        f"  cells dropped:       {stats.cells_dropped}\n"
        f"  skipped (no table):  {stats.skipped_no_table}\n"
        f"  skipped (no cells):  {stats.skipped_no_cells}\n"
        f"  missing labels:      {stats.missing_labels}\n"
        f"  unreadable images:   {stats.unreadable}"
    )


def main():
    p = argparse.ArgumentParser(description="Import Roboflow YOLO export into TSR staging datasets.")
    p.add_argument("--dataset-name", type=str, default=None, help="Subfolder under data/roboflow/")
    p.add_argument("--source", type=Path, default=None, help="Roboflow export root (contains data.yaml)")
    p.add_argument(
        "--preset",
        choices=["auto", "table-cell-detection", "table-extraction-pdf"],
        default="auto",
    )
    p.add_argument("--pad-ratio", type=float, default=0.02)
    p.add_argument(
        "--table-from-crops",
        action="store_true",
        help="Deprecated for PDF preset; table staging is always written from class-1 boxes.",
    )
    p.add_argument("--splits", type=str, default="train,valid,test")
    p.add_argument("--prefix", type=str, default=None, help="Filename prefix (default: {dataset_name}_)")
    p.add_argument("--stats-only", action="store_true")
    p.add_argument("--overwrite-staging", action="store_true")
    args = p.parse_args()

    if args.source is None:
        if not args.dataset_name:
            raise SystemExit("Provide --dataset-name or --source")
        args.source = ROOT / "data" / "roboflow" / args.dataset_name

    if not args.source.is_dir():
        raise SystemExit(f"Source not found: {args.source}")

    dataset_name = args.dataset_name or args.source.name
    prefix = args.prefix if args.prefix is not None else f"{dataset_name}_"
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    data = load_data_yaml(args.source)
    preset = resolve_preset(args.preset, class_map_from_yaml(data))

    print(f"Importing from {args.source}")
    print(f"  preset: {preset.name} ({preset.layout})")
    print(f"  classes: {list(class_map_from_yaml(data).values())}")

    stats = import_roboflow(
        args.source,
        args.preset,
        splits,
        prefix,
        args.pad_ratio,
        args.stats_only,
        args.overwrite_staging,
    )
    print_summary(dataset_name, preset.name, stats, args.stats_only)

    if not args.stats_only:
        print(f"\nTable staging: {ROOT / 'data' / 'table_detection' / 'staging'}")
        print(f"Cell staging:  {ROOT / 'data' / 'cell_detection' / 'staging'}")
        print("\nNext:")
        print("  python scripts\\split_train_val.py --dataset table")
        print("  python scripts\\split_train_val.py --dataset cell")


if __name__ == "__main__":
    main()
