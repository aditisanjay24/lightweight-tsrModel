"""Import Roboflow Table Extraction PDF: crop class-1 tables, remap class-2 cells."""
from __future__ import annotations

import argparse
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import yaml

from src.dataset.roboflow_pdf_import import (
    draw_cells_on_crop,
    parse_pdf_label_lines,
    process_pdf_page,
    write_pdf_table_staging,
)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass
class RunStats:
    pages: int = 0
    table_pages: int = 0
    table_crops: int = 0
    cells_written: int = 0
    cells_dropped: int = 0
    skipped_no_table: int = 0
    skipped_no_cells: int = 0
    borders_only: int = 0
    missing_labels: int = 0
    unreadable: int = 0


def load_yaml(source: Path) -> dict:
    path = source / "data.yaml"
    if not path.exists():
        raise SystemExit(f"Missing {path}")
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def labels_dir_for_images(img_dir: Path) -> Path:
    if img_dir.name.lower() == "images":
        lbl = img_dir.parent / "labels"
        if lbl.is_dir():
            return lbl
    text = str(img_dir)
    for old, new in (
        ("\\images\\", "\\labels\\"),
        ("/images/", "/labels/"),
        ("\\images", "\\labels"),
        ("/images", "/labels"),
    ):
        candidate = Path(text.replace(old, new, 1))
        if candidate.is_dir():
            return candidate
    return img_dir.parent / "labels"


def resolve_split(source: Path, data: dict, split: str) -> tuple[Path, Path] | None:
    key = "val" if split in ("valid", "val") else split
    rel = data.get(key) or data.get(split)
    if rel:
        base = Path(data.get("path", source))
        if not base.is_absolute():
            base = (source / base).resolve()
        img_dir = (base / rel).resolve()
        if img_dir.is_dir():
            lbl = labels_dir_for_images(img_dir)
            if lbl.is_dir():
                return img_dir, lbl

    aliases = ("train",) if split == "train" else (("valid", "val") if split in ("valid", "val") else (split,))
    for alias in aliases:
        img_dir = source / alias / "images"
        if img_dir.is_dir():
            lbl = source / alias / "labels"
            return img_dir, lbl if lbl.is_dir() else img_dir.parent / "labels"
    return None


def clear_staging(table_staging: Path, cell_staging: Path) -> None:
    for base in (table_staging, cell_staging):
        for sub in ("images", "labels"):
            d = base / sub
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)


def import_pdf_dataset(
    source: Path,
    splits: list[str],
    prefix: str,
    pad_ratio: float,
    stats_only: bool,
    overwrite_staging: bool,
    visualize_dir: Path | None,
) -> RunStats:
    data = load_yaml(source)
    names = data.get("names", [])
    print(f"  data.yaml classes: {names}")
    print(f"  mapping: class 1 = table crop, class 2 = cell (page -> crop transform)")

    table_staging = ROOT / "data" / "table_detection" / "staging"
    cell_staging = ROOT / "data" / "cell_detection" / "staging"

    if overwrite_staging and not stats_only:
        clear_staging(table_staging, cell_staging)

    stats = RunStats()
    dry_run = stats_only

    for split in splits:
        resolved = resolve_split(source, data, split)
        if resolved is None:
            print(f"  skip split '{split}': not found")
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
            table_boxes, cell_boxes = parse_pdf_label_lines(
                lbl_path.read_text(encoding="utf-8")
            )

            if table_boxes and not cell_boxes:
                stats.borders_only += 1
                if not dry_run:
                    print(f"  borders-only: {lbl_path.name}")
            elif not table_boxes:
                stats.skipped_no_table += 1
                continue

            out_stem = f"{prefix}{img_path.stem}"
            table_out = table_staging / "images" / f"{out_stem}{img_path.suffix.lower()}"
            table_lbl = table_staging / "labels" / f"{out_stem}.txt"

            if write_pdf_table_staging(
                img_path, table_boxes, table_out, table_lbl, dry_run
            ):
                stats.table_pages += 1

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
            stats.table_crops += page_stats.table_crops
            stats.cells_written += page_stats.cells_written
            stats.cells_dropped += page_stats.cells_dropped
            stats.skipped_no_cells += page_stats.skipped_no_cells

            if visualize_dir and not dry_run and page_stats.table_crops:
                visualize_dir.mkdir(parents=True, exist_ok=True)
                for t_idx in range(len(table_boxes)):
                    crop_stem = f"{out_stem}_table{t_idx}"
                    crop_img = cell_staging / "images" / f"{crop_stem}{img_path.suffix.lower()}"
                    crop_lbl = cell_staging / "labels" / f"{crop_stem}.txt"
                    if crop_img.exists():
                        vis = draw_cells_on_crop(cv2.imread(str(crop_img)), crop_lbl)
                        cv2.imwrite(str(visualize_dir / f"{crop_stem}.jpg"), vis)

    if not dry_run:
        (ROOT / "data" / "table_detection" / "classes.txt").write_text(
            "table\n", encoding="utf-8"
        )
        (ROOT / "data" / "cell_detection" / "classes.txt").write_text(
            "cell\n", encoding="utf-8"
        )

    return stats


def main():
    p = argparse.ArgumentParser(
        description="Import Table Extraction PDF (class 1=table, class 2=cell)."
    )
    p.add_argument("--dataset-name", default="table-extraction-pdf")
    p.add_argument("--source", type=Path, default=None)
    p.add_argument("--splits", default="train,valid")
    p.add_argument("--prefix", default=None)
    p.add_argument("--pad-ratio", type=float, default=0.02)
    p.add_argument("--stats-only", action="store_true")
    p.add_argument("--overwrite-staging", action="store_true")
    p.add_argument(
        "--visualize",
        type=Path,
        default=None,
        help="Write crops with cell boxes drawn (e.g. outputs/debug/pdf_import)",
    )
    args = p.parse_args()

    source = args.source or ROOT / "data" / "roboflow" / args.dataset_name
    if not source.is_dir():
        raise SystemExit(f"Source not found: {source}")

    prefix = args.prefix if args.prefix is not None else f"{args.dataset_name}_"
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    print(f"Importing PDF dataset from {source}")
    stats = import_pdf_dataset(
        source,
        splits,
        prefix,
        args.pad_ratio,
        args.stats_only,
        args.overwrite_staging,
        args.visualize,
    )

    mode = "stats-only" if args.stats_only else "imported"
    print(
        f"\n{args.dataset_name} ({mode}):\n"
        f"  pages:              {stats.pages}\n"
        f"  table pages:        {stats.table_pages}\n"
        f"  table crops:        {stats.table_crops}\n"
        f"  cells written:      {stats.cells_written}\n"
        f"  cells dropped:      {stats.cells_dropped}\n"
        f"  borders-only:       {stats.borders_only}\n"
        f"  skipped no table:   {stats.skipped_no_table}\n"
        f"  skipped no cells:   {stats.skipped_no_cells}\n"
        f"  missing labels:     {stats.missing_labels}\n"
        f"  unreadable:         {stats.unreadable}"
    )

    if not args.stats_only:
        print(f"\nCell crops: {ROOT / 'data' / 'cell_detection' / 'staging'}")
        if args.visualize:
            print(f"Visual QA:  {args.visualize}")


if __name__ == "__main__":
    main()
