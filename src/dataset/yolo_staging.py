"""Write table + cell YOLO staging from full-page labels and crops."""
from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import numpy as np

from src.dataset.yolo_geom import (
    box_center_inside,
    crop_bounds_with_pad,
    format_yolo_line,
    parse_yolo_line,
    transform_box_page_to_crop,
    xyxy_to_yolo,
    yolo_to_xyxy,
)

YoloBox = Tuple[float, float, float, float]


@dataclass
class PageStagingStats:
    table_pages: int = 0
    cell_crops: int = 0
    cells_written: int = 0
    cells_dropped: int = 0
    skipped_no_table: int = 0
    skipped_no_cells: int = 0


def parse_yolo_boxes(label_text: str) -> List[YoloBox]:
    """Parse YOLO lines into (cx, cy, w, h) tuples; ignores class id."""
    boxes: List[YoloBox] = []
    for line in label_text.splitlines():
        parsed = parse_yolo_line(line)
        if parsed is None:
            continue
        _, cx, cy, w, h = parsed
        boxes.append((cx, cy, w, h))
    return boxes


def table_lines_from_boxes(table_boxes: Sequence[YoloBox]) -> List[str]:
    return [format_yolo_line(0, cx, cy, w, h) for cx, cy, w, h in table_boxes]


def crop_stem_for_table(out_stem: str, t_idx: int, num_tables: int) -> str:
    if num_tables == 1:
        return out_stem
    return f"{out_stem}_table{t_idx}"


def process_page_yolo_to_staging(
    img: np.ndarray,
    img_path: Path,
    table_boxes: Sequence[YoloBox],
    cell_boxes: Sequence[YoloBox],
    out_stem: str,
    table_img_out: Path,
    table_lbl_out: Path,
    cell_img_out: Path,
    cell_lbl_out: Path,
    pad_ratio: float = 0.02,
    dry_run: bool = False,
) -> PageStagingStats:
    """
    Copy full-page image + table labels to table staging; write per-table cell crops
    with cell coordinates transformed to crop space.
    """
    stats = PageStagingStats()
    ih, iw = img.shape[:2]
    suffix = img_path.suffix.lower()

    if not table_boxes:
        stats.skipped_no_table += 1
        return stats

    table_lines = table_lines_from_boxes(table_boxes)
    stats.table_pages += 1

    if not dry_run:
        table_img_out.mkdir(parents=True, exist_ok=True)
        table_lbl_out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(img_path, table_img_out / f"{out_stem}{suffix}")
        (table_lbl_out / f"{out_stem}.txt").write_text(
            "\n".join(table_lines) + "\n",
            encoding="utf-8",
        )

    table_xyxy = [yolo_to_xyxy(cx, cy, w, h, iw, ih) for cx, cy, w, h in table_boxes]
    num_tables = len(table_boxes)

    for t_idx, table_xy in enumerate(table_xyxy):
        x1, y1, x2, y2 = crop_bounds_with_pad(table_xy, iw, ih, pad_ratio)
        crop_w, crop_h = x2 - x1, y2 - y1
        if crop_w <= 0 or crop_h <= 0:
            continue

        cell_lines: List[str] = []
        for cx, cy, w, h in cell_boxes:
            cell_xy = yolo_to_xyxy(cx, cy, w, h, iw, ih)
            if not box_center_inside(cell_xy, table_xy):
                continue
            local = transform_box_page_to_crop(cell_xy, x1, y1, crop_w, crop_h)
            if local is None:
                stats.cells_dropped += 1
                continue
            lcx, lcy, lw, lh = xyxy_to_yolo(*local, crop_w, crop_h)
            cell_lines.append(format_yolo_line(0, lcx, lcy, lw, lh))
            stats.cells_written += 1

        if not cell_lines:
            stats.skipped_no_cells += 1
            continue

        crop_stem = crop_stem_for_table(out_stem, t_idx, num_tables)
        stats.cell_crops += 1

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

    return stats
