"""Import Roboflow Table Extraction PDF dataset (class 1 = table, class 2 = cells)."""
from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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

# Roboflow Table Extraction PDF convention (user-confirmed):
#   class 1 = bordered table envelope
#   class 2 = borderless cell boxes (named "borderless" in data.yaml)
#   class 0 = "cell" (rarely used in labels)
PDF_TABLE_CLASS_IDS = {1}
PDF_CELL_CLASS_IDS = {0, 2}


@dataclass
class PdfBox:
    cls_id: int
    cx: float
    cy: float
    w: float
    h: float


@dataclass
class PdfPageStats:
    table_crops: int = 0
    cells_written: int = 0
    cells_dropped: int = 0
    skipped_no_table: int = 0
    skipped_no_cells: int = 0


def parse_pdf_label_lines(text: str) -> Tuple[List[PdfBox], List[PdfBox]]:
    """Split label file into table boxes (class 1) and cell boxes (class 2 / 0)."""
    table_boxes: List[PdfBox] = []
    cell_boxes: List[PdfBox] = []

    for line in text.splitlines():
        if not line.strip():
            continue
        parsed = parse_yolo_line(line)
        if parsed is None:
            continue
        cls_id, cx, cy, w, h = parsed
        box = PdfBox(cls_id, cx, cy, w, h)
        if cls_id in PDF_TABLE_CLASS_IDS:
            table_boxes.append(box)
        elif cls_id in PDF_CELL_CLASS_IDS:
            cell_boxes.append(box)

    return table_boxes, cell_boxes


def assign_cells_to_table(
    cell_boxes: List[PdfBox],
    table_xy: Tuple[float, float, float, float],
    img_w: int,
    img_h: int,
) -> List[PdfBox]:
    """Return cells whose center lies inside the table box (page pixels)."""
    assigned = []
    for cell in cell_boxes:
        cell_xy = yolo_to_xyxy(cell.cx, cell.cy, cell.w, cell.h, img_w, img_h)
        if box_center_inside(cell_xy, table_xy):
            assigned.append(cell)
    return assigned


def cells_to_crop_yolo_lines(
    cells: List[PdfBox],
    img_w: int,
    img_h: int,
    crop_x1: int,
    crop_y1: int,
    crop_w: int,
    crop_h: int,
) -> Tuple[List[str], int]:
    """Transform page-space cell boxes to YOLO lines on the table crop."""
    lines: List[str] = []
    dropped = 0
    for cell in cells:
        page_xy = yolo_to_xyxy(cell.cx, cell.cy, cell.w, cell.h, img_w, img_h)
        local = transform_box_page_to_crop(page_xy, crop_x1, crop_y1, crop_w, crop_h)
        if local is None:
            dropped += 1
            continue
        cx, cy, w, h = xyxy_to_yolo(*local, crop_w, crop_h)
        lines.append(format_yolo_line(0, cx, cy, w, h))
    return lines, dropped


def draw_cells_on_crop(
    crop: np.ndarray,
    label_path: Path,
    line_color: Tuple[int, int, int] = (0, 255, 0),
) -> np.ndarray:
    """Draw class-0 cell boxes on a crop for visual QA."""
    vis = crop.copy()
    h, w = vis.shape[:2]
    if not label_path.exists():
        return vis
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parsed = parse_yolo_line(line)
        if parsed is None:
            continue
        _, cx, cy, bw, bh = parsed
        x1, y1, x2, y2 = yolo_to_xyxy(cx, cy, bw, bh, w, h)
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), line_color, 1)
    return vis


def process_pdf_page(
    img: np.ndarray,
    table_boxes: List[PdfBox],
    cell_boxes: List[PdfBox],
    stem: str,
    suffix: str,
    pad_ratio: float,
    cell_img_dir: Path,
    cell_lbl_dir: Path,
    dry_run: bool,
) -> PdfPageStats:
    """
    For each class-1 table box: crop page, assign class-2 cells, write crop + labels.
    One output crop per table (supports multi-table pages).
    """
    stats = PdfPageStats()
    ih, iw = img.shape[:2]

    if not table_boxes:
        stats.skipped_no_table = 1
        return stats

    table_xyxy_list = [
        yolo_to_xyxy(b.cx, b.cy, b.w, b.h, iw, ih) for b in table_boxes
    ]

    for t_idx, table_xy in enumerate(table_xyxy_list):
        x1, y1, x2, y2 = crop_bounds_with_pad(table_xy, iw, ih, pad_ratio)
        crop_w, crop_h = x2 - x1, y2 - y1
        if crop_w <= 0 or crop_h <= 0:
            continue

        assigned = assign_cells_to_table(cell_boxes, table_xy, iw, ih)
        if not assigned:
            stats.skipped_no_cells += 1
            continue

        cell_lines, dropped = cells_to_crop_yolo_lines(
            assigned, iw, ih, x1, y1, crop_w, crop_h
        )
        stats.cells_dropped += dropped

        if not cell_lines:
            stats.skipped_no_cells += 1
            continue

        stats.table_crops += 1
        stats.cells_written += len(cell_lines)

        if dry_run:
            continue

        out_stem = f"{stem}_table{t_idx}"
        cell_img_dir.mkdir(parents=True, exist_ok=True)
        cell_lbl_dir.mkdir(parents=True, exist_ok=True)
        crop = img[y1:y2, x1:x2]
        out_img = cell_img_dir / f"{out_stem}{suffix}"
        out_lbl = cell_lbl_dir / f"{out_stem}.txt"
        cv2.imwrite(str(out_img), crop)
        out_lbl.write_text("\n".join(cell_lines) + "\n", encoding="utf-8")

    return stats


def write_pdf_table_staging(
    img_path: Path,
    table_boxes: List[PdfBox],
    out_img: Path,
    out_lbl: Path,
    dry_run: bool,
) -> bool:
    """Write full-page image with all class-1 boxes remapped to class 0 (table detector)."""
    if not table_boxes:
        return False
    lines = [format_yolo_line(0, b.cx, b.cy, b.w, b.h) for b in table_boxes]
    if dry_run:
        return True
    out_img.parent.mkdir(parents=True, exist_ok=True)
    out_lbl.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(img_path, out_img)
    out_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return True
