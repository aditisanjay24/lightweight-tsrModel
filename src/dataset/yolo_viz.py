"""Draw YOLO label files back onto images for visual QA."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.dataset.yolo_geom import parse_yolo_line, yolo_to_xyxy

Color = Tuple[int, int, int]

DEFAULT_TABLE_COLOR: Color = (0, 200, 0)  # green (BGR)
DEFAULT_CELL_COLOR: Color = (255, 140, 0)  # blue-ish in BGR


def read_yolo_boxes(label_path: Path) -> list[Tuple[int, float, float, float, float]]:
    if not label_path.exists():
        return []
    boxes: list[Tuple[int, float, float, float, float]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parsed = parse_yolo_line(line)
        if parsed is not None:
            boxes.append(parsed)
    return boxes


def draw_yolo_boxes(
    image: np.ndarray,
    boxes: Sequence[Tuple[int, float, float, float, float]],
    color: Color,
    thickness: int = 2,
    show_class: bool = False,
) -> np.ndarray:
    vis = image.copy()
    h, w = vis.shape[:2]
    for cls, cx, cy, bw, bh in boxes:
        x1, y1, x2, y2 = yolo_to_xyxy(cx, cy, bw, bh, w, h)
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)
        if show_class:
            cv2.putText(
                vis,
                str(cls),
                (int(x1), max(12, int(y1) - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1,
                cv2.LINE_AA,
            )
    return vis


def draw_table_and_cells(
    image: np.ndarray,
    table_boxes: Sequence[Tuple[int, float, float, float, float]],
    cell_boxes: Sequence[Tuple[int, float, float, float, float]],
    table_color: Color = DEFAULT_TABLE_COLOR,
    cell_color: Color = DEFAULT_CELL_COLOR,
    table_thickness: int = 3,
    cell_thickness: int = 1,
) -> np.ndarray:
    vis = draw_yolo_boxes(image, cell_boxes, cell_color, thickness=cell_thickness)
    vis = draw_yolo_boxes(vis, table_boxes, table_color, thickness=table_thickness)
    legend = [
        (f"table ({len(table_boxes)})", table_color),
        (f"cell ({len(cell_boxes)})", cell_color),
    ]
    y0 = 22
    for i, (text, color) in enumerate(legend):
        y = y0 + i * 18
        cv2.putText(vis, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    return vis


def draw_from_label_files(
    image: np.ndarray,
    table_label: Optional[Path] = None,
    cell_label: Optional[Path] = None,
    label: Optional[Path] = None,
    **kwargs,
) -> np.ndarray:
    table_boxes: list[Tuple[int, float, float, float, float]] = []
    cell_boxes: list[Tuple[int, float, float, float, float]] = []
    if table_label is not None:
        table_boxes = read_yolo_boxes(table_label)
    if cell_label is not None:
        cell_boxes = read_yolo_boxes(cell_label)
    if label is not None:
        cell_boxes.extend(read_yolo_boxes(label))
    return draw_table_and_cells(image, table_boxes, cell_boxes, **kwargs)
