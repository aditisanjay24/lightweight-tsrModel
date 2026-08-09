"""YOLO bounding-box geometry helpers for dataset import and cropping."""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

BoxXYXY = Tuple[float, float, float, float]
YoloBox = Tuple[float, float, float, float]


def parse_yolo_line(line: str) -> Optional[Tuple[int, float, float, float, float]]:
    parts = line.strip().split()
    if len(parts) < 5:
        return None
    cls = int(float(parts[0]))
    cx, cy, w, h = map(float, parts[1:5])
    return cls, cx, cy, w, h


def yolo_to_xyxy(cx: float, cy: float, w: float, h: float, img_w: int, img_h: int) -> BoxXYXY:
    x1 = (cx - w / 2) * img_w
    y1 = (cy - h / 2) * img_h
    x2 = (cx + w / 2) * img_w
    y2 = (cy + h / 2) * img_h
    return x1, y1, x2, y2


def xyxy_to_yolo(x1: float, y1: float, x2: float, y2: float, img_w: int, img_h: int) -> YoloBox:
    if img_w <= 0 or img_h <= 0:
        raise ValueError("image dimensions must be positive")
    cx = ((x1 + x2) / 2) / img_w
    cy = ((y1 + y2) / 2) / img_h
    w = (x2 - x1) / img_w
    h = (y2 - y1) / img_h
    return cx, cy, w, h


def clip_xyxy(box: BoxXYXY, max_w: int, max_h: int) -> BoxXYXY:
    x1, y1, x2, y2 = box
    x1 = max(0.0, min(x1, max_w))
    y1 = max(0.0, min(y1, max_h))
    x2 = max(0.0, min(x2, max_w))
    y2 = max(0.0, min(y2, max_h))
    return x1, y1, x2, y2


def box_area(box: BoxXYXY) -> float:
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def box_center_inside(inner: BoxXYXY, outer: BoxXYXY) -> bool:
    icx = (inner[0] + inner[2]) / 2
    icy = (inner[1] + inner[3]) / 2
    return outer[0] <= icx <= outer[2] and outer[1] <= icy <= outer[3]


def union_xyxy(boxes: Sequence[BoxXYXY]) -> Optional[BoxXYXY]:
    if not boxes:
        return None
    x1 = min(b[0] for b in boxes)
    y1 = min(b[1] for b in boxes)
    x2 = max(b[2] for b in boxes)
    y2 = max(b[3] for b in boxes)
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def crop_bounds_with_pad(
    bbox: Sequence[int | float],
    img_w: int,
    img_h: int,
    pad_ratio: float = 0.02,
) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    pw = int((x2 - x1) * pad_ratio)
    ph = int((y2 - y1) * pad_ratio)
    x1 = max(0, int(x1) - pw)
    y1 = max(0, int(y1) - ph)
    x2 = min(img_w, int(x2) + pw)
    y2 = min(img_h, int(y2) + ph)
    return x1, y1, x2, y2


def crop_with_pad(img: np.ndarray, bbox: Sequence[int | float], pad_ratio: float = 0.02) -> np.ndarray:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = crop_bounds_with_pad(bbox, w, h, pad_ratio)
    return img[y1:y2, x1:x2]


def transform_box_page_to_crop(
    page_box: BoxXYXY,
    crop_x1: int,
    crop_y1: int,
    crop_w: int,
    crop_h: int,
) -> Optional[BoxXYXY]:
    lx1 = page_box[0] - crop_x1
    ly1 = page_box[1] - crop_y1
    lx2 = page_box[2] - crop_x1
    ly2 = page_box[3] - crop_y1
    lx1, ly1, lx2, ly2 = clip_xyxy((lx1, ly1, lx2, ly2), crop_w, crop_h)
    if lx2 <= lx1 or ly2 <= ly1:
        return None
    return lx1, ly1, lx2, ly2


def format_yolo_line(cls_id: int, cx: float, cy: float, w: float, h: float) -> str:
    return f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"
