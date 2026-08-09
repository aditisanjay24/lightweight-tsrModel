"""Parse Pascal VOC XML and convert bounding boxes to YOLO lines."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Set, Tuple

from src.dataset.yolo_geom import (
    box_center_inside,
    crop_bounds_with_pad,
    format_yolo_line,
    transform_box_page_to_crop,
    xyxy_to_yolo,
)

# Table envelope on full page (→ table_detection, class 0)
TABLE_NAMES: Set[str] = {"table", "bordered", "borderless"}
# Per-cell boxes on page (→ cell_detection after crop transform, class 0)
CELL_NAMES: Set[str] = {"cell"}


@dataclass
class VocObject:
    name: str
    xmin: int
    ymin: int
    xmax: int
    ymax: int


@dataclass
class VocAnnotation:
    filename: str
    width: int
    height: int
    objects: List[VocObject]


def parse_voc_xml(xml_path: Path | str) -> VocAnnotation:
    root = ET.parse(str(xml_path)).getroot()

    filename_el = root.find("filename")
    filename = filename_el.text.strip() if filename_el is not None and filename_el.text else ""

    size = root.find("size")
    if size is None:
        raise ValueError(f"{xml_path}: missing <size>")
    width = int(size.findtext("width", "0"))
    height = int(size.findtext("height", "0"))
    if width <= 0 or height <= 0:
        raise ValueError(f"{xml_path}: invalid image size {width}x{height}")

    objects: List[VocObject] = []
    for obj in root.findall("object"):
        name_el = obj.find("name")
        if name_el is None or not name_el.text:
            continue
        name = name_el.text.strip().lower()
        box = obj.find("bndbox")
        if box is None:
            continue
        xmin = int(float(box.findtext("xmin", "0")))
        ymin = int(float(box.findtext("ymin", "0")))
        xmax = int(float(box.findtext("xmax", "0")))
        ymax = int(float(box.findtext("ymax", "0")))
        objects.append(VocObject(name, xmin, ymin, xmax, ymax))

    return VocAnnotation(filename=filename, width=width, height=height, objects=objects)


def clip_xyxy_int(xmin: int, ymin: int, xmax: int, ymax: int, w: int, h: int) -> Tuple[int, int, int, int]:
    xmin = max(0, min(xmin, w))
    ymin = max(0, min(ymin, h))
    xmax = max(0, min(xmax, w))
    ymax = max(0, min(ymax, h))
    if xmax < xmin:
        xmin, xmax = xmax, xmin
    if ymax < ymin:
        ymin, ymax = ymax, ymin
    return xmin, ymin, xmax, ymax


def objects_to_yolo_lines(
    objects: Sequence[VocObject],
    names: set[str],
    img_w: int,
    img_h: int,
    class_id: int = 0,
) -> List[str]:
    lines: List[str] = []
    for obj in objects:
        if obj.name not in names:
            continue
        x1, y1, x2, y2 = clip_xyxy_int(obj.xmin, obj.ymin, obj.xmax, obj.ymax, img_w, img_h)
        if x2 <= x1 or y2 <= y1:
            continue
        cx, cy, bw, bh = xyxy_to_yolo(float(x1), float(y1), float(x2), float(y2), img_w, img_h)
        lines.append(format_yolo_line(class_id, cx, cy, bw, bh))
    return lines


def split_voc_to_yolo(
    annotation: VocAnnotation,
    table_names: Optional[set[str]] = None,
    cell_names: Optional[set[str]] = None,
) -> Tuple[List[str], List[str]]:
    table_names = table_names or TABLE_NAMES
    cell_names = cell_names or CELL_NAMES
    w, h = annotation.width, annotation.height
    table_lines = objects_to_yolo_lines(annotation.objects, table_names, w, h, class_id=0)
    cell_lines = objects_to_yolo_lines(annotation.objects, cell_names, w, h, class_id=0)
    return table_lines, cell_lines


def write_yolo_files(
    table_lines: List[str],
    cell_lines: List[str],
    out_dir: Path,
    stem: Optional[str] = None,
    flat_names: bool = False,
) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if flat_names:
        table_path = out_dir / "table.txt"
        cell_path = out_dir / "cell.txt"
    else:
        prefix = stem or "labels"
        table_path = out_dir / f"{prefix}_table.txt"
        cell_path = out_dir / f"{prefix}_cell.txt"
    table_path.write_text(
        "\n".join(table_lines) + ("\n" if table_lines else ""),
        encoding="utf-8",
    )
    cell_path.write_text(
        "\n".join(cell_lines) + ("\n" if cell_lines else ""),
        encoding="utf-8",
    )
    return table_path, cell_path


def filter_objects(objects: Sequence[VocObject], names: Set[str]) -> List[VocObject]:
    return [o for o in objects if o.name in names]


def voc_object_to_xyxy(obj: VocObject, img_w: int, img_h: int) -> Tuple[int, int, int, int]:
    return clip_xyxy_int(obj.xmin, obj.ymin, obj.xmax, obj.ymax, img_w, img_h)


def table_yolo_lines(annotation: VocAnnotation, table_names: Optional[Set[str]] = None) -> List[str]:
    return objects_to_yolo_lines(
        annotation.objects,
        table_names or TABLE_NAMES,
        annotation.width,
        annotation.height,
        class_id=0,
    )


def cells_in_table_crop_yolo(
    cell_objects: Sequence[VocObject],
    table_xyxy: Tuple[int, int, int, int],
    img_w: int,
    img_h: int,
    pad_ratio: float = 0.02,
) -> Tuple[List[str], Tuple[int, int, int, int]]:
    """
    Assign cells whose center lies inside table_xyxy; return YOLO lines on padded crop
    and crop bounds (x1, y1, x2, y2).
    """
    x1, y1, x2, y2 = crop_bounds_with_pad(table_xyxy, img_w, img_h, pad_ratio)
    crop_w, crop_h = x2 - x1, y2 - y1
    if crop_w <= 0 or crop_h <= 0:
        return [], (x1, y1, x2, y2)

    lines: List[str] = []
    for obj in cell_objects:
        cell_xy = voc_object_to_xyxy(obj, img_w, img_h)
        if not box_center_inside(
            (float(cell_xy[0]), float(cell_xy[1]), float(cell_xy[2]), float(cell_xy[3])),
            (float(table_xyxy[0]), float(table_xyxy[1]), float(table_xyxy[2]), float(table_xyxy[3])),
        ):
            continue
        local = transform_box_page_to_crop(
            (float(cell_xy[0]), float(cell_xy[1]), float(cell_xy[2]), float(cell_xy[3])),
            x1,
            y1,
            crop_w,
            crop_h,
        )
        if local is None:
            continue
        cx, cy, bw, bh = xyxy_to_yolo(*local, crop_w, crop_h)
        lines.append(format_yolo_line(0, cx, cy, bw, bh))
    return lines, (x1, y1, x2, y2)
