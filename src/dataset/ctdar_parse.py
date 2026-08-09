"""Parse cTDaR / ICDAR structure XML (table + cell Coords) for YOLO staging."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

from src.dataset.yolo_geom import format_yolo_line, xyxy_to_yolo

BoxXYXY = Tuple[float, float, float, float]
YoloBox = Tuple[float, float, float, float]


@dataclass
class CtdarCell:
    cell_id: str
    xyxy: BoxXYXY


@dataclass
class CtdarTable:
    xyxy: BoxXYXY
    cells: List[CtdarCell]


@dataclass
class CtdarDocument:
    filename: str
    tables: List[CtdarTable]
    coord_scale: float = 1.0


def parse_coords_points(points: str) -> List[Tuple[float, float]]:
    """Parse 'x1,y1 x2,y2 ...' into vertex list."""
    verts: List[Tuple[float, float]] = []
    for token in points.strip().split():
        if "," not in token:
            continue
        xs, ys = token.split(",", 1)
        verts.append((float(xs), float(ys)))
    return verts


def coords_to_xyxy(points: str) -> BoxXYXY | None:
    verts = parse_coords_points(points)
    if len(verts) < 2:
        return None
    xs = [v[0] for v in verts]
    ys = [v[1] for v in verts]
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _collect_max_coords(tables: Sequence[CtdarTable]) -> Tuple[float, float]:
    max_x = 0.0
    max_y = 0.0
    for table in tables:
        for box in (table.xyxy, *(c.xyxy for c in table.cells)):
            max_x = max(max_x, box[0], box[2])
            max_y = max(max_y, box[1], box[3])
    return max_x, max_y


def scale_tables_to_image(tables: List[CtdarTable], img_w: int, img_h: int) -> float:
    """Scale boxes when annotation coords exceed the image dimensions."""
    if not tables or img_w <= 0 or img_h <= 0:
        return 1.0
    max_x, max_y = _collect_max_coords(tables)
    if max_x <= img_w and max_y <= img_h:
        return 1.0
    scale = min(img_w / max_x, img_h / max_y)
    if scale >= 0.999:
        return 1.0

    def scale_box(box: BoxXYXY) -> BoxXYXY:
        x1, y1, x2, y2 = box
        return x1 * scale, y1 * scale, x2 * scale, y2 * scale

    for table in tables:
        table.xyxy = scale_box(table.xyxy)
        for cell in table.cells:
            cell.xyxy = scale_box(cell.xyxy)
    return scale


def xyxy_to_yolo_box(x1: float, y1: float, x2: float, y2: float, img_w: int, img_h: int) -> YoloBox:
    return xyxy_to_yolo(x1, y1, x2, y2, img_w, img_h)


def table_yolo_lines(tables: Sequence[CtdarTable], img_w: int, img_h: int) -> List[str]:
    lines: List[str] = []
    for table in tables:
        x1, y1, x2, y2 = table.xyxy
        cx, cy, w, h = xyxy_to_yolo_box(x1, y1, x2, y2, img_w, img_h)
        lines.append(format_yolo_line(0, cx, cy, w, h))
    return lines


def parse_ctdar_xml(
    xml_path: Path | str,
    img_w: int = 0,
    img_h: int = 0,
) -> CtdarDocument:
    root = ET.parse(str(xml_path)).getroot()
    tag = root.tag.lower()

    if tag == "document":
        filename = root.get("filename", "") or ""
        table_els = root.findall("table")
    elif tag == "annotation":
        fn_el = root.find("filename")
        filename = fn_el.text.strip() if fn_el is not None and fn_el.text else ""
        table_els = root.findall(".//table")
    else:
        raise ValueError(f"{xml_path}: expected <document> or <annotation>, got <{root.tag}>")

    tables: List[CtdarTable] = []
    for table_el in table_els:
        coords_el = table_el.find("Coords")
        if coords_el is None or not coords_el.get("points"):
            continue
        table_xy = coords_to_xyxy(coords_el.get("points", ""))
        if table_xy is None:
            continue

        cells: List[CtdarCell] = []
        for cell_el in table_el.findall("cell"):
            cell_coords = cell_el.find("Coords")
            if cell_coords is None or not cell_coords.get("points"):
                continue
            cell_xy = coords_to_xyxy(cell_coords.get("points", ""))
            if cell_xy is None:
                continue
            cells.append(CtdarCell(cell_id=cell_el.get("id", ""), xyxy=cell_xy))

        tables.append(CtdarTable(xyxy=table_xy, cells=cells))

    scale = 1.0
    if img_w > 0 and img_h > 0:
        scale = scale_tables_to_image(tables, img_w, img_h)

    return CtdarDocument(filename=filename, tables=tables, coord_scale=scale)
