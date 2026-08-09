"""Convert PubTables1M-Structure VOC XML (rows/columns) to YOLO cell labels."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Set, Tuple

from src.dataset.voc_parse import VocObject, parse_voc_xml
from src.dataset.yolo_geom import format_yolo_line, xyxy_to_yolo

BoxXYXY = Tuple[float, float, float, float]

ROW_NAMES: Set[str] = {"table row"}
COL_NAMES: Set[str] = {"table column"}
SPAN_NAMES: Set[str] = {"table spanning cell"}
TABLE_NAMES: Set[str] = {"table"}


@dataclass
class GridStats:
    rows: int
    columns: int
    spanning: int
    cells_from_grid: int
    cells_from_spanning: int
    cells_written: int


def _objects_named(objects: Sequence[VocObject], names: Set[str]) -> List[VocObject]:
    return [o for o in objects if o.name in names]


def _xyxy(obj: VocObject) -> BoxXYXY:
    return float(obj.xmin), float(obj.ymin), float(obj.xmax), float(obj.ymax)


def intersect_xyxy(a: BoxXYXY, b: BoxXYXY, min_area: float = 4.0) -> Optional[BoxXYXY]:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return None
    if (x2 - x1) * (y2 - y1) < min_area:
        return None
    return x1, y1, x2, y2


def box_center_inside(inner: BoxXYXY, outer: BoxXYXY) -> bool:
    icx = (inner[0] + inner[2]) / 2
    icy = (inner[1] + inner[3]) / 2
    return outer[0] <= icx <= outer[2] and outer[1] <= icy <= outer[3]


def _iou(a: BoxXYXY, b: BoxXYXY) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def dedupe_boxes(boxes: List[BoxXYXY], iou_thresh: float = 0.85) -> List[BoxXYXY]:
    kept: List[BoxXYXY] = []
    for box in boxes:
        if any(_iou(box, k) >= iou_thresh for k in kept):
            continue
        kept.append(box)
    return kept


def pubtables_to_cell_boxes(
    objects: Sequence[VocObject],
    img_w: int,
    img_h: int,
    use_spanning: bool = True,
    min_intersection_area: float = 4.0,
) -> Tuple[List[str], GridStats]:
    """
  Derive logical cell boxes from PubTables row/column grid.

  For cropped table images (no full-page transform needed):
  - Primary: intersect each table row with each table column
  - Optional: replace grid cells whose center lies inside a spanning cell
    with that spanning cell (deduplicated) — better for merged headers
    """
    rows = sorted(_objects_named(objects, ROW_NAMES), key=lambda o: (o.ymin, o.xmin))
    cols = sorted(_objects_named(objects, COL_NAMES), key=lambda o: (o.xmin, o.ymin))
    spans = _objects_named(objects, SPAN_NAMES)

    grid_boxes: List[BoxXYXY] = []
    for row in rows:
        r = _xyxy(row)
        for col in cols:
            c = _xyxy(col)
            hit = intersect_xyxy(r, c, min_area=min_intersection_area)
            if hit is not None:
                grid_boxes.append(hit)

    final_boxes: List[BoxXYXY] = []
    used_spans: Set[int] = set()

    if use_spanning and spans:
        for box in grid_boxes:
            cx = (box[0] + box[2]) / 2
            cy = (box[1] + box[3]) / 2
            matched = False
            for idx, span in enumerate(spans):
                s = _xyxy(span)
                if box_center_inside((cx, cy, cx, cy), s):
                    if idx not in used_spans:
                        final_boxes.append(s)
                        used_spans.add(idx)
                    matched = True
                    break
            if not matched:
                final_boxes.append(box)
    else:
        final_boxes = grid_boxes

    final_boxes = dedupe_boxes(final_boxes)

    lines: List[str] = []
    for x1, y1, x2, y2 in final_boxes:
        cx, cy, w, h = xyxy_to_yolo(x1, y1, x2, y2, img_w, img_h)
        lines.append(format_yolo_line(0, cx, cy, w, h))

    stats = GridStats(
        rows=len(rows),
        columns=len(cols),
        spanning=len(spans),
        cells_from_grid=len(grid_boxes),
        cells_from_spanning=len(used_spans),
        cells_written=len(lines),
    )
    return lines, stats


def pubtables_xml_to_yolo_cells(
    xml_path: Path | str,
    use_spanning: bool = True,
) -> Tuple[List[str], GridStats, int, int]:
    ann = parse_voc_xml(xml_path)
    lines, stats = pubtables_to_cell_boxes(
        ann.objects, ann.width, ann.height, use_spanning=use_spanning
    )
    return lines, stats, ann.width, ann.height
