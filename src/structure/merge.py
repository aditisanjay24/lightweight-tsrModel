"""Merge multiple detections that map to the same grid slot."""
from __future__ import annotations

from typing import List


def _union_bbox(boxes: List[list[int]]) -> list[int]:
    return [
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    ]


def merge_same_slot_cells(cells: List[dict]) -> List[dict]:
    """Keep one cell per (row, col); union bboxes and keep best confidence."""
    buckets: dict[tuple[int, int], List[dict]] = {}
    for cell in cells:
        key = (int(cell.get("row", 0)), int(cell.get("col", 0)))
        buckets.setdefault(key, []).append(cell)

    merged: List[dict] = []
    for (_row, _col), group in sorted(buckets.items()):
        if len(group) == 1:
            merged.append(group[0])
            continue
        best = max(group, key=lambda c: float(c.get("confidence", 0.0)))
        out = dict(best)
        out["bbox_local"] = _union_bbox([c["bbox_local"] for c in group])
        if "bbox_page" in best:
            out["bbox_page"] = _union_bbox([c.get("bbox_page", c["bbox_local"]) for c in group])
        merged.append(out)
    return merged
