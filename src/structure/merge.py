"""Merge multiple detections that map to the same grid slot."""
from __future__ import annotations

from typing import List

from src.detection.nms import iou


def _union_bbox(boxes: List[list[int]]) -> list[int]:
    return [
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    ]


def merge_same_slot_cells(cells: List[dict], *, iou_thresh: float = 0.3) -> List[dict]:
    """Keep one cell per (row, col) only when boxes overlap (true duplicates).

    Side-by-side boxes in the same slot are left alone so grid refinement can
    split the column instead of clubbing Qty+UM into one cell.
    """
    buckets: dict[tuple[int, int], List[dict]] = {}
    for cell in cells:
        key = (int(cell.get("row", 0)), int(cell.get("col", 0)))
        buckets.setdefault(key, []).append(cell)

    merged: List[dict] = []
    for (_row, _col), group in sorted(buckets.items()):
        if len(group) == 1:
            merged.append(group[0])
            continue
        remaining = list(group)
        while remaining:
            best = max(remaining, key=lambda c: float(c.get("confidence", 0.0)))
            remaining.remove(best)
            overlap = [
                c for c in remaining
                if iou(best["bbox_local"], c["bbox_local"]) >= iou_thresh
            ]
            for c in overlap:
                remaining.remove(c)
            if not overlap:
                merged.append(best)
                continue
            out = dict(best)
            out["bbox_local"] = _union_bbox(
                [best["bbox_local"]] + [c["bbox_local"] for c in overlap]
            )
            if "bbox_page" in best:
                out["bbox_page"] = _union_bbox(
                    [best.get("bbox_page", best["bbox_local"])]
                    + [c.get("bbox_page", c["bbox_local"]) for c in overlap]
                )
            merged.append(out)
    return merged
