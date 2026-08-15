"""Merge sparse orphan rows that belong with multi-line / rowspan layout."""
from __future__ import annotations

from typing import Dict, List, Set


def _filled_in_row(cells: List[dict], row: int) -> List[dict]:
    return [
        c
        for c in cells
        if int(c.get("row", -1)) == row
        and not c.get("synthetic")
        and not c.get("_drop")
        and (c.get("text") or "").strip()
    ]


def _union_bbox(a: List[int], b: List[int]) -> List[int]:
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def merge_orphan_rows(
    cells: List[dict],
    *,
    max_fill: int = 1,
    max_vgap_ratio: float = 1.0,
) -> List[dict]:
    """
    Attach sparse continuation rows into the previous record.

    - Other-column continuation (no conflict): move the orphan up.
    - Same-column wrapped text (conflict, still close): union bbox/text.
    - A full row-height gap: leave as a new record.
    """
    if not cells:
        return cells

    working = [dict(c) for c in cells if not c.get("synthetic")]
    if not working:
        return cells

    for cell in working:
        y1, y2 = cell["bbox_local"][1], cell["bbox_local"][3]
        cell["_y1"] = y1
        cell["_y2"] = y2

    heights = [
        max(0, c["_y2"] - c["_y1"])
        for c in working
    ]
    med_h = float(sorted(heights)[len(heights) // 2]) if heights else 1.0
    max_vgap = max_vgap_ratio * med_h

    max_row = max(int(c.get("row", 0)) for c in working)
    drop_rows: Set[int] = set()

    for row in range(1, max_row + 1):
        if row in drop_rows:
            continue
        filled = _filled_in_row(working, row)
        prev_row = None
        prev_filled: List[dict] = []
        for r in range(row - 1, -1, -1):
            if r in drop_rows:
                continue
            cand = _filled_in_row(working, r)
            if cand:
                prev_row = r
                prev_filled = cand
                break

        row_boxes = [
            c for c in working
            if int(c.get("row", -1)) == row and not c.get("_drop")
        ]
        if not row_boxes:
            continue

        if not prev_filled:
            continue

        prev_bottom = max(p["_y2"] for p in prev_filled)
        orphan_top = min(o["_y1"] for o in row_boxes)
        close = (orphan_top - prev_bottom) <= max_vgap

        if not filled:
            if close:
                for cell in row_boxes:
                    cell["row"] = prev_row
                    cell["is_header"] = cell["row"] == 0
                drop_rows.add(row)
            continue

        if len(filled) > max_fill:
            continue
        if not close:
            continue

        prev_by_col = {int(p.get("col", 0)): p for p in prev_filled}
        conflict = any(int(o.get("col", 0)) in prev_by_col for o in filled)
        # Same-column wrap: only absorb short fragments, not the next line-item.
        if conflict and any((c["_y2"] - c["_y1"]) > 1.5 * med_h for c in filled):
            continue
        for orphan in filled:
            ocol = int(orphan.get("col", 0))
            prev = prev_by_col.get(ocol)
            if prev is not None:
                prev["bbox_local"] = _union_bbox(prev["bbox_local"], orphan["bbox_local"])
                if "bbox_page" in prev and "bbox_page" in orphan:
                    prev["bbox_page"] = _union_bbox(prev["bbox_page"], orphan["bbox_page"])
                prev_text = (prev.get("text") or "").strip()
                extra = (orphan.get("text") or "").strip()
                if extra and extra not in prev_text:
                    prev["text"] = f"{prev_text} {extra}".strip() if prev_text else extra
                prev["_y2"] = max(prev["_y2"], orphan["_y2"])
                prev["_y1"] = min(prev["_y1"], orphan["_y1"])
                orphan["_drop"] = True
            else:
                orphan["row"] = prev_row
                orphan["is_header"] = orphan["row"] == 0
        drop_rows.add(row)

    kept = [
        c for c in working
        if not c.get("_drop") and int(c.get("row", 0)) not in drop_rows
    ]
    text_rows = {
        int(c.get("row", 0))
        for c in kept
        if (c.get("text") or "").strip()
    }
    if text_rows:
        kept = [c for c in kept if int(c.get("row", 0)) in text_rows]
    used = sorted({int(c.get("row", 0)) for c in kept})
    compact: Dict[int, int] = {old: i for i, old in enumerate(used)}
    for c in kept:
        c.pop("_drop", None)
        c.pop("_y1", None)
        c.pop("_y2", None)
        c["row"] = compact[int(c.get("row", 0))]
        c["is_header"] = c["row"] == 0
    return kept


def infer_rowspans_from_height(
    cells: List[dict],
    *,
    height_ratio: float = 1.6,
) -> List[dict]:
    """Assign rowspan when a tall cell covers sparse intermediate rows."""
    if len(cells) < 2:
        return cells

    heights = [
        max(0, c["bbox_local"][3] - c["bbox_local"][1])
        for c in cells
        if not c.get("synthetic") and "bbox_local" in c
    ]
    if not heights:
        return cells
    med_h = float(sorted(heights)[len(heights) // 2]) or 1.0
    by_slot = {(int(c.get("row", 0)), int(c.get("col", 0))): c for c in cells}

    for cell in cells:
        if cell.get("synthetic"):
            continue
        h = max(0, cell["bbox_local"][3] - cell["bbox_local"][1])
        if h < height_ratio * med_h:
            continue
        span = max(1, int(round(h / med_h)))
        if span <= 1:
            continue
        row = int(cell.get("row", 0))
        col = int(cell.get("col", 0))
        ok = True
        for r in range(row + 1, row + span):
            other = by_slot.get((r, col))
            if other is not None and (other.get("text") or "").strip():
                ok = False
                break
            # Do not span across a dense data row (likely a new record).
            filled = _filled_in_row(cells, r)
            if len(filled) > 1:
                ok = False
                break
        if ok:
            cell["rowspan"] = span
    return cells
