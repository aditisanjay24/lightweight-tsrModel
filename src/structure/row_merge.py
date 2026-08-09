"""Merge sparse orphan rows that belong with multi-line / rowspan layout."""
from __future__ import annotations

from typing import Dict, List, Set, Tuple


def _filled_in_row(cells: List[dict], row: int) -> List[dict]:
    return [
        c
        for c in cells
        if int(c.get("row", -1)) == row
        and not c.get("synthetic")
        and (c.get("text") or "").strip()
    ]


def merge_orphan_rows(cells: List[dict], *, max_fill: int = 1) -> List[dict]:
    """
    Attach sparse rows into the previous row when columns do not conflict.

    Handles cases like:
      Italy | 15June2012 | Digital single |
            |             |                | Vae Victis
    which should become one logical record.
    """
    if not cells:
        return cells

    working = [dict(c) for c in cells if not c.get("synthetic")]
    if not working:
        return cells

    max_row = max(int(c.get("row", 0)) for c in working)
    drop_rows: Set[int] = set()

    for row in range(1, max_row + 1):
        if row in drop_rows:
            continue
        filled = _filled_in_row(working, row)
        if not filled or len(filled) > max_fill:
            continue

        prev_filled = _filled_in_row(working, row - 1)
        if not prev_filled:
            continue

        conflict = False
        for orphan in filled:
            ocol = int(orphan.get("col", 0))
            if any(int(p.get("col", -1)) == ocol for p in prev_filled):
                conflict = True
                break
        if conflict:
            continue

        for orphan in filled:
            orphan["row"] = row - 1
            orphan["is_header"] = orphan["row"] == 0
        drop_rows.add(row)

    kept = [c for c in working if int(c.get("row", 0)) not in drop_rows]
    used = sorted({int(c.get("row", 0)) for c in kept})
    compact: Dict[int, int] = {old: i for i, old in enumerate(used)}
    for c in kept:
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
