"""Cell adjacency graph (GNN-ready relations from grid layout)."""
from __future__ import annotations

from typing import List


def _occupied_slots(cells: List[dict]) -> dict[tuple[int, int], int]:
    slots: dict[tuple[int, int], int] = {}
    for idx, cell in enumerate(cells):
        row = int(cell.get("row", 0))
        col = int(cell.get("col", 0))
        rowspan = int(cell.get("rowspan", 1))
        colspan = int(cell.get("colspan", 1))
        for r in range(row, row + rowspan):
            for c in range(col, col + colspan):
                slots[(r, c)] = idx
    return slots


def build_cell_graph(cells: List[dict]) -> dict:
    """Build directed neighbor edges between cells."""
    slots = _occupied_slots(cells)
    if not slots:
        return {"nodes": [], "edges": []}

    slot_to_cell = slots
    edges: List[dict] = []
    seen: set[tuple[int, int, str]] = set()

    for (row, col), src_idx in sorted(slot_to_cell.items()):
        for dr, dc, relation in (
            (0, 1, "right"),
            (0, -1, "left"),
            (1, 0, "down"),
            (-1, 0, "up"),
        ):
            neighbor = (row + dr, col + dc)
            tgt_idx = slot_to_cell.get(neighbor)
            if tgt_idx is None or tgt_idx == src_idx:
                continue
            key = (src_idx, tgt_idx, relation)
            if key in seen:
                continue
            seen.add(key)
            edges.append({
                "source": src_idx,
                "target": tgt_idx,
                "relation": relation,
            })

    nodes = [
        {
            "id": i,
            "row": cell.get("row", 0),
            "col": cell.get("col", 0),
            "text": cell.get("text", ""),
        }
        for i, cell in enumerate(cells)
    ]
    return {"nodes": nodes, "edges": edges}
