"""Structure decoding: grid assignment, empty cells, nested-box cleanup."""
from __future__ import annotations

import logging
from typing import List, Optional

import cv2
import numpy as np

from src.structure.cell_filter import filter_cell_detections
from src.structure.graph import build_cell_graph
from src.structure.grid import assign_grid
from src.structure.merge import merge_same_slot_cells
from src.structure.row_merge import infer_rowspans_from_height, merge_orphan_rows

logger = logging.getLogger(__name__)


def _is_empty_patch(
    patch: np.ndarray,
    std_thresh: float,
    mean_thresh: float,
    ink_ratio_thresh: float,
) -> bool:
    if patch.size == 0:
        return True
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if len(patch.shape) == 3 else patch
    mean_val = float(np.mean(gray))
    std_val = float(np.std(gray))
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink_ratio = float(np.count_nonzero(binary)) / gray.size
    return (std_val < std_thresh and mean_val > mean_thresh) or ink_ratio < ink_ratio_thresh


def _occupied_map(cells: List[dict]) -> set[tuple[int, int]]:
    occupied: set[tuple[int, int]] = set()
    for cell in cells:
        row = int(cell.get("row", 0))
        col = int(cell.get("col", 0))
        rowspan = int(cell.get("rowspan", 1))
        colspan = int(cell.get("colspan", 1))
        for r in range(row, row + rowspan):
            for c in range(col, col + colspan):
                occupied.add((r, c))
    return occupied


def recover_empty_cells(
    cells: List[dict],
    crop: np.ndarray,
    cfg: dict,
) -> List[dict]:
    """Insert placeholder cells for grid holes (empty-cell recovery)."""
    if not cells:
        return cells

    real_cells = [c for c in cells if not c.get("synthetic")]
    if not real_cells:
        return cells

    occupied = _occupied_map(real_cells)
    if not occupied:
        return cells

    max_row = max(r for r, _ in occupied)
    max_col = max(c for _, c in occupied)
    min_row = min(r for r, _ in occupied)
    min_col = min(c for _, c in occupied)
    st = cfg.get("structure", {})
    std_thresh = float(st.get("empty_std_thresh", 12.0))
    mean_thresh = float(st.get("empty_mean_thresh", 210.0))
    ink_ratio_thresh = float(st.get("empty_ink_ratio_thresh", 0.025))

    recovered: List[dict] = list(cells)
    next_id = max((c.get("cell_id", i) for i, c in enumerate(cells)), default=-1) + 1

    for row in range(min_row, max_row + 1):
        for col in range(min_col, max_col + 1):
            if (row, col) in occupied:
                continue
            # Only fill when the row and column already have real detections.
            row_has_cell = any(
                int(c.get("row", -1)) == row for c in real_cells
            )
            col_has_cell = any(
                int(c.get("col", -1)) == col for c in real_cells
            )
            if not (row_has_cell and col_has_cell):
                continue
            recovered.append({
                "cell_id": next_id,
                "bbox_local": [0, 0, 0, 0],
                "bbox_page": [0, 0, 0, 0],
                "confidence": 0.0,
                "text": "",
                "ocr_confidence": 0.0,
                "row": row,
                "col": col,
                "rowspan": 1,
                "colspan": 1,
                "is_header": row == 0,
                "is_empty": True,
                "synthetic": True,
            })
            next_id += 1

    for cell in recovered:
        if cell.get("synthetic"):
            continue
        if cell.get("text", "").strip():
            cell["is_empty"] = False
            continue
        x1, y1, x2, y2 = cell["bbox_local"]
        if x2 <= x1 or y2 <= y1:
            cell["is_empty"] = True
            continue
        patch = crop[y1:y2, x1:x2]
        cell["is_empty"] = _is_empty_patch(
            patch, std_thresh, mean_thresh, ink_ratio_thresh
        )

    recovered.sort(key=lambda c: (c.get("row", 0), c.get("col", 0)))
    return recovered


def decode_table_structure(
    crop: np.ndarray,
    cells: List[dict],
    cfg: Optional[dict] = None,
    *,
    cells_prepared: bool = False,
) -> dict:
    """Assign grid layout and build relation graph for one table."""
    cfg = cfg or {}
    st = cfg.get("structure", {})
    working = [dict(c) for c in cells]

    if not cells_prepared:
        working = filter_cell_detections(working, cfg, bbox_key="bbox_local")

        for i, cell in enumerate(working):
            cell["cell_id"] = i

        assign_grid(
            working,
            row_gap_ratio=float(st.get("row_gap_ratio", 0.45)),
            col_gap_ratio=float(st.get("col_gap_ratio", 0.45)),
            allow_span=bool(st.get("allow_span", False)),
            col_mutex_thresh=float(st.get("col_mutex_thresh", 0.35)),
        )

    # Orphan-row merge needs OCR text; skip if texts are still empty.
    has_text = any((c.get("text") or "").strip() for c in working)
    if has_text and st.get("merge_orphan_rows", True):
        working = merge_orphan_rows(
            working,
            max_fill=int(st.get("orphan_max_fill", 1)),
            max_vgap_ratio=float(st.get("orphan_max_vgap_ratio", 1.0)),
        )
        working = merge_same_slot_cells(
            working, iou_thresh=float(st.get("slot_merge_iou", 0.3))
        )
    if st.get("infer_rowspan", True):
        working = infer_rowspans_from_height(
            working,
            height_ratio=float(st.get("rowspan_height_ratio", 1.6)),
        )

    if st.get("recover_empty_cells", True):
        working = recover_empty_cells(working, crop, cfg)

    graph = build_cell_graph(working)
    n_rows = max((int(c.get("row", 0)) + int(c.get("rowspan", 1)) for c in working), default=0)
    n_cols = max((int(c.get("col", 0)) + int(c.get("colspan", 1)) for c in working), default=0)

    logger.info(
        "Structure: cells=%d grid=%dx%d edges=%d",
        len(working),
        n_rows,
        n_cols,
        len(graph["edges"]),
    )

    return {
        "cells": working,
        "grid": {"rows": n_rows, "cols": n_cols},
        "graph": graph,
    }
