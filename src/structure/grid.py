"""Grid clustering and row/col assignment for detected cells."""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np


def bbox_center(bbox: Sequence[int]) -> Tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def bbox_size(bbox: Sequence[int]) -> Tuple[int, int]:
    x1, y1, x2, y2 = bbox
    return max(0, x2 - x1), max(0, y2 - y1)


def cluster_centers(values: Sequence[float], gap: float) -> List[float]:
    if not values:
        return []
    sorted_vals = sorted(values)
    clusters: List[List[float]] = [[sorted_vals[0]]]
    for value in sorted_vals[1:]:
        if value - clusters[-1][-1] <= gap:
            clusters[-1].append(value)
        else:
            clusters.append([value])
    return [float(np.median(cluster)) for cluster in clusters]


def nearest_index(value: float, centers: Sequence[float]) -> int:
    if not centers:
        return 0
    return min(range(len(centers)), key=lambda i: abs(centers[i] - value))


def span_along_axis(
    start: int,
    end: int,
    centers: Sequence[float],
    median_size: float,
) -> int:
    """Count grid lines covered by a bbox edge range."""
    if not centers or median_size <= 0:
        return 1
    covered = [i for i, center in enumerate(centers) if start <= center <= end]
    if covered:
        return max(1, covered[-1] - covered[0] + 1)
    width = end - start
    return max(1, int(round(width / median_size)))


def assign_grid(
    cells: List[dict],
    *,
    row_gap_ratio: float = 0.45,
    col_gap_ratio: float = 0.45,
    allow_span: bool = False,
) -> Tuple[List[float], List[float]]:
    if not cells:
        return [], []

    widths = [bbox_size(c["bbox_local"])[0] for c in cells]
    heights = [bbox_size(c["bbox_local"])[1] for c in cells]
    med_w = float(np.median(widths)) or 1.0
    med_h = float(np.median(heights)) or 1.0

    col_centers = cluster_centers(
        [bbox_center(c["bbox_local"])[0] for c in cells],
        gap=col_gap_ratio * med_w,
    )
    row_centers = cluster_centers(
        [bbox_center(c["bbox_local"])[1] for c in cells],
        gap=row_gap_ratio * med_h,
    )

    for cell in cells:
        x1, y1, x2, y2 = cell["bbox_local"]
        cx, cy = bbox_center(cell["bbox_local"])
        col = nearest_index(cx, col_centers)
        row = nearest_index(cy, row_centers)
        cell["row"] = row
        cell["col"] = col
        if allow_span:
            cell["rowspan"] = span_along_axis(y1, y2, row_centers, med_h)
            cell["colspan"] = span_along_axis(x1, x2, col_centers, med_w)
        else:
            cell["rowspan"] = 1
            cell["colspan"] = 1
        cell["is_header"] = row == 0

    _resolve_span_conflicts(cells)
    return row_centers, col_centers


def _resolve_span_conflicts(cells: List[dict]) -> None:
    """Force span=1 when another cell occupies an intermediate grid slot."""
    for cell in cells:
        row = int(cell.get("row", 0))
        col = int(cell.get("col", 0))
        rowspan = int(cell.get("rowspan", 1))
        colspan = int(cell.get("colspan", 1))
        for other in cells:
            if other is cell:
                continue
            orow = int(other.get("row", 0))
            ocol = int(other.get("col", 0))
            if colspan > 1 and row == orow and col < ocol < col + colspan:
                cell["colspan"] = 1
            if rowspan > 1 and col == ocol and row < orow < row + rowspan:
                cell["rowspan"] = 1
