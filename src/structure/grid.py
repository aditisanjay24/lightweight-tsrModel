"""Grid clustering and row/col assignment for detected cells."""
from __future__ import annotations

from collections import defaultdict
from typing import List, Optional, Sequence, Tuple

import numpy as np


def bbox_center(bbox: Sequence[int]) -> Tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def bbox_size(bbox: Sequence[int]) -> Tuple[int, int]:
    x1, y1, x2, y2 = bbox
    return max(0, x2 - x1), max(0, y2 - y1)


def _axis_overlap_ratio(a1: float, a2: float, b1: float, b2: float) -> float:
    inter = min(a2, b2) - max(a1, b1)
    if inter <= 0:
        return 0.0
    narrower = min(a2 - a1, b2 - b1)
    return float(inter) / max(narrower, 1.0)


def cluster_centers(values: Sequence[float], gap: float) -> List[float]:
    """Cluster 1D values. Compare to the cluster median to avoid chain-merging."""
    if not values:
        return []
    sorted_vals = sorted(values)
    clusters: List[List[float]] = [[sorted_vals[0]]]
    for value in sorted_vals[1:]:
        med = float(np.median(clusters[-1]))
        if value - med <= gap:
            clusters[-1].append(value)
        else:
            clusters.append([value])
    return [float(np.median(cluster)) for cluster in clusters]


def nearest_index(value: float, centers: Sequence[float]) -> int:
    if not centers:
        return 0
    return min(range(len(centers)), key=lambda i: abs(centers[i] - value))


def _index_prefer_inside(
    value: float,
    lo: float,
    hi: float,
    centers: Sequence[float],
) -> int:
    """Prefer a center that lies inside the box; otherwise nearest."""
    if not centers:
        return 0
    inside = [i for i, c in enumerate(centers) if lo <= c <= hi]
    if len(inside) == 1:
        return inside[0]
    if inside:
        return min(inside, key=lambda i: abs(centers[i] - value))
    return nearest_index(value, centers)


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


def _stamp_assignment(
    cells: List[dict],
    row_centers: Sequence[float],
    col_centers: Sequence[float],
    *,
    allow_span: bool,
    med_w: float,
    med_h: float,
) -> None:
    for cell in cells:
        x1, y1, x2, y2 = cell["bbox_local"]
        cx, cy = bbox_center(cell["bbox_local"])
        col = _index_prefer_inside(cx, x1, x2, col_centers)
        row = _index_prefer_inside(cy, y1, y2, row_centers)
        cell["row"] = row
        cell["col"] = col
        if allow_span:
            cell["rowspan"] = span_along_axis(y1, y2, row_centers, med_h)
            cell["colspan"] = span_along_axis(x1, x2, col_centers, med_w)
        else:
            cell["rowspan"] = 1
            cell["colspan"] = 1
        cell["is_header"] = row == 0


def _split_overpacked_axis(
    cells: List[dict],
    centers: Sequence[float],
    *,
    axis: str,
    overlap_thresh: float = 0.4,
) -> List[float]:
    """Split a row/col when several slots contain side-by-side (or stacked) boxes."""
    if len(centers) <= 0:
        return list(centers)

    coord = 0 if axis == "col" else 1
    key_idx = "col" if axis == "col" else "row"
    other_idx = "row" if axis == "col" else "col"

    buckets: dict[tuple[int, int], List[dict]] = defaultdict(list)
    for cell in cells:
        buckets[(int(cell.get(key_idx, 0)), int(cell.get(other_idx, 0)))].append(cell)

    new_centers: List[float] = []
    for ci, center in enumerate(centers):
        packed: List[List[dict]] = []
        for (axis_i, _other), group in buckets.items():
            if axis_i != ci or len(group) < 2:
                continue
            ordered = sorted(group, key=lambda c: bbox_center(c["bbox_local"])[coord])
            side_by_side = False
            for a, b in zip(ordered, ordered[1:]):
                aa = a["bbox_local"]
                bb = b["bbox_local"]
                if axis == "col":
                    ov = _axis_overlap_ratio(aa[0], aa[2], bb[0], bb[2])
                else:
                    ov = _axis_overlap_ratio(aa[1], aa[3], bb[1], bb[3])
                if ov < overlap_thresh:
                    side_by_side = True
                    break
            if side_by_side:
                packed.append(ordered)

        if not packed:
            new_centers.append(float(center))
            continue

        lefts: List[float] = []
        rights: List[float] = []
        for group in packed:
            ordered = sorted(group, key=lambda c: bbox_center(c["bbox_local"])[coord])
            gaps = [
                (
                    bbox_center(ordered[i + 1]["bbox_local"])[coord]
                    - bbox_center(ordered[i]["bbox_local"])[coord],
                    i,
                )
                for i in range(len(ordered) - 1)
            ]
            _, split_at = max(gaps)
            lefts.extend(bbox_center(c["bbox_local"])[coord] for c in ordered[: split_at + 1])
            rights.extend(bbox_center(c["bbox_local"])[coord] for c in ordered[split_at + 1 :])

        if lefts and rights and float(np.median(rights)) - float(np.median(lefts)) > 1.0:
            new_centers.append(float(np.median(lefts)))
            new_centers.append(float(np.median(rights)))
        else:
            new_centers.append(float(center))

    return sorted(new_centers)


def _merge_mutex_columns(
    cells: List[dict],
    col_centers: Sequence[float],
    *,
    cooccur_thresh: float = 0.35,
    x_overlap_thresh: float = 0.25,
) -> List[float]:
    """Merge adjacent columns that occupy the same x-band and rarely co-occur.

    Used for split text fragments of one logical cell. Columns that sit side by
    side (No. vs Description) are left alone even if detections are sparse.
    """
    centers = [float(c) for c in col_centers]
    if len(centers) <= 1:
        return centers

    def col_x_range(col: int) -> Optional[Tuple[float, float]]:
        xs = [c["bbox_local"] for c in cells if int(c.get("col", -1)) == col]
        if not xs:
            return None
        return float(min(b[0] for b in xs)), float(max(b[2] for b in xs))

    changed = True
    while changed and len(centers) > 1:
        changed = False
        n = len(centers)
        filled: List[set] = [set() for _ in range(n)]
        for cell in cells:
            filled[int(cell.get("col", 0))].add(int(cell.get("row", 0)))
        for i in range(n - 1):
            a, b = filled[i], filled[i + 1]
            if not a or not b:
                continue
            ra, rb = col_x_range(i), col_x_range(i + 1)
            if not ra or not rb:
                continue
            if _axis_overlap_ratio(ra[0], ra[1], rb[0], rb[1]) < x_overlap_thresh:
                continue
            inter = len(a & b)
            denom = min(len(a), len(b))
            if denom and (inter / denom) < cooccur_thresh:
                merged = 0.5 * (centers[i] + centers[i + 1])
                centers = centers[:i] + [merged] + centers[i + 2 :]
                changed = True
                break
        if changed:
            for cell in cells:
                x1, _, x2, _ = cell["bbox_local"]
                cx = bbox_center(cell["bbox_local"])[0]
                cell["col"] = _index_prefer_inside(cx, x1, x2, centers)
    return centers


def assign_grid(
    cells: List[dict],
    *,
    row_gap_ratio: float = 0.45,
    col_gap_ratio: float = 0.45,
    allow_span: bool = False,
    refine: bool = True,
    col_mutex_thresh: float = 0.35,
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

    _stamp_assignment(
        cells, row_centers, col_centers,
        allow_span=allow_span, med_w=med_w, med_h=med_h,
    )

    if refine:
        for _ in range(3):
            prev = (tuple(row_centers), tuple(col_centers))
            col_centers = _split_overpacked_axis(cells, col_centers, axis="col")
            _stamp_assignment(
                cells, row_centers, col_centers,
                allow_span=allow_span, med_w=med_w, med_h=med_h,
            )
            col_centers = _merge_mutex_columns(
                cells, col_centers, cooccur_thresh=col_mutex_thresh,
            )
            _stamp_assignment(
                cells, row_centers, col_centers,
                allow_span=allow_span, med_w=med_w, med_h=med_h,
            )
            if (tuple(row_centers), tuple(col_centers)) == prev:
                break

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
