"""Shared box utilities for table and cell detectors."""


def iou(a: list[int], b: list[int]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def box_area(bbox: list[int]) -> int:
    return max(0, bbox[2] - bbox[0]) * max(0, bbox[3] - bbox[1])


def nms(boxes: list[dict], iou_thresh: float = 0.5, bbox_key: str = "bbox") -> list[dict]:
    kept: list[dict] = []
    for candidate in sorted(boxes, key=lambda x: x["confidence"], reverse=True):
        cb = candidate[bbox_key]
        if all(iou(cb, k[bbox_key]) < iou_thresh for k in kept):
            kept.append(candidate)
    return kept


def containment_ratio(inner: list[int], outer: list[int]) -> float:
    """Fraction of inner box area inside outer box."""
    x1 = max(inner[0], outer[0])
    y1 = max(inner[1], outer[1])
    x2 = min(inner[2], outer[2])
    y2 = min(inner[3], outer[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    inner_area = box_area(inner)
    if inner_area == 0:
        return 0.0
    return inter / inner_area


def suppress_containers(
    boxes: list[dict],
    min_children: int = 2,
    contain_thresh: float = 0.5,
    bbox_key: str = "bbox",
) -> list[dict]:
    """Drop large boxes that wrap multiple smaller cell detections (column wrappers)."""
    if len(boxes) <= 1:
        return boxes

    drop: set[int] = set()
    for i, parent in enumerate(boxes):
        if i in drop:
            continue
        pb = parent[bbox_key]
        if box_area(pb) == 0:
            continue
        children = 0
        for j, child in enumerate(boxes):
            if i == j or j in drop:
                continue
            cb = child[bbox_key]
            if containment_ratio(cb, pb) >= contain_thresh:
                children += 1
        if children >= min_children:
            drop.add(i)

    kept = [box for idx, box in enumerate(boxes) if idx not in drop]
    kept.sort(key=lambda x: x.get("confidence", 0.0), reverse=True)
    return kept


def suppress_nested(boxes: list[dict], contain_thresh: float = 0.8, bbox_key: str = "bbox") -> list[dict]:
    """Drop smaller boxes mostly contained inside a larger kept box."""
    if len(boxes) <= 1:
        return boxes

    sorted_boxes = sorted(boxes, key=lambda x: box_area(x[bbox_key]), reverse=True)
    kept: list[dict] = []
    for candidate in sorted_boxes:
        cb = candidate[bbox_key]
        ca = box_area(cb)
        if ca == 0:
            continue
        nested = False
        for parent in kept:
            pb = parent[bbox_key]
            x1 = max(cb[0], pb[0])
            y1 = max(cb[1], pb[1])
            x2 = min(cb[2], pb[2])
            y2 = min(cb[3], pb[3])
            inter = max(0, x2 - x1) * max(0, y2 - y1)
            if inter / ca >= contain_thresh:
                nested = True
                break
        if not nested:
            kept.append(candidate)
    kept.sort(key=lambda x: x["confidence"], reverse=True)
    return kept
