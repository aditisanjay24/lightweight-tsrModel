"""Turn an Ultralytics result into the decoder's object list."""
from __future__ import annotations

from typing import Iterable, List, Optional, Sequence

from src.pubtables.voc import COMPLEX_CLASSES, STRUCTURE_CLASSES

SPAN_LABELS = frozenset(COMPLEX_CLASSES)


def yolo_result_to_objects(result, min_conf: float = 0.0) -> List[dict]:
    names = result.names or {i: n for i, n in enumerate(STRUCTURE_CLASSES)}
    objects: List[dict] = []
    if result.boxes is None:
        return objects
    for box in result.boxes:
        score = float(box.conf[0])
        if score < min_conf:
            continue
        cls = int(box.cls[0])
        x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
        objects.append(
            {
                "label": names[cls],
                "bbox": [x1, y1, x2, y2],
                "score": score,
            }
        )
    return objects


def filter_objects(
    objects: Sequence[dict],
    *,
    min_conf: float = 0.0,
    span_conf: Optional[float] = None,
    span_labels: Iterable[str] = SPAN_LABELS,
) -> List[dict]:
    """Keep row/column/header boxes at ``min_conf`` and span boxes at ``span_conf``.

    Ground-truth XML objects have no score and are treated as 1.0.
    """
    labels = set(span_labels)
    span_floor = min_conf if span_conf is None else span_conf
    kept: List[dict] = []
    for obj in objects:
        score = float(obj.get("score", 1.0))
        floor = span_floor if obj.get("label") in labels else min_conf
        if score >= floor:
            kept.append(obj)
    return kept
