"""Filter raw cell detections before structure decoding."""
from __future__ import annotations

from typing import List, Optional

from src.detection.nms import nms, suppress_containers


def filter_cell_detections(
    cells: List[dict],
    cfg: Optional[dict] = None,
    *,
    bbox_key: str = "bbox_local",
) -> List[dict]:
    """Remove column-wrapper boxes and duplicate overlaps; keep per-row cells."""
    cfg = cfg or {}
    st = cfg.get("structure", {})
    cd = cfg.get("cell_detector", {})

    working = [dict(c) for c in cells]
    working = suppress_containers(
        working,
        min_children=int(st.get("container_min_children", 2)),
        contain_thresh=float(st.get("container_contain_thresh", 0.5)),
        bbox_key=bbox_key,
    )
    working = nms(working, float(cd.get("iou", 0.5)), bbox_key=bbox_key)
    return working
