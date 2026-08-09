from pathlib import Path
import logging
from typing import Optional, Union

import numpy as np
from ultralytics import YOLO

from src.config import load_config
from src.detection.nms import nms

logger = logging.getLogger(__name__)


class CellDetector:
    def __init__(self, weights: Optional[Union[str, Path]] = None, cfg: Optional[dict] = None):
        self.cfg = cfg or load_config()
        cd = self.cfg["cell_detector"]
        w = Path(weights or self.cfg["paths"]["cell_weights"])
        if not w.exists():
            w = Path(cd["model"])
        self.model = YOLO(str(w))
        self.imgsz = cd["imgsz"]
        self.conf = cd["conf"]
        self.iou = cd["iou"]
        self.class_name = cd.get("class_name", "cell")

    def _boxes_from_result(self, results) -> list[dict]:
        cells: list[dict] = []
        if results.boxes is None:
            return cells

        names = results.names
        th, tw = results.orig_shape[:2]

        for b in results.boxes:
            cls_id = int(b.cls.item())
            if names[cls_id] != self.class_name:
                continue
            x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(tw, x2), min(th, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            cells.append({
                "bbox_local": [x1, y1, x2, y2],
                "confidence": float(b.conf.item()),
            })
        return cells

    def predict(self, table_crop: np.ndarray, device: Optional[str] = None) -> list[dict]:
        device = device or self.cfg["inference"]["device"]
        inf = self.cfg.get("inference", {})
        max_cells = int(inf.get("max_cells_per_table", 300))

        results = self.model.predict(
            source=table_crop,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            device=device,
            verbose=False,
        )[0]
        cells = nms(self._boxes_from_result(results), self.iou, bbox_key="bbox_local")

        if cells:
            cells.sort(key=lambda c: (c["bbox_local"][1], c["bbox_local"][0]))
            return cells[:max_cells]

        fallback_conf = float(inf.get("cell_conf_fallback", 0.001))
        logger.warning(
            "No cells at conf=%.3f; retrying with conf=%.4f.",
            self.conf,
            fallback_conf,
        )
        results = self.model.predict(
            source=table_crop,
            imgsz=self.imgsz,
            conf=fallback_conf,
            iou=self.iou,
            device=device,
            verbose=False,
            max_det=max_cells,
        )[0]
        cells = self._boxes_from_result(results)
        if not cells:
            return []

        best_conf = max(c["confidence"] for c in cells)
        rel_floor = float(inf.get("cell_conf_relative_floor", 0.5))
        abs_floor = float(inf.get("cell_conf_absolute_floor", 0.03))
        score_floor = max(abs_floor, best_conf * rel_floor)
        cells = [c for c in cells if c["confidence"] >= score_floor]
        cells = nms(cells, self.iou, bbox_key="bbox_local")
        cells.sort(key=lambda c: (c["bbox_local"][1], c["bbox_local"][0]))
        return cells[:max_cells]

    @staticmethod
    def to_page_coords(cells: list[dict], table_bbox: list[int]) -> list[dict]:
        ox, oy = table_bbox[0], table_bbox[1]
        out = []
        for c in cells:
            x1, y1, x2, y2 = c["bbox_local"]
            out.append({**c, "bbox_page": [x1 + ox, y1 + oy, x2 + ox, y2 + oy]})
        return out
