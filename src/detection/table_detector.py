from pathlib import Path
import logging
from typing import Optional, Union

import cv2
import numpy as np
from ultralytics import YOLO

from src.config import load_config
from src.detection.nms import nms, suppress_nested

logger = logging.getLogger(__name__)


class TableDetector:

    def __init__(self, weights: Optional[Union[str, Path]] = None, cfg: Optional[dict] = None):
        self.cfg = cfg or load_config()
        td = self.cfg["table_detector"]
        w = Path(weights or self.cfg["paths"]["table_weights"])
        if not w.exists():
            w = Path(td["model"])
        self.model = YOLO(str(w))
        self.imgsz = td["imgsz"]
        self.conf = td["conf"]
        self.iou = td["iou"]
        self.class_name = td.get("class_name", "table")

    def _boxes_from_result(
        self,
        results,
        min_area: float,
        max_area: float,
    ) -> list[dict]:
        boxes: list[dict] = []
        if results.boxes is None:
            return boxes

        names = results.names
        for b in results.boxes:
            cls_id = int(b.cls.item())
            label = names[cls_id]
            if label != self.class_name:
                continue
            x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
            area = (x2 - x1) * (y2 - y1)
            if area < min_area or area > max_area:
                continue
            boxes.append({
                "bbox": [x1, y1, x2, y2],
                "confidence": float(b.conf.item()),
                "label": label,
            })
        return boxes

    def _postprocess(self, boxes: list[dict], max_tables: int) -> list[dict]:
        boxes = nms(boxes, self.iou)
        boxes = suppress_nested(boxes)
        boxes.sort(key=lambda x: x["confidence"], reverse=True)
        return boxes[:max_tables]

    def predict(self, image: np.ndarray, device: Optional[str] = None) -> list[dict]:
        device = device or self.cfg["inference"]["device"]
        h, w = image.shape[:2]
        page_area = h * w
        min_area = self.cfg["crop"]["min_table_area_ratio"] * page_area
        inf = self.cfg.get("inference", {})
        max_area = float(inf.get("max_table_area_ratio", 0.55)) * page_area
        max_tables = int(inf.get("max_tables", 2))

        results = self.model.predict(
            source=image,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            device=device,
            verbose=False,
        )[0]
        boxes = self._postprocess(
            self._boxes_from_result(results, min_area, max_area),
            max_tables,
        )
        if boxes:
            return boxes

        fallback_conf = float(inf.get("table_conf_fallback", 0.001))
        logger.warning(
            "No tables at conf=%.3f; retrying with conf=%.4f (max_tables=%d).",
            self.conf,
            fallback_conf,
            max_tables,
        )
        results = self.model.predict(
            source=image,
            imgsz=self.imgsz,
            conf=fallback_conf,
            iou=self.iou,
            device=device,
            verbose=False,
            max_det=300,
        )[0]
        boxes = self._boxes_from_result(results, min_area, max_area)
        if not boxes:
            return []

        best_conf = max(b["confidence"] for b in boxes)
        rel_floor = float(inf.get("table_conf_relative_floor", 0.5))
        abs_floor = float(inf.get("table_conf_absolute_floor", 0.005))
        score_floor = max(abs_floor, best_conf * rel_floor)
        boxes = [b for b in boxes if b["confidence"] >= score_floor]
        boxes = self._postprocess(boxes, max_tables)
        if boxes:
            return boxes

        return self._recover_precropped_table(results, min_area, page_area, max_tables)

    def _recover_precropped_table(
        self,
        results,
        min_area: float,
        page_area: float,
        max_tables: int,
    ) -> list[dict]:
        """Accept high-confidence boxes that cover most of the image (PubTables-style crops)."""
        inf = self.cfg.get("inference", {})
        min_ratio = float(inf.get("precropped_min_area_ratio", 0.70))
        min_conf = float(inf.get("precropped_min_conf", 0.15))

        candidates = self._boxes_from_result(results, min_area, page_area)
        precropped: list[dict] = []
        for box in candidates:
            x1, y1, x2, y2 = box["bbox"]
            area_ratio = ((x2 - x1) * (y2 - y1)) / page_area
            if area_ratio >= min_ratio and box["confidence"] >= min_conf:
                precropped.append(box)

        if not precropped:
            return []

        precropped.sort(key=lambda x: x["confidence"], reverse=True)
        best = precropped[0]
        logger.info(
            "Treating image as pre-cropped table (conf=%.3f, area=%.0f%% of page).",
            best["confidence"],
            100 * ((best["bbox"][2] - best["bbox"][0]) * (best["bbox"][3] - best["bbox"][1])) / page_area,
        )
        return self._postprocess(precropped, max_tables)

    @staticmethod
    def crop_table(image: np.ndarray, bbox: list[int], pad_ratio: float = 0.02) -> tuple[np.ndarray, list[int]]:
        h, w = image.shape[:2]
        x1, y1, x2, y2 = bbox
        pw = int((x2 - x1) * pad_ratio)
        ph = int((y2 - y1) * pad_ratio)
        x1 = max(0, x1 - pw)
        y1 = max(0, y1 - ph)
        x2 = min(w, x2 + pw)
        y2 = min(h, y2 + ph)
        return image[y1:y2, x1:x2].copy(), [x1, y1, x2, y2]
