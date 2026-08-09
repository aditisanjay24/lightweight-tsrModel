"""Per-cell OCR using PaddleOCR with preprocessing upgrades."""
from __future__ import annotations

import logging
import re
from typing import List, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class CellOCR:
    def __init__(self, cfg: Optional[dict] = None):
        self.cfg = cfg or {}
        ocr_cfg = self.cfg.get("ocr", {})
        self.lang = ocr_cfg.get("lang", "en")
        self.use_angle_cls = bool(ocr_cfg.get("use_angle_cls", True))
        self.pad_px = int(ocr_cfg.get("pad_px", 8))
        self.min_crop_px = int(ocr_cfg.get("min_crop_px", 3))
        self.min_upscale_px = int(ocr_cfg.get("min_upscale_px", 48))
        self.max_upscale = float(ocr_cfg.get("max_upscale", 4.0))
        self.preprocess = bool(ocr_cfg.get("preprocess", True))
        self.clahe_clip = float(ocr_cfg.get("clahe_clip", 2.0))
        self._engine = None
        self._available: Optional[bool] = None

    def _init_engine(self) -> bool:
        if self._available is not None:
            return self._available
        try:
            from paddleocr import PaddleOCR

            device = self.cfg.get("inference", {}).get("device", "cpu")
            use_gpu = device not in ("cpu", "")
            self._engine = PaddleOCR(
                use_angle_cls=self.use_angle_cls,
                lang=self.lang,
                use_gpu=use_gpu,
                show_log=False,
            )
            self._available = True
            logger.info("PaddleOCR ready (lang=%s, gpu=%s)", self.lang, use_gpu)
        except Exception as exc:
            self._available = False
            logger.warning(
                "PaddleOCR unavailable (%s). Cells will have empty text. "
                "Install: pip install paddlepaddle paddleocr",
                exc,
            )
        return self._available

    def _crop_cell(self, image: np.ndarray, bbox: List[int]) -> np.ndarray:
        h, w = image.shape[:2]
        x1, y1, x2, y2 = bbox
        x1 = max(0, x1 - self.pad_px)
        y1 = max(0, y1 - self.pad_px)
        x2 = min(w, x2 + self.pad_px)
        y2 = min(h, y2 + self.pad_px)
        if x2 - x1 < self.min_crop_px or y2 - y1 < self.min_crop_px:
            return np.empty((0, 0, 3), dtype=image.dtype)
        return image[y1:y2, x1:x2]

    def _prepare_crop(self, crop: np.ndarray) -> np.ndarray:
        if crop.size == 0:
            return crop

        if self.preprocess:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            clahe = cv2.createCLAHE(clipLimit=self.clahe_clip, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            crop = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

        h, w = crop.shape[:2]
        min_side = min(h, w)
        if min_side >= self.min_upscale_px:
            return crop
        scale = min(self.max_upscale, self.min_upscale_px / max(min_side, 1))
        if scale <= 1.0:
            return crop
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        return cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    @staticmethod
    def _postprocess_text(text: str) -> str:
        text = text.strip()
        if not text:
            return text
        # Insert spaces in glued dates: 12June2012 -> 12 June 2012
        text = re.sub(
            r"(?i)(\d{1,2})(January|February|March|April|May|June|July|August|September|October|November|December)(\d{2,4})",
            r"\1 \2 \3",
            text,
        )
        text = re.sub(r"\s+", " ", text)
        return text

    def _read_text(self, crop: np.ndarray) -> tuple[str, float]:
        if crop.size == 0 or not self._init_engine():
            return "", 0.0

        crop = self._prepare_crop(crop)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        result = self._engine.ocr(rgb, cls=self.use_angle_cls)
        if not result or not result[0]:
            return "", 0.0

        lines: List[str] = []
        scores: List[float] = []
        for line in result[0]:
            if not line or len(line) < 2:
                continue
            text_part = line[1]
            if isinstance(text_part, (list, tuple)) and text_part:
                lines.append(str(text_part[0]))
                if len(text_part) > 1:
                    try:
                        scores.append(float(text_part[1]))
                    except (TypeError, ValueError):
                        pass
            elif isinstance(text_part, str):
                lines.append(text_part)

        text = " ".join(part.strip() for part in lines if part.strip())
        text = self._postprocess_text(text)
        conf = float(sum(scores) / len(scores)) if scores else (0.9 if text else 0.0)
        return text, conf

    def enrich_cells(self, crop: np.ndarray, cells: List[dict]) -> List[dict]:
        enriched: List[dict] = []
        for cell in cells:
            out = dict(cell)
            if out.get("synthetic"):
                out.setdefault("text", "")
                out.setdefault("ocr_confidence", 0.0)
                enriched.append(out)
                continue
            patch = self._crop_cell(crop, out["bbox_local"])
            text, conf = self._read_text(patch)
            out["text"] = text
            out["ocr_confidence"] = conf
            enriched.append(out)
        return enriched
