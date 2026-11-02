"""
Page-level preprocessing (deskew + denoise/contrast) ported from
D:\\ML\\medical_bill_extraction\\pipeline\\preprocessing.py.

This module is standalone and opt-in:
- It is NOT imported by src/pipeline, src/detection, src/ocr, or src/structure.
- It only runs when you call scripts/preprocess_pages.py explicitly.
- Output is always a 3-channel BGR image (same shape/dtype family as
  cv2.imread), so it can be dropped straight into the existing pipeline
  without touching any detection/OCR/structure code.

Rollback: stop running scripts/preprocess_pages.py (or delete this
folder) and the rest of the project behaves exactly as before.
"""
from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def deskew_image(image: np.ndarray, *, min_angle: float = 0.5, max_angle: float = 15.0) -> np.ndarray:
    """
    Detect small text-block rotation and straighten the page.

    Ported from medical_bill_extraction's deskew_image(), adapted to
    operate on (and return) a color BGR image instead of grayscale,
    so downstream YOLO/OCR code that expects 3 channels is unaffected.
    """
    if image is None or image.size == 0:
        return image

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    bitwise_not = cv2.bitwise_not(gray)
    thresh = cv2.threshold(bitwise_not, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]

    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) == 0:
        return image

    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    if min_angle < abs(angle) < max_angle:
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            image,
            matrix,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        logger.info("Deskewed page by %.2f degrees", angle)
        return rotated

    return image


def denoise_and_enhance(
    image: np.ndarray,
    *,
    clahe_clip: float = 2.0,
    clahe_tile: int = 8,
    denoise_h: float = 10.0,
) -> np.ndarray:
    """
    CLAHE contrast + non-local-means denoise, ported from
    medical_bill_extraction's preprocess_image().

    Returns a 3-channel BGR image (grayscale result converted back)
    so it stays compatible with cv2.imread-based downstream code.
    """
    if image is None or image.size == 0:
        return image

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(clahe_tile, clahe_tile))
    enhanced = clahe.apply(gray)
    denoised = cv2.fastNlMeansDenoising(enhanced, h=denoise_h)
    return cv2.cvtColor(denoised, cv2.COLOR_GRAY2BGR)


def preprocess_page(
    image: np.ndarray,
    *,
    deskew: bool = True,
    denoise: bool = True,
    clahe_clip: float = 2.0,
    clahe_tile: int = 8,
    denoise_h: float = 10.0,
    min_skew_deg: float = 0.5,
    max_skew_deg: float = 15.0,
) -> np.ndarray:
    """Apply deskew and/or denoise+contrast to one page image. Returns BGR."""
    out = image
    if deskew:
        out = deskew_image(out, min_angle=min_skew_deg, max_angle=max_skew_deg)
    if denoise:
        out = denoise_and_enhance(
            out,
            clahe_clip=clahe_clip,
            clahe_tile=clahe_tile,
            denoise_h=denoise_h,
        )
    return out


def preprocess_page_with_cfg(image: np.ndarray, cfg: Optional[dict] = None) -> np.ndarray:
    """Same as preprocess_page but reads settings from a config dict
    (e.g. the `preprocessing:` section of config.yaml)."""
    cfg = cfg or {}
    return preprocess_page(
        image,
        deskew=bool(cfg.get("deskew", True)),
        denoise=bool(cfg.get("denoise", True)),
        clahe_clip=float(cfg.get("clahe_clip", 2.0)),
        clahe_tile=int(cfg.get("clahe_tile", 8)),
        denoise_h=float(cfg.get("denoise_h", 10.0)),
        min_skew_deg=float(cfg.get("min_skew_deg", 0.5)),
        max_skew_deg=float(cfg.get("max_skew_deg", 15.0)),
    )
