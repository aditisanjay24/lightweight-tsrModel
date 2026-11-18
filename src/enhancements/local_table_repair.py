"""
Local (no-API) table repair: whole-table OCR + smarter row merge.

Mirrors what Gemini did well when available:
  - read text from the full table crop (not tiny cell crops)
  - group multi-line descriptions with their numeric neighbors into one row

Isolated, opt-in:
- NOT imported by the core pipeline by default.
- Only used by scripts/run_pipeline_local_repair.py.
- Keeps YOLO cell geometry (bboxes / cols); rewrites text + logical rows.

Rollback: stop running the script (or delete this file).
"""
from __future__ import annotations

import logging
import re
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def _bbox_from_poly(poly) -> List[int]:
    xs = [float(p[0]) for p in poly]
    ys = [float(p[1]) for p in poly]
    return [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]


def _center(bbox: List[int]) -> Tuple[float, float]:
    return (bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0


def _contains(outer: List[int], cx: float, cy: float, *, pad: float = 2.0) -> bool:
    return (
        outer[0] - pad <= cx <= outer[2] + pad
        and outer[1] - pad <= cy <= outer[3] + pad
    )


def _area(bbox: List[int]) -> float:
    return max(0, bbox[2] - bbox[0]) * max(0, bbox[3] - bbox[1])


def _iou(a: List[int], b: List[int]) -> float:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    if inter <= 0:
        return 0.0
    union = _area(a) + _area(b) - inter
    return inter / union if union > 0 else 0.0


def _postprocess_text(text: str) -> str:
    text = re.sub(r"\s+", " ", (text or "").strip())
    return text


def _cy_in_desc_band(cells: List[dict], dy1: float, dy2: float) -> bool:
    for c in cells:
        bb = c.get("bbox_local")
        if not bb:
            continue
        cy = (bb[1] + bb[3]) / 2.0
        if dy1 <= cy <= dy2:
            return True
    return False


class LocalTableRepair:
    """Whole-table PaddleOCR + assign into YOLO cells + logical row merge."""

    def __init__(self, cfg: Optional[dict] = None):
        self.cfg = cfg or {}
        ocr_cfg = self.cfg.get("ocr", {})
        lcfg = self.cfg.get("local_repair", {})
        self.lang = ocr_cfg.get("lang", "en")
        self.use_angle_cls = bool(ocr_cfg.get("use_angle_cls", True))
        self.min_ocr_conf = float(lcfg.get("min_ocr_conf", 0.4))
        self.min_iou = float(lcfg.get("min_iou", 0.05))
        self.desc_height_ratio = float(lcfg.get("desc_height_ratio", 1.35))
        self.replace_weak_only = bool(lcfg.get("replace_weak_only", False))
        self.weak_text_len = int(lcfg.get("weak_text_len", 3))
        self._engine = None
        self._available: Optional[bool] = None

    def _init_engine(self) -> bool:
        if self._available is not None:
            return self._available
        try:
            import torch  # load Torch DLLs before Paddle; the reverse breaks shm.dll
            import paddle
            from paddleocr import PaddleOCR

            device = self.cfg.get("inference", {}).get("device", "cpu")
            use_gpu = device not in ("cpu", "") and paddle.is_compiled_with_cuda()
            self._engine = PaddleOCR(
                use_angle_cls=self.use_angle_cls,
                lang=self.lang,
                use_gpu=use_gpu,
                show_log=False,
            )
            self._available = True
            logger.info("Local repair OCR ready (lang=%s, gpu=%s)", self.lang, use_gpu)
        except Exception as exc:
            self._available = False
            logger.warning("Local repair OCR unavailable: %s", exc)
        return self._available

    def _run_full_ocr(self, table_crop_bgr: np.ndarray) -> List[dict]:
        if not self._init_engine() or table_crop_bgr is None or table_crop_bgr.size == 0:
            return []

        # Mild upscale helps small invoice text without changing layout ratios.
        h, w = table_crop_bgr.shape[:2]
        scale = 1.0
        if max(h, w) < 1200:
            scale = min(2.0, 1200.0 / max(h, w))
        if scale > 1.01:
            table_crop_bgr = cv2.resize(
                table_crop_bgr,
                (int(round(w * scale)), int(round(h * scale))),
                interpolation=cv2.INTER_CUBIC,
            )

        rgb = cv2.cvtColor(table_crop_bgr, cv2.COLOR_BGR2RGB)
        result = self._engine.ocr(rgb, cls=self.use_angle_cls)
        if not result or not result[0]:
            return []

        fragments: List[dict] = []
        for line in result[0]:
            if not line or len(line) < 2:
                continue
            poly, text_part = line[0], line[1]
            text, conf = "", 0.0
            if isinstance(text_part, (list, tuple)) and text_part:
                text = str(text_part[0] or "")
                try:
                    conf = float(text_part[1]) if len(text_part) > 1 else 0.9
                except (TypeError, ValueError):
                    conf = 0.9
            elif isinstance(text_part, str):
                text, conf = text_part, 0.9
            text = _postprocess_text(text)
            if not text or conf < self.min_ocr_conf:
                continue
            bbox = _bbox_from_poly(poly)
            if scale > 1.01:
                bbox = [int(round(v / scale)) for v in bbox]
            fragments.append({"bbox": bbox, "text": text, "confidence": conf})
        return fragments

    def _assign_text(
        self,
        cells: List[dict],
        fragments: List[dict],
    ) -> List[dict]:
        out = [dict(c) for c in cells]
        real = [
            c for c in out
            if not c.get("synthetic")
            and c.get("bbox_local")
            and c["bbox_local"][2] > c["bbox_local"][0]
            and c["bbox_local"][3] > c["bbox_local"][1]
        ]
        if not real or not fragments:
            return out

        # Fresh text from whole-table OCR (do not keep truncated per-cell OCR).
        if not self.replace_weak_only:
            for cell in real:
                cell["text"] = ""
                cell["ocr_confidence"] = 0.0
                cell["is_empty"] = True

        # Column / row anchors from detection geometry (stable even when text is wrong).
        col_xs: Dict[int, List[float]] = {}
        row_ys: Dict[int, List[float]] = {}
        slot: Dict[Tuple[int, int], dict] = {}
        for cell in real:
            col = int(cell.get("col", 0))
            row = int(cell.get("row", 0))
            cx, cy = _center(cell["bbox_local"])
            col_xs.setdefault(col, []).append(cx)
            row_ys.setdefault(row, []).append(cy)
            slot[(row, col)] = cell
        col_center = {c: sum(xs) / len(xs) for c, xs in col_xs.items()}
        row_center = {r: sum(ys) / len(ys) for r, ys in row_ys.items()}

        bucket: Dict[int, List[Tuple[float, float, str, float]]] = {id(c): [] for c in real}

        def _push(cell: dict, frag: dict, fcy: float, fcx: float) -> None:
            bucket[id(cell)].append((fcy, fcx, frag["text"], frag["confidence"]))

        for frag in fragments:
            fb = frag["bbox"]
            fcx, fcy = _center(fb)

            # 1) Strict: fragment center inside a cell (prefer tightest box).
            inside = []
            for cell in real:
                bb = cell["bbox_local"]
                if _contains(bb, fcx, fcy, pad=3.0):
                    inside.append((_area(bb), cell))
            if inside:
                inside.sort(key=lambda t: t[0])
                _push(inside[0][1], frag, fcy, fcx)
                continue

            # 2) Meaningful overlap with a cell.
            overlapped = []
            for cell in real:
                iou = _iou(fb, cell["bbox_local"])
                if iou >= max(self.min_iou, 0.15):
                    overlapped.append((iou, _area(cell["bbox_local"]), cell))
            if overlapped:
                overlapped.sort(key=lambda t: (-t[0], t[1]))
                _push(overlapped[0][2], frag, fcy, fcx)
                continue

            # 3) Snap to nearest (row, col) band from geometry, then that slot's cell.
            if not col_center or not row_center:
                continue
            best_col = min(col_center, key=lambda c: abs(col_center[c] - fcx))
            best_row = min(row_center, key=lambda r: abs(row_center[r] - fcy))
            # Reject if far from both anchors (noise outside the table grid).
            if abs(col_center[best_col] - fcx) > 0.55 * max(
                1.0, max(cell["bbox_local"][2] - cell["bbox_local"][0] for cell in real)
            ):
                continue
            cell = slot.get((best_row, best_col))
            if cell is not None:
                _push(cell, frag, fcy, fcx)

        for cell in real:
            parts = bucket.get(id(cell), [])
            if not parts:
                continue
            parts.sort(key=lambda t: (t[0], t[1]))
            new_text = _postprocess_text(" ".join(p[2] for p in parts))
            new_conf = float(sum(p[3] for p in parts) / len(parts))
            old = (cell.get("text") or "").strip()
            if self.replace_weak_only and len(old) > self.weak_text_len and len(new_text) < len(old):
                continue
            cell["text"] = new_text
            cell["ocr_confidence"] = new_conf
            cell["is_empty"] = not bool(new_text)
            cell["source"] = "local_repair"
            cell["rowspan"] = 1
            cell["colspan"] = 1

        return out

    @staticmethod
    def _description_col(cells: List[dict]) -> int:
        """Widest non-empty column is usually the description column."""
        widths: Dict[int, List[float]] = {}
        for c in cells:
            if c.get("synthetic"):
                continue
            text = (c.get("text") or "").strip()
            bb = c.get("bbox_local")
            if not bb or not text:
                continue
            col = int(c.get("col", 0))
            widths.setdefault(col, []).append(float(bb[2] - bb[0]))
        if not widths:
            return 1
        scored = [
            (sum(ws) / len(ws), -col, col) for col, ws in widths.items()
        ]
        scored.sort(reverse=True)
        return scored[0][2]

    def _absorb_row(
        self,
        working: List[dict],
        target_row: int,
        source_row: int,
        by_row: Dict[int, List[dict]],
    ) -> None:
        slot = {
            (int(c.get("row", 0)), int(c.get("col", 0))): c
            for c in working
            if int(c.get("row", 0)) == target_row and not c.get("_drop")
        }
        for orphan in list(by_row.get(source_row, [])):
            if orphan.get("_drop"):
                continue
            ocol = int(orphan.get("col", 0))
            prev = slot.get((target_row, ocol))
            if prev is not None:
                prev["bbox_local"] = [
                    min(prev["bbox_local"][0], orphan["bbox_local"][0]),
                    min(prev["bbox_local"][1], orphan["bbox_local"][1]),
                    max(prev["bbox_local"][2], orphan["bbox_local"][2]),
                    max(prev["bbox_local"][3], orphan["bbox_local"][3]),
                ]
                if "bbox_page" in prev and "bbox_page" in orphan:
                    prev["bbox_page"] = [
                        min(prev["bbox_page"][0], orphan["bbox_page"][0]),
                        min(prev["bbox_page"][1], orphan["bbox_page"][1]),
                        max(prev["bbox_page"][2], orphan["bbox_page"][2]),
                        max(prev["bbox_page"][3], orphan["bbox_page"][3]),
                    ]
                pt = (prev.get("text") or "").strip()
                ot = (orphan.get("text") or "").strip()
                if ot and ot not in pt:
                    prev["text"] = f"{pt} {ot}".strip() if pt else ot
                    prev["is_empty"] = not bool(prev["text"])
                orphan["_drop"] = True
            else:
                orphan["row"] = target_row
                orphan["is_header"] = target_row == 0
                slot[(target_row, ocol)] = orphan

    def merge_logical_rows(self, cells: List[dict]) -> List[dict]:
        """
        Collapse split item rows: a tall description that vertically covers
        numeric cells in neighboring bands belongs to one logical row.
        Looks both upward and downward (YOLO often puts numbers above a
        wrapped description box).
        """
        working = [dict(c) for c in cells if not c.get("synthetic")]
        if len(working) < 2:
            return cells

        desc_col = self._description_col(working)
        heights = [
            max(1, c["bbox_local"][3] - c["bbox_local"][1])
            for c in working
            if c.get("bbox_local")
        ]
        med_h = float(sorted(heights)[len(heights) // 2]) if heights else 20.0

        def refresh() -> Tuple[Dict[int, List[dict]], List[int]]:
            by: Dict[int, List[dict]] = {}
            for c in working:
                if c.get("_drop"):
                    continue
                by.setdefault(int(c.get("row", 0)), []).append(c)
            return by, sorted(by)

        by_row, rows = refresh()
        drop: set = set()

        def row_has_desc(r: int) -> bool:
            return any(
                int(c.get("col", -1)) == desc_col and (c.get("text") or "").strip()
                for c in by_row.get(r, [])
            )

        def should_absorb(desc_y1: float, desc_y2: float, other_row: int) -> bool:
            if other_row in drop or row_has_desc(other_row):
                return False
            other = by_row.get(other_row, [])
            if not other:
                return False
            in_band = 0
            for c in other:
                if not c.get("bbox_local"):
                    continue
                cy = (c["bbox_local"][1] + c["bbox_local"][3]) / 2.0
                if desc_y1 - 0.35 * med_h <= cy <= desc_y2 + 0.35 * med_h:
                    in_band += 1
            return in_band >= max(1, (len(other) + 1) // 2)

        # Multiple passes: absorb neighbors into tall-description rows.
        for _ in range(3):
            changed = False
            by_row, rows = refresh()
            for row in list(rows):
                if row in drop:
                    continue
                desc_cells = [
                    c for c in by_row.get(row, [])
                    if int(c.get("col", -1)) == desc_col and (c.get("text") or "").strip()
                ]
                if not desc_cells:
                    continue
                desc = max(
                    desc_cells,
                    key=lambda c: (c["bbox_local"][3] - c["bbox_local"][1])
                    * max(1, len(c.get("text") or "")),
                )
                dy1, dy2 = desc["bbox_local"][1], desc["bbox_local"][3]
                tall = (dy2 - dy1) >= self.desc_height_ratio * med_h
                if not tall and len(desc.get("text") or "") < 20:
                    continue

                idx = rows.index(row)
                for other in list(rows[max(0, idx - 2) : idx] + rows[idx + 1 : idx + 3]):
                    if not should_absorb(dy1, dy2, other):
                        continue
                    self._absorb_row(working, row, other, by_row)
                    drop.add(other)
                    changed = True
                    dy2 = max(
                        dy2,
                        max(
                            (c["bbox_local"][3] for c in by_row.get(other, []) if c.get("bbox_local")),
                            default=dy2,
                        ),
                    )
            if not changed:
                break

        # Also merge a numbers-only row into the next description-only row when
        # they are vertically adjacent (classic YOLO split).
        by_row, rows = refresh()
        for i, row in enumerate(rows):
            if row in drop or i + 1 >= len(rows):
                continue
            nxt = rows[i + 1]
            if nxt in drop:
                continue
            if row_has_desc(row) or not row_has_desc(nxt):
                continue
            # row is numbers-only; nxt has description
            desc_cells = [
                c for c in by_row[nxt]
                if int(c.get("col", -1)) == desc_col and (c.get("text") or "").strip()
            ]
            if not desc_cells:
                continue
            dy1 = min(c["bbox_local"][1] for c in desc_cells)
            dy2 = max(c["bbox_local"][3] for c in desc_cells)
            row_bottom = max(
                c["bbox_local"][3] for c in by_row[row] if c.get("bbox_local")
            )
            close = (dy1 - row_bottom) <= 1.1 * med_h
            if should_absorb(dy1, dy2, row) or close:
                self._absorb_row(working, nxt, row, by_row)
                drop.add(row)

        kept = [c for c in working if not c.get("_drop") and int(c.get("row", 0)) not in drop]
        used = sorted({int(c.get("row", 0)) for c in kept})
        compact = {old: i for i, old in enumerate(used)}
        for c in kept:
            c.pop("_drop", None)
            c["row"] = compact[int(c.get("row", 0))]
            c["is_header"] = c["row"] == 0
            c["rowspan"] = 1
            c["colspan"] = 1
        return kept

    def repair_table(
        self,
        table_crop_bgr: np.ndarray,
        table: dict,
    ) -> Optional[dict]:
        """
        Return a repaired table dict (cells + grid), or None if OCR unavailable.
        Preserves table_id / bbox / confidence from the baseline table.
        """
        baseline_cells = table.get("cells") or []
        fragments = self._run_full_ocr(table_crop_bgr)
        if not fragments:
            logger.warning("Local repair: no OCR fragments; leaving table unchanged.")
            return None

        cells = self._assign_text(baseline_cells, fragments)
        cells = self.merge_logical_rows(cells)

        # Drop pure-empty synthetic leftovers; keep real empty slots if present.
        cells = [c for c in cells if not c.get("synthetic") or (c.get("text") or "").strip()]
        for i, c in enumerate(cells):
            c["cell_id"] = i
            c.setdefault("rowspan", 1)
            c.setdefault("colspan", 1)
            c["is_empty"] = not bool((c.get("text") or "").strip())

        n_rows = max((int(c.get("row", 0)) + int(c.get("rowspan", 1)) for c in cells), default=0)
        n_cols = max((int(c.get("col", 0)) + int(c.get("colspan", 1)) for c in cells), default=0)

        try:
            from src.structure.graph import build_cell_graph
            graph = build_cell_graph(cells)
        except Exception:
            graph = {"nodes": [], "edges": []}

        repaired = dict(table)
        repaired["cells"] = cells
        repaired["grid"] = {"rows": n_rows, "cols": n_cols}
        repaired["graph"] = graph
        repaired["source"] = "local_repair"
        logger.info(
            "Local repair: table %s -> %d OCR fragments, grid %dx%d, %d cells",
            table.get("table_id"),
            len(fragments),
            n_rows,
            n_cols,
            len(cells),
        )
        return repaired
