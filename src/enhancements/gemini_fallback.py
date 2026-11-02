"""
Optional Gemini Vision fallback for tables where YOLO + PaddleOCR text
quality is too low to trust (e.g. many empty/truncated cells).

Isolated, opt-in module:
- NOT imported by src/pipeline, src/detection, src/ocr, or src/structure.
- Only used by scripts/run_pipeline_with_gemini.py.
- Falls back to the existing YOLO+OCR result if Gemini is unavailable,
  the API key is missing, or the call/parse fails for any reason.

Rollback: stop running scripts/run_pipeline_with_gemini.py (or delete
this file) and the core pipeline is completely unaffected.

Requires (not part of the core requirements.txt):
    pip install -r requirements-enhancements.txt
    setx GEMINI_API_KEY "your_key_here"   (or set it for the current shell)
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import List, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_TRANSIENT_MARKERS = (
    "503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "500", "INTERNAL",
    "timeout", "Timeout", "deadline",
)


def _is_transient(exc: Exception) -> bool:
    msg = str(exc)
    return any(marker in msg for marker in _TRANSIENT_MARKERS)


def _call_with_retry(
    fn,
    *,
    max_attempts: int = 2,
    base_delay: float = 3.0,
    max_total_wait: float = 30.0,
):
    """Call fn() with exponential backoff, but only for transient server errors
    (503/429/500/timeouts). Non-transient errors (bad request, auth, parsing)
    fail immediately since retrying won't help.

    Bounded so a busy/unavailable API degrades quickly instead of blocking:
    stops as soon as max_attempts is reached OR the total elapsed time
    (including the failed calls themselves) would exceed max_total_wait.
    """
    start = time.monotonic()
    last_exc: Optional[Exception] = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            elapsed = time.monotonic() - start
            if attempt >= max_attempts or not _is_transient(exc) or elapsed >= max_total_wait:
                raise
            delay = min(base_delay * (2 ** (attempt - 1)), max_total_wait - elapsed)
            if delay <= 0:
                raise
            logger.warning(
                "Gemini call hit a transient error (attempt %d/%d, %.0fs elapsed): %s "
                "-- retrying in %.0fs",
                attempt, max_attempts, elapsed, exc, delay,
            )
            time.sleep(delay)
    raise last_exc  # pragma: no cover (unreachable, satisfies type checkers)

_PROMPT_TEMPLATE = """Extract this table to JSON only (no markdown):
{{"rows":N,"cols":N,"cells":[{{"row":0,"col":0,"rowspan":1,"colspan":1,"is_header":false,"text":"..."}}]}}
Rules: exact visible text; 1 entry per logical cell; wrap multi-line cell text with a space; blank -> ""; do not invent values; do not merge side-by-side columns.
{grid_hint}
"""

_NO_GRID_HINT = """Use the densest header row to set cols; keep that col count for every row. Group wrapped description text with its numbers into ONE row."""

_COLS_ONLY_HINT_TEMPLATE = """Red vertical lines mark column boundaries: use EXACTLY {cols} columns. Decide rows visually (wrapped description + its numbers = one row)."""


def _build_prompt(n_cols: Optional[int]) -> str:
    if n_cols and n_cols > 0:
        grid_hint = _COLS_ONLY_HINT_TEMPLATE.format(cols=n_cols)
    else:
        grid_hint = _NO_GRID_HINT
    return _PROMPT_TEMPLATE.format(grid_hint=grid_hint)


def _prepare_image_payload(
    bgr: np.ndarray,
    *,
    max_side: int = 1024,
    jpeg_quality: int = 72,
) -> tuple[bytes, tuple[int, int], float]:
    """Downscale + JPEG-compress the table crop to cut API payload size."""
    h, w = bgr.shape[:2]
    scale = 1.0
    if max(h, w) > max_side > 0:
        scale = float(max_side) / float(max(h, w))
        bgr = cv2.resize(
            bgr,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    ok, buf = cv2.imencode(
        ".jpg",
        bgr,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)],
    )
    if not ok:
        # Extremely unlikely; fall back to PNG bytes.
        ok, buf = cv2.imencode(".png", bgr)
        if not ok:
            raise RuntimeError("Failed to encode table image for Gemini")
    out_h, out_w = bgr.shape[:2]
    return buf.tobytes(), (out_w, out_h), scale


def _annotate_column_lines(crop_bgr: np.ndarray, cells: Optional[List[dict]]):
    """
    Draw red vertical guide lines at the real column boundaries measured from
    our own (geometrically reliable, x-position-clustering-based) cell
    detections, and return (annotated_image, n_visual_cols).

    Rows are intentionally NOT annotated/hinted: our row assignment can be
    unreliable when a multi-line description's text box doesn't vertically
    align with its numeric neighbors, splitting one logical row into two. That
    bug does not affect column x-clustering, so columns are safe to ground
    visually while rows are left for Gemini to judge naturally.

    Falls back to the unannotated crop and None if no usable cells are
    available (e.g. detection produced nothing).
    """
    vis = crop_bgr.copy()
    if not cells:
        return vis, None

    col_span: dict = {}
    for c in cells:
        if c.get("synthetic"):
            continue
        bbox = c.get("bbox_local")
        if not bbox or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            continue
        x0, _y0, x1, _y1 = bbox
        col = c.get("col")
        if col is not None:
            lo, hi = col_span.get(col, (x0, x1))
            col_span[col] = (min(lo, x0), max(hi, x1))

    if not col_span:
        return vis, None

    h = vis.shape[0]
    cols_sorted = sorted(col_span)
    for a, b in zip(cols_sorted, cols_sorted[1:]):
        right_a, left_b = col_span[a][1], col_span[b][0]
        if right_a < left_b:
            x = (right_a + left_b) // 2
            cv2.line(vis, (x, 0), (x, h), (0, 0, 255), 2)

    return vis, len(cols_sorted)


def _strip_code_fences(text: str) -> str:
    text = text.strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return match.group(0) if match else text


class GeminiTableExtractor:
    """Lazy-initialized Gemini client for table-to-JSON extraction."""

    def __init__(self, cfg: Optional[dict] = None):
        gcfg = (cfg or {}).get("gemini_fallback", {})
        self.model_name = gcfg.get("model", "gemini-3.5-flash-lite")
        self.api_key_env = gcfg.get("api_key_env", "GEMINI_API_KEY")
        self.max_output_tokens = int(gcfg.get("max_output_tokens", 8192))
        self.temperature = float(gcfg.get("temperature", 0.0))
        self.request_timeout_s = float(gcfg.get("request_timeout_s", 25))
        self.max_attempts = int(gcfg.get("max_attempts", 2))
        self.max_total_wait_s = float(gcfg.get("max_total_wait_s", 40))
        self.max_image_side = int(gcfg.get("max_image_side", 1024))
        self.jpeg_quality = int(gcfg.get("jpeg_quality", 72))
        self._client = None
        self._available: Optional[bool] = None

    def _init_client(self) -> bool:
        if self._available is not None:
            return self._available

        api_key = os.environ.get(self.api_key_env, "").strip()
        if not api_key:
            self._available = False
            logger.warning(
                "Gemini fallback disabled: environment variable %s is not set.",
                self.api_key_env,
            )
            return False

        try:
            from google import genai
            from google.genai import types

            self._client = genai.Client(
                api_key=api_key,
                # timeout is in milliseconds; caps every request so a busy/slow
                # API degrades quickly instead of hanging the pipeline.
                http_options=types.HttpOptions(timeout=int(self.request_timeout_s * 1000)),
            )
            self._available = True
            logger.info("Gemini fallback ready (model=%s)", self.model_name)
        except Exception as exc:
            self._available = False
            logger.warning(
                "Gemini fallback unavailable (%s). "
                "Install with: pip install -r requirements-enhancements.txt",
                exc,
            )
        return self._available

    def extract_cells(
        self,
        table_crop_bgr: np.ndarray,
        *,
        baseline_cells: Optional[List[dict]] = None,
    ) -> Optional[dict]:
        """
        Send a table crop to Gemini and return {"grid": {...}, "cells": [...]}
        in the same shape TSR's structure decoder produces, or None on failure.

        If baseline_cells is given (our own YOLO-based per-cell detections,
        with bbox_local/row/col), red guide lines are drawn on the image at the
        real measured column/row boundaries and Gemini is told to treat them as
        ground truth. This is far more reliable than a text-only "there should
        be N columns" instruction, since it visually grounds column/row
        boundaries the model would otherwise have to guess.
        """
        if not self._init_client():
            return None
        if table_crop_bgr is None or table_crop_bgr.size == 0:
            return None

        annotated, n_cols = _annotate_column_lines(table_crop_bgr, baseline_cells)
        prompt = _build_prompt(n_cols)

        try:
            from google.genai import types

            jpeg_bytes, (out_w, out_h), scale = _prepare_image_payload(
                annotated,
                max_side=self.max_image_side,
                jpeg_quality=self.jpeg_quality,
            )
            logger.info(
                "Gemini payload: image %dx%d JPEG q=%d (~%d KB), prompt %d chars, model=%s",
                out_w,
                out_h,
                self.jpeg_quality,
                len(jpeg_bytes) // 1024,
                len(prompt),
                self.model_name,
            )
            image_part = types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg")

            base_kwargs = dict(
                response_mime_type="application/json",
                temperature=self.temperature,
                max_output_tokens=self.max_output_tokens,
            )

            def _call(use_thinking_config: bool):
                kwargs = dict(base_kwargs)
                if use_thinking_config:
                    # Some Gemini models spend part of max_output_tokens on hidden
                    # "thinking" tokens before writing the JSON, which can truncate
                    # large-table responses mid-JSON. Disable thinking when
                    # supported so the whole budget goes to the actual output.
                    kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
                return self._client.models.generate_content(
                    model=self.model_name,
                    contents=[image_part, prompt],
                    config=types.GenerateContentConfig(**kwargs),
                )

            def _do_call():
                try:
                    return _call(use_thinking_config=True)
                except Exception as exc:
                    if _is_transient(exc):
                        raise  # let the retry wrapper back off and try again
                    logger.info(
                        "thinking_config not supported by %s (%s); retrying without it.",
                        self.model_name, exc,
                    )
                    return _call(use_thinking_config=False)

            response = _call_with_retry(
                _do_call,
                max_attempts=self.max_attempts,
                base_delay=3.0,
                max_total_wait=self.max_total_wait_s,
            )
            raw = _strip_code_fences(response.text or "")
            data = json.loads(raw)
        except Exception as exc:
            logger.warning("Gemini extraction failed: %s", exc)
            return None

        cells: List[dict] = []
        for i, cell in enumerate(data.get("cells", [])):
            if not isinstance(cell, dict):
                continue
            cells.append({
                "cell_id": i,
                "bbox_local": [0, 0, 0, 0],
                "bbox_page": [0, 0, 0, 0],
                "confidence": 1.0,
                "row": int(cell.get("row", 0)),
                "col": int(cell.get("col", 0)),
                "rowspan": max(1, int(cell.get("rowspan", 1))),
                "colspan": max(1, int(cell.get("colspan", 1))),
                "is_header": bool(cell.get("is_header", False)),
                "text": str(cell.get("text", "") or ""),
                "ocr_confidence": 1.0,
                "is_empty": not str(cell.get("text", "") or "").strip(),
                "source": "gemini",
            })

        if not cells:
            return None

        resp_rows = int(data.get("rows") or max((c["row"] + c["rowspan"] for c in cells), default=0))
        resp_cols = int(data.get("cols") or max((c["col"] + c["colspan"] for c in cells), default=0))
        if n_cols and resp_cols < n_cols:
            logger.warning(
                "Gemini returned %d columns but %d were expected from the guide "
                "lines; it may have dropped or merged a column.",
                resp_cols, n_cols,
            )
        return {"grid": {"rows": resp_rows, "cols": resp_cols}, "cells": cells}


def needs_fallback(
    table: dict,
    *,
    min_text_fill_ratio: float = 0.4,
    min_real_cells: int = 4,
) -> bool:
    """Heuristic: is the YOLO+OCR result for this table too weak to trust?"""
    cells = table.get("cells", [])
    real_cells = [c for c in cells if not c.get("synthetic")]
    if len(real_cells) < min_real_cells:
        return True

    filled = [c for c in real_cells if (c.get("text") or "").strip()]
    fill_ratio = len(filled) / max(1, len(real_cells))
    return fill_ratio < min_text_fill_ratio


def _norm_header(text: str) -> str:
    """Normalize header text for fuzzy matching (OCR typos), not invoice-specific."""
    t = re.sub(r"[^a-z0-9%]+", "", (text or "").lower())
    # Generic OCR truncations / near-matches seen across invoices
    replacements = {
        "descrintio": "description",
        "description": "description",
        "groswort": "grossworth",
        "grosswort": "grossworth",
        "grossworth": "grossworth",
        "netwo": "networth",
        "networt": "networth",
        "networth": "networth",
        "netpric": "netprice",
        "netprice": "netprice",
        "vat": "vat",
        "qty": "qty",
        "ot": "qty",
        "um": "um",
        "no": "no",
    }
    return replacements.get(t, t)


def _token_overlap(a: str, b: str) -> float:
    ta = set(re.findall(r"[a-z0-9%]+", (a or "").lower()))
    tb = set(re.findall(r"[a-z0-9%]+", (b or "").lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / max(1, len(ta | tb))


def merge_gemini_with_baseline(baseline: dict, gemini: dict) -> dict:
    """
    Keep Gemini's usually-better text, but restore structure Gemini drops:
    - missing last columns (e.g. Gross worth)
    - missing last rows (e.g. Total row)
    using the YOLO baseline geometry/text as a safety net.
    """
    b_cells = [dict(c) for c in (baseline.get("cells") or []) if not c.get("synthetic")]
    g_cells = [dict(c) for c in (gemini.get("cells") or [])]
    if not g_cells:
        return dict(baseline)
    if not b_cells:
        out = dict(gemini)
        out["source"] = "gemini"
        return out

    b_by_row: dict = {}
    for c in b_cells:
        b_by_row.setdefault(int(c.get("row", 0)), []).append(c)
    g_by_row: dict = {}
    for c in g_cells:
        g_by_row.setdefault(int(c.get("row", 0)), []).append(c)

    b_cols = sorted({int(c.get("col", 0)) for c in b_cells})
    g_cols = sorted({int(c.get("col", 0)) for c in g_cells})
    expected_cols = max(b_cols) + 1 if b_cols else 0

    # Map each baseline header column -> best Gemini header column (by text).
    b_header = {int(c.get("col", 0)): c for c in b_by_row.get(0, [])}
    g_header = {int(c.get("col", 0)): c for c in g_by_row.get(0, [])}
    g_to_b: dict = {}
    used_b = set()
    for gc, gcell in g_header.items():
        gtxt = _norm_header(gcell.get("text") or "")
        best_b, best_score = None, -1.0
        for bc, bcell in b_header.items():
            if bc in used_b:
                continue
            btxt = _norm_header(bcell.get("text") or "")
            if not gtxt and not btxt:
                score = 0.1
            elif gtxt and btxt and (gtxt == btxt or gtxt in btxt or btxt in gtxt):
                score = 1.0
            else:
                score = _token_overlap(gcell.get("text") or "", bcell.get("text") or "")
            # slight preference for same index
            score += 0.05 if gc == bc else 0.0
            if score > best_score:
                best_score, best_b = score, bc
        if best_b is not None and best_score >= 0.15:
            g_to_b[gc] = best_b
            used_b.add(best_b)

    # Remap Gemini cells into baseline column indices when we have a header map.
    remapped: List[dict] = []
    if g_to_b:
        for c in g_cells:
            gc = int(c.get("col", 0))
            nc = dict(c)
            nc["col"] = int(g_to_b.get(gc, gc))
            nc["colspan"] = 1
            nc["rowspan"] = 1
            remapped.append(nc)
    else:
        remapped = [dict(c) for c in g_cells]
        for c in remapped:
            c["colspan"] = 1
            c["rowspan"] = 1

    # Drop Gemini cells that landed on the same (row,col); keep higher-confidence / longer text.
    slot: dict = {}
    for c in remapped:
        key = (int(c.get("row", 0)), int(c.get("col", 0)))
        prev = slot.get(key)
        if prev is None:
            slot[key] = c
            continue
        pt, ct = (prev.get("text") or "").strip(), (c.get("text") or "").strip()
        if len(ct) > len(pt):
            slot[key] = c
    out_cells = list(slot.values())

    # Restore any baseline columns Gemini never mapped (usually Gross worth).
    missing_cols = [bc for bc in b_cols if bc not in set(g_to_b.values())]
    if missing_cols or expected_cols > (max((int(c.get("col", 0)) for c in out_cells), default=-1) + 1):
        # Align Gemini rows -> baseline rows by description / content overlap.
        desc_col = None
        if b_cols:
            # widest average text column
            widths = {}
            for c in b_cells:
                if not (c.get("text") or "").strip():
                    continue
                col = int(c.get("col", 0))
                widths.setdefault(col, []).append(len(c.get("text") or ""))
            if widths:
                desc_col = max(widths, key=lambda c: sum(widths[c]) / len(widths[c]))

        g_rows_sorted = sorted({int(c.get("row", 0)) for c in out_cells})
        row_map = {}  # gemini_row -> baseline_row
        used_br = set()
        for gr in g_rows_sorted:
            g_txt = " ".join(
                (c.get("text") or "")
                for c in out_cells
                if int(c.get("row", 0)) == gr
            )
            best_br, best_score = None, -1.0
            for br, brow in b_by_row.items():
                if br in used_br and br != 0:
                    continue
                b_txt = " ".join((c.get("text") or "") for c in brow)
                score = _token_overlap(g_txt, b_txt)
                if desc_col is not None:
                    g_desc = " ".join(
                        (c.get("text") or "")
                        for c in out_cells
                        if int(c.get("row", 0)) == gr and int(c.get("col", -1)) == desc_col
                    )
                    b_desc = " ".join(
                        (c.get("text") or "")
                        for c in brow
                        if int(c.get("col", -1)) == desc_col
                    )
                    score = max(score, _token_overlap(g_desc, b_desc) * 1.5)
                if gr == br:
                    score += 0.05
                if score > best_score:
                    best_score, best_br = score, br
            if best_br is None:
                best_br = gr if gr in b_by_row else (b_cols and 0)
            row_map[gr] = best_br
            used_br.add(best_br)

        for gr, br in row_map.items():
            brow = b_by_row.get(br, [])
            present = {
                int(c.get("col", 0))
                for c in out_cells
                if int(c.get("row", 0)) == gr
            }
            for bc in brow:
                col = int(bc.get("col", 0))
                if col in present:
                    continue
                # Only pad columns that Gemini missed entirely, or empty trailing cols.
                if col in missing_cols or col not in present:
                    out_cells.append({
                        "cell_id": 0,
                        "bbox_local": bc.get("bbox_local", [0, 0, 0, 0]),
                        "bbox_page": bc.get("bbox_page", [0, 0, 0, 0]),
                        "confidence": float(bc.get("confidence", 0.5) or 0.5),
                        "row": gr,
                        "col": col,
                        "rowspan": 1,
                        "colspan": 1,
                        "is_header": bool(bc.get("is_header")) or gr == 0,
                        "text": bc.get("text") or "",
                        "ocr_confidence": float(bc.get("ocr_confidence", 0.0) or 0.0),
                        "is_empty": not bool((bc.get("text") or "").strip()),
                        "source": "baseline_pad",
                    })
                    present.add(col)

    # Cleanup: if Gemini jammed two logical rows into one (e.g. "2219 $ 2219"),
    # prefer the matched baseline row's cells for that slot.
    cleaned = []
    by_g_row: dict = {}
    for c in out_cells:
        by_g_row.setdefault(int(c.get("row", 0)), []).append(c)

    for gr, row_cells in by_g_row.items():
        jammed = sum(
            1
            for c in row_cells
            if " $ " in (c.get("text") or "")
            or ((c.get("text") or "").count("$") >= 1 and (c.get("text") or "").lower().count("total") >= 0
                and (c.get("text") or "").count(",") >= 2 and " $ " in (c.get("text") or ""))
        )
        row_txt = " ".join((c.get("text") or "") for c in row_cells).lower()
        looks_jammed = jammed >= 2 or ("total" in row_txt and row_txt.count("$") >= 2 and " $ " in row_txt)
        if not looks_jammed:
            cleaned.extend(row_cells)
            continue
        # Find best baseline row and use its texts for this gemini row index.
        best_br, best_score = None, -1.0
        for br, brow in b_by_row.items():
            b_txt = " ".join((c.get("text") or "") for c in brow)
            score = _token_overlap(row_txt, b_txt)
            if score > best_score:
                best_score, best_br = score, br
        if best_br is None:
            cleaned.extend(row_cells)
            continue
        # Keep gemini row index but baseline column texts (cleaner structure).
        for bc in b_by_row[best_br]:
            cleaned.append({
                "cell_id": 0,
                "bbox_local": bc.get("bbox_local", [0, 0, 0, 0]),
                "bbox_page": bc.get("bbox_page", [0, 0, 0, 0]),
                "confidence": float(bc.get("confidence", 0.5) or 0.5),
                "row": gr,
                "col": int(bc.get("col", 0)),
                "rowspan": 1,
                "colspan": 1,
                "is_header": bool(bc.get("is_header")) or gr == 0,
                "text": bc.get("text") or "",
                "ocr_confidence": float(bc.get("ocr_confidence", 0.0) or 0.0),
                "is_empty": not bool((bc.get("text") or "").strip()),
                "source": "baseline_unjam",
            })
    out_cells = cleaned

    # Restore missing trailing baseline rows (e.g. Total) not represented in Gemini.
    # Do NOT re-import YOLO's inflated mid-rows (multi-line description splits).
    g_rows_now = sorted({int(c.get("row", 0)) for c in out_cells})
    g_row_count = (max(g_rows_now) + 1) if g_rows_now else 0
    rich_b_rows = [
        r for r in sorted(b_by_row)
        if sum(1 for c in b_by_row[r] if (c.get("text") or "").strip()) >= 2
    ]
    matched_br = set()
    for gr in g_rows_now:
        g_txt = " ".join(
            (c.get("text") or "") for c in out_cells if int(c.get("row", 0)) == gr
        )
        best_br, best_score = None, -1.0
        for br in rich_b_rows:
            b_txt = " ".join((c.get("text") or "") for c in b_by_row[br])
            score = _token_overlap(g_txt, b_txt)
            if score > best_score:
                best_score, best_br = score, br
        if best_br is not None and best_score >= 0.2:
            matched_br.add(best_br)

    for br in rich_b_rows:
        if br in matched_br:
            continue
        brow_txt = " ".join((c.get("text") or "") for c in b_by_row[br]).lower()
        is_totalish = (
            "total" in brow_txt
            or "tota" in brow_txt
            or brow_txt.count("$") >= 2
        )
        # Only pad total-like rows (or a single unmatched last row with money signs).
        if not is_totalish:
            continue
        new_row = g_row_count
        g_row_count += 1
        for bc in b_by_row[br]:
            out_cells.append({
                "cell_id": 0,
                "bbox_local": bc.get("bbox_local", [0, 0, 0, 0]),
                "bbox_page": bc.get("bbox_page", [0, 0, 0, 0]),
                "confidence": float(bc.get("confidence", 0.5) or 0.5),
                "row": new_row,
                "col": int(bc.get("col", 0)),
                "rowspan": 1,
                "colspan": 1,
                "is_header": False,
                "text": bc.get("text") or "",
                "ocr_confidence": float(bc.get("ocr_confidence", 0.0) or 0.0),
                "is_empty": not bool((bc.get("text") or "").strip()),
                "source": "baseline_pad_row",
            })

    # Compact / finalize
    for i, c in enumerate(out_cells):
        c["cell_id"] = i
        c.setdefault("rowspan", 1)
        c.setdefault("colspan", 1)
        c["is_empty"] = not bool((c.get("text") or "").strip())

    n_rows = max((int(c.get("row", 0)) + int(c.get("rowspan", 1)) for c in out_cells), default=0)
    n_cols = max((int(c.get("col", 0)) + int(c.get("colspan", 1)) for c in out_cells), default=0)
    n_cols = max(n_cols, expected_cols)

    merged = dict(gemini)
    merged["cells"] = out_cells
    merged["grid"] = {"rows": n_rows, "cols": n_cols}
    merged["source"] = "gemini+baseline_pad"
    try:
        from src.structure.graph import build_cell_graph
        merged["graph"] = build_cell_graph(out_cells)
    except Exception:
        merged["graph"] = gemini.get("graph") or {"nodes": [], "edges": []}
    return merged
