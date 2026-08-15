"""Batch runner for the full TSR pipeline."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Union

import cv2

from src.config import ROOT, load_config
from src.detection.table_detector import TableDetector
from src.export.html import document_html
from src.ocr.cell_ocr import CellOCR
from src.pipeline.detection_stage import run_detection
from src.pipeline.document_io import DocumentPage, iter_document_pages
from src.structure.cell_filter import filter_cell_detections
from src.structure.decoder import decode_table_structure
from src.structure.grid import assign_grid
from src.structure.merge import merge_same_slot_cells

logger = logging.getLogger(__name__)


def _draw_cells_on_image(
    image,
    cells: list[dict],
    *,
    bbox_key: str = "bbox_local",
    color=(255, 0, 0),
    with_text: bool = False,
):
    vis = image.copy()
    for i, cell in enumerate(cells):
        if cell.get("synthetic"):
            continue
        bx = cell.get(bbox_key)
        if not bx or bx[2] <= bx[0] or bx[3] <= bx[1]:
            continue
        cv2.rectangle(vis, (bx[0], bx[1]), (bx[2], bx[3]), color, 2)
        label = str(i)
        if with_text and (cell.get("text") or "").strip():
            label = f"{i}:{(cell.get('text') or '')[:18]}"
        cv2.putText(
            vis,
            label,
            (bx[0] + 2, max(bx[1] - 4, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1,
            cv2.LINE_AA,
        )
    return vis


@dataclass
class PageResult:
    label: str
    source_path: str
    page_index: int
    tables: list[dict]
    json_path: Optional[Path] = None
    html_path: Optional[Path] = None


@dataclass
class RunSummary:
    pages: List[PageResult] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    @property
    def ok_count(self) -> int:
        return len(self.pages)

    @property
    def error_count(self) -> int:
        return len(self.errors)


def run_pipeline_on_page(
    page: DocumentPage,
    cfg: dict,
    *,
    max_tables: Optional[int] = None,
    table_conf: Optional[float] = None,
    cell_conf: Optional[float] = None,
    detect_only: bool = False,
) -> list[dict]:
    """Run detection + structure (+ OCR unless detect_only) on one raster page."""
    if max_tables is not None:
        cfg.setdefault("inference", {})["max_tables"] = max_tables
    if table_conf is not None:
        cfg["table_detector"]["conf"] = table_conf
    if cell_conf is not None:
        cfg["cell_detector"]["conf"] = cell_conf

    tmp_path = ROOT / "outputs" / ".cache" / f"{page.label}.png"
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(tmp_path), page.image)

    detections = run_detection(
        tmp_path,
        max_tables=max_tables,
        table_conf=table_conf,
        cell_conf=cell_conf,
    )

    if detect_only:
        return [
            {
                "table_id": det["table_id"],
                "table_bbox": det["table_bbox"],
                "table_confidence": det["table_confidence"],
                "crop_shape": det["crop_shape"],
                "cells": det["cells"],
            }
            for det in detections
        ]

    ocr = CellOCR(cfg)
    pad_ratio = cfg["crop"]["pad_ratio"]
    st = cfg.get("structure", {})
    save_debug = bool(cfg.get("inference", {}).get("save_debug", True))
    structured_tables: list[dict] = []

    for det in detections:
        crop, _table_bbox = TableDetector.crop_table(
            page.image, det["table_bbox"], pad_ratio
        )
        cells = [dict(c) for c in det["cells"]]
        cells = filter_cell_detections(cells, cfg, bbox_key="bbox_local")
        for i, cell in enumerate(cells):
            cell["cell_id"] = i
        assign_grid(
            cells,
            row_gap_ratio=float(st.get("row_gap_ratio", 0.45)),
            col_gap_ratio=float(st.get("col_gap_ratio", 0.45)),
            allow_span=bool(st.get("allow_span", False)),
            col_mutex_thresh=float(st.get("col_mutex_thresh", 0.35)),
        )
        cells = merge_same_slot_cells(
            cells, iou_thresh=float(st.get("slot_merge_iou", 0.3))
        )

        if save_debug:
            debug_dir = ROOT / cfg["inference"]["debug_dir"] / page.label
            debug_dir.mkdir(parents=True, exist_ok=True)
            tid = det["table_id"]
            cv2.imwrite(
                str(debug_dir / f"table{tid}_cells_detected.jpg"),
                _draw_cells_on_image(crop, cells, with_text=False),
            )

        cells = ocr.enrich_cells(crop, cells)
        structure = decode_table_structure(crop, cells, cfg, cells_prepared=True)

        if save_debug:
            debug_dir = ROOT / cfg["inference"]["debug_dir"] / page.label
            tid = det["table_id"]
            cv2.imwrite(
                str(debug_dir / f"table{tid}_cells_ocr.jpg"),
                _draw_cells_on_image(
                    crop,
                    structure["cells"],
                    with_text=True,
                ),
            )

        structured_tables.append({
            "table_id": det["table_id"],
            "table_bbox": det["table_bbox"],
            "table_confidence": det["table_confidence"],
            "crop_shape": det["crop_shape"],
            "grid": structure["grid"],
            "graph": structure["graph"],
            "cells": structure["cells"],
        })

    logger.info(
        "Pipeline done: %s -> tables=%d",
        page.label,
        len(structured_tables),
    )
    return structured_tables


def save_page_outputs(
    page: DocumentPage,
    tables: list[dict],
    out_dir: Path,
    *,
    write_html: bool = True,
) -> tuple[Path, Optional[Path]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "result.json"
    payload = {
        "source": str(page.source_path),
        "page_index": page.page_index,
        "label": page.label,
        "tables": tables,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    html_path = None
    if write_html:
        html_path = out_dir / "result.html"
        html_path.write_text(
            document_html(tables, title=page.label),
            encoding="utf-8",
        )
    return json_path, html_path


def run_documents(
    input_path: Union[str, Path],
    output_dir: Union[str, Path],
    *,
    cfg: Optional[dict] = None,
    pdf_dpi: int = 150,
    max_tables: Optional[int] = None,
    table_conf: Optional[float] = None,
    cell_conf: Optional[float] = None,
    detect_only: bool = False,
    write_html: bool = True,
) -> RunSummary:
    """Process one image, one PDF, or all images in a folder."""
    cfg = cfg or load_config()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = RunSummary()

    for page in iter_document_pages(input_path, pdf_dpi=pdf_dpi):
        try:
            tables = run_pipeline_on_page(
                page,
                cfg,
                max_tables=max_tables,
                table_conf=table_conf,
                cell_conf=cell_conf,
                detect_only=detect_only,
            )
            page_out = output_dir / page.label
            json_path, html_path = save_page_outputs(
                page,
                tables,
                page_out,
                write_html=write_html and not detect_only,
            )
            summary.pages.append(PageResult(
                label=page.label,
                source_path=str(page.source_path),
                page_index=page.page_index,
                tables=tables,
                json_path=json_path,
                html_path=html_path,
            ))
        except Exception as exc:
            msg = f"{page.label}: {exc}"
            logger.exception(msg)
            summary.errors.append(msg)

    return summary
