"""Full TSR pipeline: detection -> OCR -> structure -> HTML."""
from __future__ import annotations

import argparse
import copy
import json
import logging
from pathlib import Path
from typing import Optional, Union

import cv2

from src.config import ROOT, load_config
from src.detection.table_detector import TableDetector
from src.export.html import document_html
from src.ocr.cell_ocr import CellOCR
from src.pipeline.detection_stage import run_detection
from src.structure.cell_filter import filter_cell_detections
from src.structure.decoder import decode_table_structure
from src.structure.grid import assign_grid
from src.structure.merge import merge_same_slot_cells

logger = logging.getLogger(__name__)


def run_pipeline(
    image_path: Union[str, Path],
    *,
    max_tables: Optional[int] = None,
    table_conf: Optional[float] = None,
    cell_conf: Optional[float] = None,
    cfg: Optional[dict] = None,
) -> list[dict]:
    image_path = Path(image_path)
    if cfg is None:
        cfg = copy.deepcopy(load_config()) if any(
            x is not None for x in (max_tables, table_conf, cell_conf)
        ) else load_config()
    if max_tables is not None:
        cfg.setdefault("inference", {})["max_tables"] = max_tables
    if table_conf is not None:
        cfg["table_detector"]["conf"] = table_conf
    if cell_conf is not None:
        cfg["cell_detector"]["conf"] = cell_conf

    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path.resolve()}")

    detections = run_detection(
        image_path,
        max_tables=max_tables,
        table_conf=table_conf,
        cell_conf=cell_conf,
    )

    ocr = CellOCR(cfg)
    pad_ratio = cfg["crop"]["pad_ratio"]
    st = cfg.get("structure", {})
    structured_tables: list[dict] = []

    for det in detections:
        crop, _table_bbox = TableDetector.crop_table(image, det["table_bbox"], pad_ratio)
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
        cells = ocr.enrich_cells(crop, cells)
        structure = decode_table_structure(crop, cells, cfg, cells_prepared=True)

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
        image_path.name,
        len(structured_tables),
    )
    return structured_tables


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(
        description="Run full table structure pipeline (detect + OCR + structure + HTML)",
    )
    parser.add_argument("--image", required=True, help="Path to document image")
    parser.add_argument("--json-out", default=None, help="Write structured JSON here")
    parser.add_argument("--html-out", default=None, help="Write HTML export here")
    parser.add_argument("--max-tables", type=int, default=None)
    parser.add_argument("--table-conf", type=float, default=None)
    parser.add_argument("--cell-conf", type=float, default=None)
    args = parser.parse_args()

    cfg = load_config()
    results = run_pipeline(
        args.image,
        max_tables=args.max_tables,
        table_conf=args.table_conf,
        cell_conf=args.cell_conf,
        cfg=cfg,
    )

    json_out = Path(args.json_out) if args.json_out else ROOT / "outputs" / "result.json"
    html_out = Path(args.html_out) if args.html_out else ROOT / "outputs" / "result.html"

    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("Wrote JSON: %s", json_out)

    html_out.parent.mkdir(parents=True, exist_ok=True)
    title = Path(args.image).stem
    html_out.write_text(document_html(results, title=title), encoding="utf-8")
    logger.info("Wrote HTML: %s", html_out)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
