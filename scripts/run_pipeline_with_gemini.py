"""
Run the normal TSR pipeline, then optionally repair low-quality tables
with a Gemini Vision fallback.

This script does NOT modify run_pipeline.py, src/pipeline/runner.py, or
any detection/OCR/structure code. It only calls those existing functions
(unmodified) and adds a new decision step on top:

    baseline = run_pipeline_on_page(page, cfg)   # existing, unmodified
    for table in baseline:
        if low quality:
            table = gemini_repair(table)          # new, isolated
    save_page_outputs(page, tables, out_dir)      # existing, unmodified

Rollback: stop running this script (or delete src/enhancements/ and this
file) -- scripts/run_pipeline.py and everything it depends on is unaffected.

Requires (only for this script):
    pip install -r requirements-enhancements.txt
    set GEMINI_API_KEY=your_key_here      (PowerShell: $env:GEMINI_API_KEY="...")

Examples:
  python scripts/run_pipeline_with_gemini.py --input data/raw/invoice1.jpg
  python scripts/run_pipeline_with_gemini.py --input data/raw --output outputs/pipeline_gemini
  python scripts/run_pipeline_with_gemini.py --input data/raw/invoice1.jpg --force-gemini
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.detection.table_detector import TableDetector
from src.enhancements.gemini_fallback import (
    GeminiTableExtractor,
    merge_gemini_with_baseline,
    needs_fallback,
)
from src.enhancements.local_table_repair import LocalTableRepair
from src.pipeline.document_io import iter_document_pages
from src.pipeline.runner import run_pipeline_on_page, save_page_outputs

logger = logging.getLogger(__name__)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(
        description="Run the TSR pipeline; repair low-confidence tables with Gemini Vision "
        "(isolated, opt-in; does not modify the core pipeline).",
    )
    parser.add_argument("--input", "-i", required=True, help="Image, PDF, or folder of images")
    parser.add_argument(
        "--output", "-o",
        default=str(ROOT / "outputs" / "pipeline_gemini"),
        help="Output directory (default: outputs/pipeline_gemini)",
    )
    parser.add_argument("--config", default=None, help="Optional config.yaml path")
    parser.add_argument("--pdf-dpi", type=int, default=150)
    parser.add_argument("--max-tables", type=int, default=None)
    parser.add_argument("--table-conf", type=float, default=None)
    parser.add_argument("--cell-conf", type=float, default=None)
    parser.add_argument(
        "--force-gemini",
        action="store_true",
        help="Always use Gemini, skipping the low-quality heuristic",
    )
    parser.add_argument(
        "--gemini-model",
        default=None,
        help="Override gemini_fallback.model from config.yaml",
    )
    parser.add_argument(
        "--no-local-pre",
        action="store_true",
        help="Skip local whole-table OCR before Gemini (not recommended)",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config) if args.config else ROOT / "config.yaml"
    cfg = load_config(cfg_path)
    gcfg = dict(cfg.get("gemini_fallback", {}))
    if args.gemini_model:
        gcfg["model"] = args.gemini_model
    cfg["gemini_fallback"] = gcfg

    extractor = GeminiTableExtractor(cfg)
    local_repairer = None if args.no_local_pre else LocalTableRepair(cfg)
    pad_ratio = cfg["crop"]["pad_ratio"]
    inter_delay = float(gcfg.get("inter_table_delay_s", 2.0))
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    total_pages = 0
    total_fallback = 0

    for page in iter_document_pages(args.input, pdf_dpi=args.pdf_dpi):
        total_pages += 1
        tables = run_pipeline_on_page(
            page,
            cfg,
            max_tables=args.max_tables,
            table_conf=args.table_conf,
            cell_conf=args.cell_conf,
        )

        final_tables = []
        gemini_calls = 0
        for table in tables:
            table = dict(table)
            use_fallback = args.force_gemini or needs_fallback(
                table,
                min_text_fill_ratio=float(gcfg.get("min_text_fill_ratio", 0.4)),
                min_real_cells=int(gcfg.get("min_real_cells", 4)),
            )

            crop, _ = TableDetector.crop_table(page.image, table["table_bbox"], pad_ratio)

            # Local whole-table OCR first: better structure/text safety net than raw YOLO OCR.
            baseline_for_merge = table
            if local_repairer is not None:
                local_out = local_repairer.repair_table(crop, table)
                if local_out:
                    baseline_for_merge = {
                        "cells": local_out["cells"],
                        "grid": local_out["grid"],
                    }
                    table["cells"] = local_out["cells"]
                    table["grid"] = local_out["grid"]
                    if "graph" in local_out:
                        table["graph"] = local_out["graph"]
                    table["source"] = "local_repair"

            if use_fallback:
                if gemini_calls > 0 and inter_delay > 0:
                    time.sleep(inter_delay)
                repaired = extractor.extract_cells(
                    crop,
                    baseline_cells=baseline_for_merge.get("cells") or table.get("cells"),
                )
                gemini_calls += 1
                if repaired:
                    merged = merge_gemini_with_baseline(baseline_for_merge, repaired)
                    table["cells"] = merged["cells"]
                    table["grid"] = merged["grid"]
                    if "graph" in merged:
                        table["graph"] = merged["graph"]
                    table["source"] = merged.get("source", "gemini")
                    total_fallback += 1
                    logger.info(
                        "%s table %d: repaired with Gemini (%d cells, grid=%s, source=%s)",
                        page.label,
                        table["table_id"],
                        len(merged["cells"]),
                        merged.get("grid"),
                        table["source"],
                    )
                else:
                    if table.get("source") != "local_repair":
                        table["source"] = "yolo_ocr (gemini_unavailable_or_failed)"
                    else:
                        table["source"] = "local_repair (gemini_unavailable_or_failed)"
                    logger.warning(
                        "%s table %d: Gemini fallback requested but unavailable/failed; "
                        "keeping %s result.",
                        page.label,
                        table["table_id"],
                        "local_repair" if "local_repair" in table["source"] else "YOLO+OCR",
                    )
            elif table.get("source") != "local_repair":
                table["source"] = "yolo_ocr"

            final_tables.append(table)

        page_out = out_dir / page.label
        json_path, html_path = save_page_outputs(page, final_tables, page_out)
        print(f"{page.label}: {len(final_tables)} table(s) -> {json_path}")

    print(
        f"\nDone: {total_pages} page(s) processed, "
        f"{total_fallback} table(s) repaired with Gemini -> {out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
