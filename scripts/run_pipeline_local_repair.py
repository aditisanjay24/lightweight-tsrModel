"""
Run the normal TSR pipeline, then repair tables locally with whole-table OCR
+ logical row merge (no cloud API).

Does NOT modify run_pipeline.py or core detection/OCR/structure modules.
Only calls existing runner functions and applies src/enhancements/local_table_repair.py.

Examples:
  python scripts/run_pipeline_local_repair.py --input data/raw/invoice1.jpg
  python scripts/run_pipeline_local_repair.py --input data/raw --output outputs/pipeline_local
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.detection.table_detector import TableDetector
from src.enhancements.local_table_repair import LocalTableRepair
from src.pipeline.document_io import iter_document_pages
from src.pipeline.runner import run_pipeline_on_page, save_page_outputs

logger = logging.getLogger(__name__)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(
        description="Run TSR pipeline then repair tables with local whole-table OCR "
        "(isolated, opt-in; no Gemini/API).",
    )
    parser.add_argument("--input", "-i", required=True, help="Image, PDF, or folder of images")
    parser.add_argument(
        "--output", "-o",
        default=str(ROOT / "outputs" / "pipeline_local"),
        help="Output directory (default: outputs/pipeline_local)",
    )
    parser.add_argument("--config", default=None, help="Optional config.yaml path")
    parser.add_argument("--pdf-dpi", type=int, default=150)
    parser.add_argument("--max-tables", type=int, default=None)
    parser.add_argument("--table-conf", type=float, default=None)
    parser.add_argument("--cell-conf", type=float, default=None)
    parser.add_argument(
        "--skip-repair",
        action="store_true",
        help="Run baseline only (useful for A/B comparison)",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config) if args.config else ROOT / "config.yaml"
    cfg = load_config(cfg_path)
    repairer = LocalTableRepair(cfg)
    pad_ratio = cfg["crop"]["pad_ratio"]
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    total_pages = 0
    total_repaired = 0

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
        for table in tables:
            table = dict(table)
            if args.skip_repair:
                table["source"] = "yolo_ocr"
                final_tables.append(table)
                continue

            crop, _ = TableDetector.crop_table(page.image, table["table_bbox"], pad_ratio)
            repaired = repairer.repair_table(crop, table)
            if repaired:
                total_repaired += 1
                final_tables.append(repaired)
            else:
                table["source"] = "yolo_ocr (local_repair_failed)"
                final_tables.append(table)

        page_out = out_dir / page.label
        json_path, _html_path = save_page_outputs(page, final_tables, page_out)
        print(f"{page.label}: {len(final_tables)} table(s) -> {json_path}")

    print(
        f"\nDone: {total_pages} page(s), {total_repaired} table(s) repaired locally -> {out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
