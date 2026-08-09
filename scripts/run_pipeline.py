"""
Run the full Table Structure Recognition pipeline.

Examples:
  # Single image (writes outputs/pipeline/<name>/result.json + result.html)
  python scripts/run_pipeline.py --input data/raw/PMC524480_006_00.jpg

  # PDF (all pages)
  python scripts/run_pipeline.py --input invoice.pdf --pdf-dpi 200

  # Folder of images
  python scripts/run_pipeline.py --input data/raw --output outputs/batch

  # Detection only (no OCR / structure / HTML)
  python scripts/run_pipeline.py --input data/raw/invoice2.jpg --detect-only
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.pipeline.runner import run_documents


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(
        description="Run TSR pipeline: detect tables/cells -> OCR -> structure -> HTML",
    )
    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Image file, PDF, or folder of images",
    )
    parser.add_argument(
        "--output", "-o",
        default=str(ROOT / "outputs" / "pipeline"),
        help="Output directory (default: outputs/pipeline)",
    )
    parser.add_argument("--config", default=None, help="Optional config.yaml path")
    parser.add_argument("--pdf-dpi", type=int, default=150, help="PDF rasterization DPI")
    parser.add_argument("--max-tables", type=int, default=None)
    parser.add_argument("--table-conf", type=float, default=None)
    parser.add_argument("--cell-conf", type=float, default=None)
    parser.add_argument(
        "--detect-only",
        action="store_true",
        help="Skip OCR, structure decoding, and HTML export",
    )
    parser.add_argument(
        "--no-html",
        action="store_true",
        help="Write JSON only",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config) if args.config else ROOT / "config.yaml"
    cfg = load_config(cfg_path)

    summary = run_documents(
        args.input,
        args.output,
        cfg=cfg,
        pdf_dpi=args.pdf_dpi,
        max_tables=args.max_tables,
        table_conf=args.table_conf,
        cell_conf=args.cell_conf,
        detect_only=args.detect_only,
        write_html=not args.no_html,
    )

    print(f"\nDone: {summary.ok_count} page(s) processed, {summary.error_count} error(s)")
    for page in summary.pages:
        tables = len(page.tables)
        print(f"  {page.label}: {tables} table(s)")
        print(f"    JSON: {page.json_path}")
        if page.html_path:
            print(f"    HTML: {page.html_path}")
    for err in summary.errors:
        print(f"  ERROR: {err}")

    return 1 if summary.error_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
