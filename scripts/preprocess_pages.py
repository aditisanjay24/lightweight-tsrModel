"""
Standalone, opt-in page preprocessing (deskew + denoise/contrast).

This script does NOT modify the existing TSR pipeline. It reads an
image / PDF / folder (reusing the same loader as run_pipeline.py),
applies deskew + CLAHE + denoise, and writes cleaned images to a new
output folder. Run the normal pipeline on that folder afterwards.

Rollback: simply stop running this script (or point run_pipeline.py
back at your original images) -- nothing else in the project changes.

Examples:
  # Clean a single image
  python scripts/preprocess_pages.py --input data/raw/invoice1.jpg --output data/preprocessed

  # Clean a PDF (all pages)
  python scripts/preprocess_pages.py --input invoice.pdf --output data/preprocessed --pdf-dpi 200

  # Clean a folder of images
  python scripts/preprocess_pages.py --input data/raw --output data/preprocessed

  # Then run the normal pipeline on the cleaned output
  python scripts/run_pipeline.py --input data/preprocessed/invoice1.png
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2

from src.config import load_config
from src.enhancements.preprocessing import preprocess_page_with_cfg
from src.pipeline.document_io import iter_document_pages

logger = logging.getLogger(__name__)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(
        description="Deskew + denoise/contrast-enhance pages before running the TSR pipeline "
        "(isolated, opt-in step; does not touch the existing pipeline).",
    )
    parser.add_argument("--input", "-i", required=True, help="Image, PDF, or folder of images")
    parser.add_argument(
        "--output", "-o",
        default=str(ROOT / "data" / "preprocessed"),
        help="Output folder for cleaned images (default: data/preprocessed)",
    )
    parser.add_argument("--config", default=None, help="Optional config.yaml path")
    parser.add_argument("--pdf-dpi", type=int, default=150, help="PDF rasterization DPI")
    parser.add_argument("--no-deskew", action="store_true", help="Skip deskew step")
    parser.add_argument("--no-denoise", action="store_true", help="Skip CLAHE + denoise step")
    parser.add_argument("--clahe-clip", type=float, default=None, help="Override preprocessing.clahe_clip")
    parser.add_argument("--denoise-h", type=float, default=None, help="Override preprocessing.denoise_h")
    args = parser.parse_args()

    cfg_path = Path(args.config) if args.config else ROOT / "config.yaml"
    cfg = load_config(cfg_path)
    pp_cfg = dict(cfg.get("preprocessing", {}))

    if args.clahe_clip is not None:
        pp_cfg["clahe_clip"] = args.clahe_clip
    if args.denoise_h is not None:
        pp_cfg["denoise_h"] = args.denoise_h
    if args.no_deskew:
        pp_cfg["deskew"] = False
    if args.no_denoise:
        pp_cfg["denoise"] = False

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for page in iter_document_pages(args.input, pdf_dpi=args.pdf_dpi):
        cleaned = preprocess_page_with_cfg(page.image, pp_cfg)
        out_path = out_dir / f"{page.label}.png"
        cv2.imwrite(str(out_path), cleaned)
        logger.info("Wrote %s", out_path)
        count += 1

    print(f"\nDone: {count} page(s) preprocessed -> {out_dir}")
    print("Next: run the normal pipeline on the cleaned images, e.g.")
    print(f"  python scripts\\run_pipeline.py --input {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
