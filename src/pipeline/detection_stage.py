from pathlib import Path
import argparse
import copy
import cv2
import json
import logging
from typing import Optional, Union

from src.config import load_config, ROOT
from src.detection.table_detector import TableDetector
from src.detection.cell_detector import CellDetector

logger = logging.getLogger(__name__)


def run_detection(
    image_path: Union[str, Path],
    *,
    max_tables: Optional[int] = None,
    table_conf: Optional[float] = None,
    cell_conf: Optional[float] = None,
) -> list[dict]:
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image not found: {image_path.resolve()}\n"
            "Use a real file under data/raw/, e.g. data/raw/invoice2.jpg"
        )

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

    table_det = TableDetector(cfg=cfg)
    cell_det = CellDetector(cfg=cfg)
    pad_ratio = cfg["crop"]["pad_ratio"]

    tables = table_det.predict(image)
    results = []

    if not tables:
        logger.warning(
            "No tables detected in %s. Check models/table_best.pt and table_detector.conf.",
            image_path.name,
        )

    for i, t in enumerate(tables):
        crop, table_bbox = TableDetector.crop_table(image, t["bbox"], pad_ratio)
        cells_local = cell_det.predict(crop)
        cells_page = CellDetector.to_page_coords(cells_local, table_bbox)

        logger.info(
            "Table %d: conf=%.4f cells=%d bbox=%s",
            i,
            t["confidence"],
            len(cells_page),
            table_bbox,
        )

        results.append({
            "table_id": i,
            "table_bbox": table_bbox,
            "table_confidence": t["confidence"],
            "cells": cells_page,
            "crop_shape": list(crop.shape[:2]),
        })

        if cfg["inference"].get("save_debug"):
            _save_debug(cfg, image_path, i, image, table_bbox, cells_page)

    total_cells = sum(len(r["cells"]) for r in results)
    logger.info(
        "Done: %s -> tables=%d total_cells=%d (weights: %s, %s)",
        image_path.name,
        len(results),
        total_cells,
        cfg["paths"]["table_weights"],
        cfg["paths"]["cell_weights"],
    )
    return results


def _save_debug(cfg, image_path, table_id, image, table_bbox, cells):
    out_dir = ROOT / cfg["inference"]["debug_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    vis = image.copy()
    x1, y1, x2, y2 = table_bbox
    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
    for c in cells:
        bx = c["bbox_page"]
        cv2.rectangle(vis, (bx[0], bx[1]), (bx[2], bx[3]), (255, 0, 0), 1)
    stem = Path(image_path).stem
    cv2.imwrite(str(out_dir / f"{stem}_table{table_id}.jpg"), vis)


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Run table + cell detection")
    parser.add_argument("--image", required=True, help="Path to document image")
    parser.add_argument("--json-out", default=None, help="Optional JSON output path")
    parser.add_argument("--max-tables", type=int, default=None, help="Override inference.max_tables")
    parser.add_argument("--table-conf", type=float, default=None, help="Override table_detector.conf")
    parser.add_argument("--cell-conf", type=float, default=None, help="Override cell_detector.conf")
    args = parser.parse_args()

    results = run_detection(
        args.image,
        max_tables=args.max_tables,
        table_conf=args.table_conf,
        cell_conf=args.cell_conf,
    )
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
