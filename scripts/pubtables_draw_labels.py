"""Draw converted YOLO labels on train images for a visual check.

Left panel: rows and columns. Right panel: spanning cells, column header,
projected row headers. Uses train images only, never test.

  python scripts/pubtables_draw_labels.py --count 50
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from src.pubtables.paths import PubTablesPaths, label_path_for
from src.pubtables.yolo import read_yolo_objects

COLORS = {
    "table row": (0, 160, 255),
    "table column": (255, 120, 0),
    "table spanning cell": (0, 0, 220),
    "table column header": (0, 170, 0),
    "table projected row header": (200, 0, 200),
}
LEFT = ("table row", "table column")


def draw(image: np.ndarray, objects: list[dict], labels: tuple[str, ...]) -> np.ndarray:
    canvas = image.copy()
    overlay = image.copy()
    for obj in objects:
        if obj["label"] not in labels:
            continue
        x1, y1, x2, y2 = (int(round(v)) for v in obj["bbox"])
        color = COLORS[obj["label"]]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1)
    return cv2.addWeighted(overlay, 0.18, canvas, 0.82, 0)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--count", type=int, default=50)
    p.add_argument("--out", type=Path, default=ROOT / "outputs" / "phase_a" / "label_check")
    args = p.parse_args()

    paths = PubTablesPaths()
    flags = paths.read_flags("train")
    ids = paths.read_manifest("structure_train")[: args.count]
    args.out.mkdir(parents=True, exist_ok=True)
    right = tuple(k for k in COLORS if k not in LEFT)
    for table_id in ids:
        image_path = paths.image_path("train", table_id)
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"skip {table_id}: cannot read image")
            continue
        h, w = image.shape[:2]
        objects = read_yolo_objects(label_path_for(image_path), w, h)
        panel = np.hstack([draw(image, objects, LEFT), np.full((h, 8, 3), 255, np.uint8), draw(image, objects, right)])
        kind = "complex" if flags[table_id]["complex"] == "1" else "simple"
        cv2.imwrite(str(args.out / f"{kind}_{table_id}.jpg"), panel)
    print(f"wrote {len(ids)} images -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
