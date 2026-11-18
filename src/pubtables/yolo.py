"""Convert between PubTables structure boxes and YOLO label lines."""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

from src.pubtables.voc import CLASS_ID, STRUCTURE_CLASSES


def objects_to_yolo_lines(objects: List[dict], width: int, height: int) -> Tuple[List[str], int]:
    """Return label lines and the number of objects skipped as empty after clipping."""
    lines: List[str] = []
    skipped = 0
    for obj in objects:
        cls = CLASS_ID.get(obj["label"])
        if cls is None:
            continue
        x1, y1, x2, y2 = obj["bbox"]
        x1, x2 = max(0.0, min(x1, width)), max(0.0, min(x2, width))
        y1, y2 = max(0.0, min(y1, height)), max(0.0, min(y2, height))
        if x2 <= x1 or y2 <= y1:
            skipped += 1
            continue
        cx = (x1 + x2) / 2.0 / width
        cy = (y1 + y2) / 2.0 / height
        w = (x2 - x1) / width
        h = (y2 - y1) / height
        lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines, skipped


def read_yolo_objects(label_path: Path, width: int, height: int) -> List[dict]:
    """Read a YOLO label file back into pixel boxes (score column optional)."""
    objects: List[dict] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls = int(parts[0])
        cx, cy, w, h = (float(v) for v in parts[1:5])
        score = float(parts[5]) if len(parts) > 5 else 1.0
        objects.append(
            {
                "label": STRUCTURE_CLASSES[cls],
                "bbox": [
                    (cx - w / 2) * width,
                    (cy - h / 2) * height,
                    (cx + w / 2) * width,
                    (cy + h / 2) * height,
                ],
                "score": score,
            }
        )
    return objects
