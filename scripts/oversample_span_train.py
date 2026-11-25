"""Repeat hard train tables in the YOLO image list (span / dense grid).

Does not change images or labels. Val/test lists stay frozen. Extra lines are
copies of existing train image paths so YOLO sees merged-cell and dense-grid
tables more often during fine-tune.

  python scripts/oversample_span_train.py --repeats 1
  python scripts/oversample_span_train.py --src data/pubtables/yolo/structure_train_20k.txt --out data/pubtables/yolo/structure_train_20k_span_grid.txt --repeats 1 --grid-repeats 1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pubtables.paths import label_path_for
from src.pubtables.voc import CLASS_ID

SPAN_IDS = {CLASS_ID["table spanning cell"], CLASS_ID["table projected row header"]}
ROW_ID = CLASS_ID["table row"]
COL_ID = CLASS_ID["table column"]


def label_stats(label_path: Path) -> tuple[bool, int, int]:
    has_span = False
    n_rows = 0
    n_cols = 0
    if not label_path.exists():
        return has_span, n_rows, n_cols
    for line in label_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        cls = int(line.split()[0])
        if cls in SPAN_IDS:
            has_span = True
        elif cls == ROW_ID:
            n_rows += 1
        elif cls == COL_ID:
            n_cols += 1
    return has_span, n_rows, n_cols


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--src",
        type=Path,
        default=ROOT / "data" / "pubtables" / "yolo" / "structure_train_12k.txt",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data" / "pubtables" / "yolo" / "structure_train_12k_span.txt",
    )
    p.add_argument("--repeats", type=int, default=2, help="extra copies of each span table")
    p.add_argument(
        "--grid-repeats",
        type=int,
        default=0,
        help="extra copies of dense-grid tables (many rows or columns)",
    )
    p.add_argument("--grid-min-rows", type=int, default=15)
    p.add_argument("--grid-min-cols", type=int, default=8)
    args = p.parse_args()

    paths = [ln.strip() for ln in args.src.read_text(encoding="utf-8").splitlines() if ln.strip()]
    span_paths: list[str] = []
    grid_paths: list[str] = []
    for image in paths:
        has_span, n_rows, n_cols = label_stats(label_path_for(Path(image)))
        if has_span:
            span_paths.append(image)
        if n_rows >= args.grid_min_rows or n_cols >= args.grid_min_cols:
            grid_paths.append(image)
    out_lines = list(paths)
    for _ in range(args.repeats):
        out_lines.extend(span_paths)
    for _ in range(args.grid_repeats):
        out_lines.extend(grid_paths)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print(
        f"src={len(paths)} span_tables={len(span_paths)} repeats={args.repeats} "
        f"grid_tables={len(grid_paths)} grid_repeats={args.grid_repeats} "
        f"out={len(out_lines)} -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
