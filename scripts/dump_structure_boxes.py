"""Run the structure detector once on a manifest and cache raw boxes as JSONL.

Same format as ``sweep_span_decoder.py`` dumps. Test is refused unless
--allow-test.

  python scripts/dump_structure_boxes.py --split val --weights models/structure_12k.pt --out outputs/phase_b/merge/val_boxes_12k.jsonl
  python scripts/dump_structure_boxes.py --split train --manifest structure_merge_train --weights models/structure_12k.pt --out outputs/phase_b/merge/merge_train_boxes_12k.jsonl
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

from src.config import load_config
from src.pubtables.paths import PubTablesPaths
from sweep_span_decoder import dump_boxes


def main() -> int:
    cfg = load_config()
    sd = cfg["structure_detector"]
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--split", choices=("train", "val", "test"), default="val")
    p.add_argument("--manifest", default=None, help="defaults to structure_<split>")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--dump-conf", type=float, default=0.05)
    p.add_argument("--iou", type=float, default=sd["iou"])
    p.add_argument("--imgsz", type=int, default=sd["imgsz"])
    p.add_argument("--device", default=cfg["inference"]["device"])
    p.add_argument("--allow-test", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    if args.split == "test" and not args.allow_test:
        raise SystemExit("refusing to touch the frozen test set; pass --allow-test only for Phase C")
    if not args.weights.exists():
        raise SystemExit(f"missing weights {args.weights}")

    paths = PubTablesPaths(cfg)
    ids = paths.read_manifest(args.manifest or f"structure_{args.split}")
    missing = [i for i in ids if not paths.image_path(args.split, i).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} images missing, e.g. {missing[0]}")
    dump_boxes(
        ids=ids,
        split=args.split,
        paths=paths,
        weights=args.weights,
        dump_conf=args.dump_conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device,
        dump_path=args.out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
