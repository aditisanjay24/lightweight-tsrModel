"""Build neighbor-pair features/labels for the learned merge classifier.

Uses dumped 12k boxes on a held-out train manifest (not structure_train_12k)
so the detector is not scored on its own training images. Ground-truth cells
come from the Phase A decode of the XML. Labels: adjacent predicted slots
merge iff they map (IoB) to the same GT cell.

Does not touch the frozen test set.

  python scripts/build_merge_pairs.py ^
    --dump outputs/phase_b/merge/merge_train_boxes_12k.jsonl ^
    --split train --manifest structure_merge_train ^
    --out outputs/phase_b/merge/merge_train_pairs.npz
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

from src.config import load_config
from src.eval.report import decode_with_words
from src.pubtables.learned_merge import FEATURE_NAMES, collect_table_pairs
from src.pubtables.paths import PubTablesPaths
from src.pubtables.voc import read_structure_xml


def load_dump(dump_path: Path) -> dict[str, list[dict]]:
    by_id: dict[str, list[dict]] = {}
    with dump_path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            by_id[row["id"]] = row["pred"]
    return by_id


def main() -> int:
    cfg = load_config()
    sd = cfg["structure_detector"]
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dump", type=Path, required=True)
    p.add_argument("--split", choices=("train", "val"), default="train")
    p.add_argument("--manifest", default="structure_merge_train")
    p.add_argument("--conf", type=float, default=sd["conf"])
    p.add_argument("--span-conf", type=float, default=sd["span_conf"])
    p.add_argument(
        "--missed-only",
        action="store_true",
        help="only pairs still free after hard-span decode (recall-push set)",
    )
    p.add_argument(
        "--box-supported-only",
        action="store_true",
        help="only pairs covered by the same YOLO span/PRH box",
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    if args.split == "test":
        raise SystemExit("refusing to build pairs from the frozen test set")
    if not args.dump.exists():
        raise SystemExit(f"missing dump {args.dump}")

    paths = PubTablesPaths(cfg)
    ids = paths.read_manifest(args.manifest)
    dumps = load_dump(args.dump)
    missing = [i for i in ids if i not in dumps]
    if missing:
        raise SystemExit(f"{len(missing)} ids missing from dump, e.g. {missing[0]}")

    X_all: list[list[float]] = []
    y_all: list[int] = []
    started = time.time()
    for n, table_id in enumerate(ids, 1):
        ann = read_structure_xml(paths.xml_path(args.split, table_id))
        words = json.loads(paths.words_path(table_id).read_text(encoding="utf-8"))
        true = decode_with_words(ann.objects, words)  # Phase A GT defaults
        X, y = collect_table_pairs(
            dumps[table_id],
            true["cells"],
            words,
            conf=args.conf,
            span_conf=args.span_conf,
            missed_only=args.missed_only,
            box_supported_only=args.box_supported_only,
            span_iob=float(sd.get("span_iob", 0.5)),
            fill_holes=bool(cfg.get("structure_decoder", {}).get("fill_holes", False)),
        )
        X_all.extend(X)
        y_all.extend(y)
        if n % 50 == 0 or n == len(ids):
            pos = sum(y_all)
            print(f"[{n}/{len(ids)}] pairs={len(y_all)} merge={pos} no_merge={len(y_all) - pos}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        X=np.asarray(X_all, dtype=np.float32),
        y=np.asarray(y_all, dtype=np.int8),
        feature_names=np.asarray(FEATURE_NAMES),
        manifest=args.manifest,
        dump=str(args.dump),
        conf=args.conf,
        span_conf=args.span_conf,
    )
    pos = int(sum(y_all))
    print(
        f"wrote {args.out} pairs={len(y_all)} merge={pos} "
        f"rate={pos / max(len(y_all), 1):.4f} in {time.time() - started:.1f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
