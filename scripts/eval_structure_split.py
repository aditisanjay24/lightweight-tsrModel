"""Score a structure-detector checkpoint on a frozen split.

Default is **validation**. Test is refused unless you pass --allow-test.
That keeps Phase B from peeking at the paper test set.

  python scripts/eval_structure_split.py --weights models/structure_best.pt
  python scripts/eval_structure_split.py --split val --manifest structure_val
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.eval.report import group_summary, decode_with_words, score_structures
from src.eval.teds import TEDS
from src.pubtables.paths import PubTablesPaths
from src.pubtables.predict import filter_objects, yolo_result_to_objects
from src.pubtables.structure import pred_decode_kwargs
from src.pubtables.voc import read_structure_xml


def git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    cfg = load_config()
    sd = cfg["structure_detector"]
    default_weights = ROOT / cfg["paths"]["structure_weights"]

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--split", choices=("train", "val", "test"), default="val")
    p.add_argument("--manifest", default=None, help="defaults to structure_<split>")
    p.add_argument("--weights", type=Path, default=default_weights)
    p.add_argument("--conf", type=float, default=sd["conf"])
    p.add_argument("--span-conf", type=float, default=sd.get("span_conf", sd["conf"]))
    p.add_argument("--span-iob", type=float, default=float(sd.get("span_iob", 0.5)))
    p.add_argument("--iou", type=float, default=sd["iou"])
    p.add_argument("--imgsz", type=int, default=sd["imgsz"])
    p.add_argument("--device", default=cfg["inference"]["device"])
    p.add_argument("--allow-test", action="store_true")
    p.add_argument("--learned-merge", action="store_true", help="use config learned_merge weights")
    p.add_argument("--merge-weights", type=Path, default=None)
    p.add_argument("--merge-threshold", type=float, default=None)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    if args.split == "test" and not args.allow_test:
        raise SystemExit("refusing to score the frozen test set; pass --allow-test only for the Phase C paper run")

    manifest = args.manifest or f"structure_{args.split}"
    weights = args.weights
    if not weights.exists():
        raise SystemExit(f"missing weights {weights}; train first")

    paths = PubTablesPaths(cfg)
    ids = paths.read_manifest(manifest)
    flags = paths.read_flags(args.split)
    out_dir = args.out or (ROOT / "outputs" / "phase_b" / f"{manifest}_{weights.stem}")
    out_dir.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO

    model = YOLO(str(weights))
    teds_full, teds_struct = TEDS(), TEDS(structure_only=True)
    decode_kw = pred_decode_kwargs(cfg, span_iob=args.span_iob)
    if args.learned_merge:
        decode_kw["learned_merge"] = True
        if args.merge_weights is not None:
            decode_kw["learned_merge_weights"] = str(args.merge_weights)
        if args.merge_threshold is not None:
            decode_kw["learned_merge_threshold"] = float(args.merge_threshold)
        if not decode_kw.get("learned_merge_weights"):
            raise SystemExit("--learned-merge needs learned_merge_weights in config or --merge-weights")
    per_table = []
    started = time.time()

    for n, table_id in enumerate(ids, 1):
        image = paths.image_path(args.split, table_id)
        ann = read_structure_xml(paths.xml_path(args.split, table_id))
        words = json.loads(paths.words_path(table_id).read_text(encoding="utf-8"))
        true = decode_with_words(ann.objects, words)

        result = model.predict(
            source=str(image),
            imgsz=args.imgsz,
            conf=min(args.conf, args.span_conf),
            iou=args.iou,
            device=args.device,
            verbose=False,
        )[0]
        pred_objects = filter_objects(
            yolo_result_to_objects(result, min_conf=0.0),
            min_conf=args.conf,
            span_conf=args.span_conf,
        )
        pred = decode_with_words(pred_objects, words, **decode_kw)
        metrics = score_structures(pred, true, teds_full, teds_struct)
        complex_table = flags[table_id]["complex"] == "1"
        per_table.append(
            {
                "id": table_id,
                "complex": int(complex_table),
                **{k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()},
                "pred_rows": pred["num_rows"],
                "pred_cols": pred["num_cols"],
                "true_rows": true["num_rows"],
                "true_cols": true["num_cols"],
                "n_pred_boxes": len(pred_objects),
            }
        )
        print(
            f"[{n}/{len(ids)}] {table_id} {'complex' if complex_table else 'simple '} "
            f"TEDS-struct={metrics['teds_struct']:.4f} GriTS-Top={metrics['grits_top']:.4f} "
            f"spanP={metrics['span_precision']:.3f} spanR={metrics['span_recall']:.3f}"
        )

    grouped = group_summary(per_table)
    summary = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "git": git_head(),
        "split": args.split,
        "manifest": manifest,
        "weights": str(weights),
        "weights_md5": md5(weights),
        "conf": args.conf,
        "span_conf": args.span_conf,
        "span_iob": args.span_iob,
        "decoder": pred_decode_kwargs(cfg, span_iob=args.span_iob),
        "iou": args.iou,
        "imgsz": args.imgsz,
        "device": str(args.device),
        "seconds": round(time.time() - started, 1),
        **grouped,
    }
    with open(out_dir / "per_table.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(per_table)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(grouped, indent=2))
    print(f"wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
