"""Val-only span decoder sweep: dump YOLO boxes once, replay settings.

Does not train. Does not score the frozen test set.

Row/column/header stay at ``--conf`` (default 0.15). Only spanning-cell and
projected-row-header boxes use ``--span-conf``. Ground-truth HTML stays at
the Phase A decoder (span_iob=0.5).

  python scripts/sweep_span_decoder.py --split val --weights models/structure_best.pt
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.eval.report import decode_with_words, group_summary, score_structures
from src.eval.teds import TEDS
from src.pubtables.paths import PubTablesPaths
from src.pubtables.predict import filter_objects, yolo_result_to_objects
from src.pubtables.voc import read_structure_xml

GT_SPAN_IOB = 0.5
SPAN_CONFS = (0.15, 0.25, 0.35)
SPAN_IOBS = (0.5, 0.6)


def _parse_floats(text: str) -> tuple[float, ...]:
    return tuple(float(x.strip()) for x in text.split(",") if x.strip())


def dump_boxes(
    *,
    ids: list[str],
    split: str,
    paths: PubTablesPaths,
    weights: Path,
    dump_conf: float,
    iou: float,
    imgsz: int,
    device: str,
    dump_path: Path,
) -> None:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    dump_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with dump_path.open("w", encoding="utf-8") as f:
        for n, table_id in enumerate(ids, 1):
            image = paths.image_path(split, table_id)
            result = model.predict(
                source=str(image),
                imgsz=imgsz,
                conf=dump_conf,
                iou=iou,
                device=device,
                verbose=False,
            )[0]
            objects = yolo_result_to_objects(result, min_conf=0.0)
            f.write(
                json.dumps(
                    {
                        "id": table_id,
                        "pred": [
                            {
                                "label": o["label"],
                                "bbox": [round(v, 2) for v in o["bbox"]],
                                "score": round(float(o["score"]), 4),
                            }
                            for o in objects
                        ],
                    },
                    separators=(",", ":"),
                )
                + "\n"
            )
            if n % 25 == 0 or n == len(ids):
                print(f"dump [{n}/{len(ids)}] {table_id} boxes={len(objects)}")
    print(f"wrote {dump_path} in {time.time() - started:.1f}s")


def load_dump(dump_path: Path) -> dict[str, list[dict]]:
    by_id: dict[str, list[dict]] = {}
    with dump_path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            by_id[row["id"]] = row["pred"]
    return by_id


def score_setting(
    *,
    ids: list[str],
    flags: dict,
    paths,
    split: str,
    pred_by_id: dict[str, list[dict]],
    band_conf: float,
    span_conf: float,
    span_iob: float,
    teds_full: TEDS,
    teds_struct: TEDS,
) -> tuple[dict, list[dict]]:
    per_table = []
    for table_id in ids:
        ann = read_structure_xml(paths.xml_path(split, table_id))
        words = json.loads(paths.words_path(table_id).read_text(encoding="utf-8"))
        true = decode_with_words(ann.objects, words, span_iob=GT_SPAN_IOB)
        pred_objects = filter_objects(
            pred_by_id[table_id],
            min_conf=band_conf,
            span_conf=span_conf,
        )
        pred = decode_with_words(pred_objects, words, span_iob=span_iob)
        metrics = score_structures(pred, true, teds_full, teds_struct)
        complex_table = flags[table_id]["complex"] == "1"
        per_table.append(
            {
                "id": table_id,
                "complex": int(complex_table),
                **{k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()},
            }
        )
    return group_summary(per_table), per_table


def pick_setting(rows: list[dict], *, max_complex_drop: float) -> dict:
    baseline = next(r for r in rows if r["span_conf"] == 0.15 and r["span_iob"] == 0.5)
    base_complex = baseline["complex_teds_struct"]
    feasible = [
        r
        for r in rows
        if r["complex_teds_struct"] + 1e-9 >= base_complex - max_complex_drop
    ]
    improved = [r for r in feasible if r["simple_spans_pred"] < baseline["simple_spans_pred"]]
    pool = improved or feasible
    winner = min(
        pool,
        key=lambda r: (
            r["simple_spans_pred"],
            -r["complex_teds_struct"],
            -r["complex_span_recall"],
            r["span_conf"],
            r["span_iob"],
        ),
    )
    if winner["simple_spans_pred"] >= baseline["simple_spans_pred"]:
        decision = "no_gain_use_span_merge"
        note = (
            "No setting cut simple fake spans without missing the complex TEDS "
            f"budget ({max_complex_drop:.3f}). Keep baseline and add a span-merge module."
        )
    elif winner is baseline or (
        winner["span_conf"] == baseline["span_conf"] and winner["span_iob"] == baseline["span_iob"]
    ):
        decision = "keep_baseline"
        note = "Baseline already the best feasible setting."
    else:
        decision = "freeze"
        note = (
            f"Freeze span_conf={winner['span_conf']} span_iob={winner['span_iob']}: "
            f"simple spans_pred {baseline['simple_spans_pred']} -> {winner['simple_spans_pred']}, "
            f"complex TEDS-struct {base_complex:.4f} -> {winner['complex_teds_struct']:.4f}."
        )
    return {"decision": decision, "note": note, "winner": winner, "baseline": baseline}


def main() -> int:
    cfg = load_config()
    sd = cfg["structure_detector"]
    default_weights = ROOT / cfg["paths"]["structure_weights"]

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--split", choices=("val",), default="val")
    p.add_argument("--manifest", default=None)
    p.add_argument("--weights", type=Path, default=default_weights)
    p.add_argument("--conf", type=float, default=sd["conf"], help="row/column/header floor")
    p.add_argument("--dump-conf", type=float, default=0.05)
    p.add_argument("--span-confs", default=",".join(str(x) for x in SPAN_CONFS))
    p.add_argument("--span-iobs", default=",".join(str(x) for x in SPAN_IOBS))
    p.add_argument("--iou", type=float, default=sd["iou"])
    p.add_argument("--imgsz", type=int, default=sd["imgsz"])
    p.add_argument("--device", default=cfg["inference"]["device"])
    p.add_argument("--max-complex-drop", type=float, default=0.01)
    p.add_argument("--dump", type=Path, default=None)
    p.add_argument("--reuse-dump", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    manifest = args.manifest or f"structure_{args.split}"
    weights = args.weights
    if not weights.exists():
        raise SystemExit(f"missing weights {weights}")

    paths = PubTablesPaths(cfg)
    ids = paths.read_manifest(manifest)
    flags = paths.read_flags(args.split)
    out_dir = args.out or (ROOT / "outputs" / "phase_b" / f"{manifest}_span_sweep")
    out_dir.mkdir(parents=True, exist_ok=True)
    dump_path = args.dump or (out_dir / "boxes.jsonl")

    if args.reuse_dump and dump_path.exists():
        print(f"reusing {dump_path}")
    else:
        dump_boxes(
            ids=ids,
            split=args.split,
            paths=paths,
            weights=weights,
            dump_conf=args.dump_conf,
            iou=args.iou,
            imgsz=args.imgsz,
            device=args.device,
            dump_path=dump_path,
        )

    pred_by_id = load_dump(dump_path)
    missing = [i for i in ids if i not in pred_by_id]
    if missing:
        raise SystemExit(f"dump missing {len(missing)} ids, e.g. {missing[0]}")

    span_confs = _parse_floats(args.span_confs)
    span_iobs = _parse_floats(args.span_iobs)
    teds_full, teds_struct = TEDS(), TEDS(structure_only=True)
    table_rows = []
    started = time.time()
    for span_conf, span_iob in product(span_confs, span_iobs):
        grouped, per_table = score_setting(
            ids=ids,
            flags=flags,
            paths=paths,
            split=args.split,
            pred_by_id=pred_by_id,
            band_conf=args.conf,
            span_conf=span_conf,
            span_iob=span_iob,
            teds_full=teds_full,
            teds_struct=teds_struct,
        )
        row = {
            "span_conf": span_conf,
            "span_iob": span_iob,
            "band_conf": args.conf,
            "simple_teds_struct": grouped["simple"]["teds_struct"],
            "simple_spans_pred": grouped["simple"]["spans_pred"],
            "complex_teds_struct": grouped["complex"]["teds_struct"],
            "complex_teds": grouped["complex"]["teds"],
            "complex_span_precision": grouped["complex"]["span_precision"],
            "complex_span_recall": grouped["complex"]["span_recall"],
            "all_teds_struct": grouped["all"]["teds_struct"],
            "all_teds": grouped["all"]["teds"],
        }
        table_rows.append(row)
        setting_dir = out_dir / f"span{span_conf:g}_iob{span_iob:g}"
        setting_dir.mkdir(parents=True, exist_ok=True)
        (setting_dir / "summary.json").write_text(
            json.dumps(grouped, indent=2), encoding="utf-8"
        )
        with open(setting_dir / "per_table.csv", "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(per_table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(per_table)
        print(
            f"span_conf={span_conf:g} span_iob={span_iob:g} "
            f"simple_spans={row['simple_spans_pred']} "
            f"simple_TEDS-s={row['simple_teds_struct']:.4f} "
            f"complex_TEDS-s={row['complex_teds_struct']:.4f} "
            f"spanP={row['complex_span_precision']:.3f} "
            f"spanR={row['complex_span_recall']:.3f}"
        )

    choice = pick_setting(table_rows, max_complex_drop=args.max_complex_drop)
    report = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "split": args.split,
        "manifest": manifest,
        "weights": str(weights),
        "dump": str(dump_path),
        "dump_conf": args.dump_conf,
        "band_conf": args.conf,
        "gt_span_iob": GT_SPAN_IOB,
        "max_complex_drop": args.max_complex_drop,
        "seconds": round(time.time() - started, 1),
        "settings": table_rows,
        "choice": choice,
    }
    (out_dir / "sweep.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with open(out_dir / "sweep.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table_rows)
    print(json.dumps(choice, indent=2))
    print(f"wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
