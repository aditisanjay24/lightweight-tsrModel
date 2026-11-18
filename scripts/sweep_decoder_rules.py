"""Val-only decoder-rule ablation on dumped YOLO boxes.

Does not train. Does not score the frozen test set. Ground-truth HTML stays
at the Phase A decoder. Span-box floors stay at the frozen sweep
(span_conf=0.35, span_iob=0.5).

  python scripts/sweep_decoder_rules.py --dump outputs/phase_b/structure_val_span_sweep/boxes.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

from src.config import load_config
from src.eval.report import decode_with_words, group_summary, score_structures
from src.eval.teds import TEDS
from src.pubtables.paths import PubTablesPaths
from src.pubtables.predict import filter_objects
from src.pubtables.structure import decode_structure
from src.pubtables.voc import read_structure_xml

GT_SPAN_IOB = 0.5


def load_dump(dump_path: Path) -> dict[str, list[dict]]:
    by_id: dict[str, list[dict]] = {}
    with dump_path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            by_id[row["id"]] = row["pred"]
    return by_id

SETTINGS = (
    {
        "name": "baseline",
        "prh_min_col_frac": 0.0,
        "fill_holes": True,
        "word_veto": False,
    },
    {
        "name": "prh_width",
        "prh_min_col_frac": 0.9,
        "fill_holes": True,
        "word_veto": False,
    },
    {
        "name": "no_holes",
        "prh_min_col_frac": 0.0,
        "fill_holes": False,
        "word_veto": False,
    },
    {
        "name": "word_veto",
        "prh_min_col_frac": 0.0,
        "fill_holes": True,
        "word_veto": True,
    },
    {
        "name": "prh_width+no_holes",
        "prh_min_col_frac": 0.9,
        "fill_holes": False,
        "word_veto": False,
    },
    {
        "name": "prh_width+word_veto",
        "prh_min_col_frac": 0.9,
        "fill_holes": True,
        "word_veto": True,
    },
    {
        "name": "no_holes+word_veto",
        "prh_min_col_frac": 0.0,
        "fill_holes": False,
        "word_veto": True,
    },
    {
        "name": "all",
        "prh_min_col_frac": 0.9,
        "fill_holes": False,
        "word_veto": True,
    },
)


def _self_check() -> None:
    """Tiny grid checks so a decoder regression fails before the 500-table run."""
    rows = [
        {"label": "table row", "bbox": [0, 0, 30, 10], "score": 1.0},
        {"label": "table row", "bbox": [0, 10, 30, 20], "score": 1.0},
        {"label": "table row", "bbox": [0, 20, 30, 30], "score": 1.0},
    ]
    cols = [
        {"label": "table column", "bbox": [0, 0, 10, 30], "score": 1.0},
        {"label": "table column", "bbox": [10, 0, 20, 30], "score": 1.0},
        {"label": "table column", "bbox": [20, 0, 30, 30], "score": 1.0},
    ]
    prh_narrow = {"label": "table projected row header", "bbox": [0, 0, 20, 10], "score": 0.9}
    # Box (0,0)-(16,16) on 10px cells: IoB 1.0 / 0.6 / 0.6 / 0.36 → L-shape at 0.5.
    l_span = {"label": "table spanning cell", "bbox": [0, 0, 16, 16], "score": 0.9}
    fake_span = {"label": "table spanning cell", "bbox": [0, 0, 20, 10], "score": 0.9}
    words = [
        {"bbox": [1, 1, 9, 9], "text": "2", "block_num": 0, "line_num": 0, "span_num": 0},
        {"bbox": [11, 1, 19, 9], "text": "3", "block_num": 0, "line_num": 0, "span_num": 1},
    ]

    filled = decode_structure(rows + cols + [l_span], fill_holes=True)
    solid = decode_structure(rows + cols + [l_span], fill_holes=False)
    filled_keys = {
        (tuple(c["row_nums"]), tuple(c["column_nums"]))
        for c in filled["cells"]
        if len(c["row_nums"]) * len(c["column_nums"]) > 1
    }
    solid_keys = {
        (tuple(c["row_nums"]), tuple(c["column_nums"]))
        for c in solid["cells"]
        if len(c["row_nums"]) * len(c["column_nums"]) > 1
    }
    if filled_keys != {((0, 1), (0, 1))}:
        raise SystemExit(f"fill_holes should place a 2x2, got {filled_keys}")
    if not solid_keys or any(len(r) * len(c) == 4 for r, c in solid_keys):
        raise SystemExit(f"no-holes should not fill the 2x2, got {solid_keys}")

    wide = decode_structure(rows + cols + [prh_narrow], prh_min_col_frac=0.0)
    gated = decode_structure(rows + cols + [prh_narrow], prh_min_col_frac=0.9)
    if wide["placed_spans"] != 1 or gated["dropped_prh_narrow"] != 1:
        raise SystemExit(
            f"PRH gate failed: placed={wide['placed_spans']} "
            f"gated_dropped={gated['dropped_prh_narrow']}"
        )

    merged = decode_structure(rows + cols + [fake_span], words=words, word_veto=False)
    vetoed = decode_structure(rows + cols + [fake_span], words=words, word_veto=True)
    if merged["placed_spans"] != 1 or vetoed["dropped_word_veto"] != 1:
        raise SystemExit(
            f"word veto failed: placed={merged['placed_spans']} "
            f"vetoed={vetoed['dropped_word_veto']}"
        )
    print("decoder self-check ok")


def score_setting(
    *,
    ids: list[str],
    cache: dict,
    pred_by_id: dict[str, list[dict]],
    band_conf: float,
    span_conf: float,
    span_iob: float,
    prh_min_col_frac: float,
    fill_holes: bool,
    word_veto: bool,
    teds_full: TEDS,
    teds_struct: TEDS,
) -> tuple[dict, list[dict], dict]:
    per_table = []
    drops = {
        "placed_spans": 0,
        "dropped_spans": 0,
        "dropped_prh_narrow": 0,
        "dropped_not_rect": 0,
        "dropped_word_veto": 0,
    }
    for table_id in ids:
        item = cache[table_id]
        pred_objects = filter_objects(
            pred_by_id[table_id],
            min_conf=band_conf,
            span_conf=span_conf,
        )
        pred = decode_with_words(
            pred_objects,
            item["words"],
            span_iob=span_iob,
            prh_min_col_frac=prh_min_col_frac,
            fill_holes=fill_holes,
            word_veto=word_veto,
        )
        for k in drops:
            drops[k] += int(pred.get(k, 0))
        metrics = score_structures(pred, item["true"], teds_full, teds_struct)
        per_table.append(
            {
                "id": table_id,
                "complex": item["complex"],
                **{k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()},
            }
        )
    return group_summary(per_table), per_table, drops


def pick_setting(rows: list[dict], *, max_complex_drop: float) -> dict:
    baseline = next(r for r in rows if r["name"] == "baseline")
    base_complex = baseline["complex_teds_struct"]
    feasible = [
        r for r in rows if r["complex_teds_struct"] + 1e-9 >= base_complex - max_complex_drop
    ]
    winner = min(
        feasible,
        key=lambda r: (
            r["simple_spans_pred"],
            -r["complex_span_recall"],
            -r["complex_teds_struct"],
            0 if r["name"] == "baseline" else 1,
            r["name"],
        ),
    )
    if winner["name"] == "baseline":
        decision = "keep_baseline"
        note = "No rule cut simple fake spans inside the complex TEDS budget."
    else:
        decision = "freeze"
        note = (
            f"Freeze {winner['name']}: simple spans_pred "
            f"{baseline['simple_spans_pred']} -> {winner['simple_spans_pred']}, "
            f"complex span R {baseline['complex_span_recall']:.3f} -> "
            f"{winner['complex_span_recall']:.3f}, complex TEDS-struct "
            f"{base_complex:.4f} -> {winner['complex_teds_struct']:.4f}."
        )
    return {"decision": decision, "note": note, "winner": winner, "baseline": baseline}


def main() -> int:
    _self_check()
    cfg = load_config()
    sd = cfg["structure_detector"]

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--split", choices=("val",), default="val")
    p.add_argument("--manifest", default=None)
    p.add_argument("--conf", type=float, default=sd["conf"])
    p.add_argument("--span-conf", type=float, default=float(sd.get("span_conf", sd["conf"])))
    p.add_argument("--span-iob", type=float, default=float(sd.get("span_iob", 0.5)))
    p.add_argument(
        "--dump",
        type=Path,
        default=ROOT / "outputs" / "phase_b" / "structure_val_span_sweep" / "boxes.jsonl",
    )
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--max-complex-drop", type=float, default=0.01)
    p.add_argument(
        "--settings",
        default=",".join(s["name"] for s in SETTINGS),
        help="comma-separated setting names",
    )
    args = p.parse_args()

    wanted = {x.strip() for x in args.settings.split(",") if x.strip()}
    settings = [s for s in SETTINGS if s["name"] in wanted]
    if not settings:
        raise SystemExit(f"no matching settings in {args.settings}")
    if not args.dump.exists():
        raise SystemExit(f"missing dump {args.dump}")

    paths = PubTablesPaths(cfg)
    manifest = args.manifest or f"structure_{args.split}"
    ids = paths.read_manifest(manifest)
    flags = paths.read_flags(args.split)
    pred_by_id = load_dump(args.dump)
    missing = [i for i in ids if i not in pred_by_id]
    if missing:
        raise SystemExit(f"dump missing {len(missing)} ids, e.g. {missing[0]}")

    out_dir = args.out or (ROOT / "outputs" / "phase_b" / f"{manifest}_decoder_rules")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"caching GT decode for {len(ids)} tables")
    cache = {}
    for table_id in ids:
        ann = read_structure_xml(paths.xml_path(args.split, table_id))
        words = json.loads(paths.words_path(table_id).read_text(encoding="utf-8"))
        cache[table_id] = {
            "words": words,
            "true": decode_with_words(ann.objects, words, span_iob=GT_SPAN_IOB),
            "complex": int(flags[table_id]["complex"] == "1"),
        }

    teds_full, teds_struct = TEDS(), TEDS(structure_only=True)
    table_rows = []
    started = time.time()
    for setting in settings:
        grouped, per_table, drops = score_setting(
            ids=ids,
            cache=cache,
            pred_by_id=pred_by_id,
            band_conf=args.conf,
            span_conf=args.span_conf,
            span_iob=args.span_iob,
            prh_min_col_frac=setting["prh_min_col_frac"],
            fill_holes=setting["fill_holes"],
            word_veto=setting["word_veto"],
            teds_full=teds_full,
            teds_struct=teds_struct,
        )
        row = {
            "name": setting["name"],
            "prh_min_col_frac": setting["prh_min_col_frac"],
            "fill_holes": int(setting["fill_holes"]),
            "word_veto": int(setting["word_veto"]),
            "simple_teds_struct": grouped["simple"]["teds_struct"],
            "simple_spans_pred": grouped["simple"]["spans_pred"],
            "complex_teds_struct": grouped["complex"]["teds_struct"],
            "complex_teds": grouped["complex"]["teds"],
            "complex_span_precision": grouped["complex"]["span_precision"],
            "complex_span_recall": grouped["complex"]["span_recall"],
            "all_teds_struct": grouped["all"]["teds_struct"],
            **drops,
        }
        table_rows.append(row)
        setting_dir = out_dir / setting["name"]
        setting_dir.mkdir(parents=True, exist_ok=True)
        (setting_dir / "summary.json").write_text(
            json.dumps({"grouped": grouped, "drops": drops, "setting": setting}, indent=2),
            encoding="utf-8",
        )
        with open(setting_dir / "per_table.csv", "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(per_table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(per_table)
        print(
            f"{setting['name']}: simple_spans={row['simple_spans_pred']} "
            f"simple_TEDS-s={row['simple_teds_struct']:.4f} "
            f"complex_TEDS-s={row['complex_teds_struct']:.4f} "
            f"spanP={row['complex_span_precision']:.3f} "
            f"spanR={row['complex_span_recall']:.3f} "
            f"drops={drops}"
        )

    choice = pick_setting(table_rows, max_complex_drop=args.max_complex_drop)
    report = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "split": args.split,
        "manifest": manifest,
        "dump": str(args.dump),
        "band_conf": args.conf,
        "span_conf": args.span_conf,
        "span_iob": args.span_iob,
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
