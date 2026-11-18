"""Val-only word-gap row-split sweep on dumped YOLO boxes.

Does not train. Does not score the frozen test set. Ground-truth HTML stays
at the Phase A decoder. Every other decoder setting comes from config.yaml.

Tables where the rule splits nothing decode identically to the baseline, so
their scores are copied from ``--baseline-csv`` instead of rescored.

  python scripts/sweep_row_split.py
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
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

from src.config import load_config
from src.eval.report import decode_with_words, group_summary, score_structures
from src.eval.teds import TEDS
from src.pubtables.paths import PubTablesPaths
from src.pubtables.predict import filter_objects
from src.pubtables.structure import decode_structure, pred_decode_kwargs
from src.pubtables.voc import read_structure_xml

GAPS = (0.3, 0.5, 0.8)
COL_FRACS = (0.5, 0.8)
INT_FIELDS = ("complex", "spans_true", "spans_pred", "spans_matched")


def _floats(text: str) -> tuple[float, ...]:
    return tuple(float(x) for x in text.split(",") if x.strip())


def load_dump(dump_path: Path) -> dict[str, list[dict]]:
    by_id: dict[str, list[dict]] = {}
    with dump_path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            by_id[row["id"]] = row["pred"]
    return by_id


def load_baseline(path: Path) -> dict[str, dict]:
    out = {}
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["id"]] = {
                k: (row[k] if k == "id" else int(row[k]) if k in INT_FIELDS else float(row[k]))
                for k in row
            }
    return out


def _self_check() -> None:
    cols = [
        {"label": "table column", "bbox": [0, 0, 50, 40], "score": 1.0},
        {"label": "table column", "bbox": [50, 0, 100, 40], "score": 1.0},
        {"label": "table column", "bbox": [100, 0, 150, 40], "score": 1.0},
    ]
    one_row = [{"label": "table row", "bbox": [0, 0, 150, 40], "score": 1.0}]

    def word(x0, y0, text):
        return {"bbox": [x0, y0, x0 + 30, y0 + 8], "text": text}

    merged = [word(5, 4, "a"), word(55, 4, "1"), word(105, 4, "2"),
              word(5, 26, "b"), word(55, 26, "3"), word(105, 26, "4")]
    wrapped = [word(5, 4, "long"), word(5, 26, "label"), word(55, 4, "1"), word(105, 4, "2")]
    split = decode_structure(one_row + cols, words=merged, row_split_gap=0.5)
    kept = decode_structure(one_row + cols, words=wrapped, row_split_gap=0.5)
    off = decode_structure(one_row + cols, words=merged)
    if split["num_rows"] != 2 or kept["num_rows"] != 1 or off["num_rows"] != 1:
        raise SystemExit(
            f"row split self-check failed: merged={split['num_rows']} "
            f"wrapped={kept['num_rows']} off={off['num_rows']}"
        )
    print("row-split self-check ok")


def main() -> int:
    _self_check()
    cfg = load_config()
    sd = cfg["structure_detector"]
    phase_b = ROOT / "outputs" / "phase_b"

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--split", choices=("val",), default="val")
    p.add_argument("--manifest", default=None)
    p.add_argument("--dump", type=Path, default=phase_b / "structure_val_span_sweep" / "boxes.jsonl")
    p.add_argument(
        "--baseline-csv",
        type=Path,
        default=phase_b / "structure_val_decoder_rules" / "no_holes" / "per_table.csv",
        help="per-table scores for the current frozen decoder",
    )
    p.add_argument("--gaps", default=",".join(map(str, GAPS)))
    p.add_argument("--col-fracs", default=",".join(map(str, COL_FRACS)))
    p.add_argument("--max-simple-drop", type=float, default=0.002)
    p.add_argument("--min-complex-gain", type=float, default=0.002)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    paths = PubTablesPaths(cfg)
    manifest = args.manifest or f"structure_{args.split}"
    ids = paths.read_manifest(manifest)
    flags = paths.read_flags(args.split)
    pred_by_id = load_dump(args.dump)
    baseline = load_baseline(args.baseline_csv)
    missing = [i for i in ids if i not in pred_by_id or i not in baseline]
    if missing:
        raise SystemExit(f"dump or baseline missing {len(missing)} ids, e.g. {missing[0]}")

    decode_kw = pred_decode_kwargs(cfg)
    decode_kw.pop("row_split_gap", None)
    decode_kw.pop("row_split_col_frac", None)
    out_dir = args.out or (phase_b / f"{manifest}_row_split")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"loading {len(ids)} tables")
    cache = {}
    for table_id in ids:
        ann = read_structure_xml(paths.xml_path(args.split, table_id))
        words = json.loads(paths.words_path(table_id).read_text(encoding="utf-8"))
        true = decode_with_words(ann.objects, words)
        cache[table_id] = {
            "words": words,
            "true": true,
            "objects": filter_objects(
                pred_by_id[table_id], min_conf=sd["conf"], span_conf=sd["span_conf"]
            ),
            "complex": int(flags[table_id]["complex"] == "1"),
        }

    teds_full, teds_struct = TEDS(), TEDS(structure_only=True)
    base_per_table = [baseline[i] for i in ids]
    settings = [(0.0, 0.0)] + list(product(_floats(args.gaps), _floats(args.col_fracs)))
    table_rows = []
    started = time.time()
    for gap, col_frac in settings:
        per_table = []
        changed = {"simple": 0, "complex": 0}
        added = 0
        shape_ok = {"simple": 0, "complex": 0}
        for table_id in ids:
            item = cache[table_id]
            group = "complex" if item["complex"] else "simple"
            pred = decode_with_words(
                item["objects"],
                item["words"],
                row_split_gap=gap,
                row_split_col_frac=col_frac,
                **decode_kw,
            )
            true = item["true"]
            shape_ok[group] += int(
                pred["num_rows"] == true["num_rows"] and pred["num_cols"] == true["num_cols"]
            )
            if pred["split_rows"] == 0:
                per_table.append(baseline[table_id])
                continue
            changed[group] += 1
            added += pred["split_rows"]
            metrics = score_structures(pred, true, teds_full, teds_struct)
            per_table.append(
                {
                    "id": table_id,
                    "complex": item["complex"],
                    **{k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()},
                }
            )
        grouped = group_summary(per_table)
        row = {
            "row_split_gap": gap,
            "row_split_col_frac": col_frac,
            "rows_added": added,
            "simple_tables_changed": changed["simple"],
            "complex_tables_changed": changed["complex"],
            "simple_grid_ok": shape_ok["simple"],
            "complex_grid_ok": shape_ok["complex"],
            "simple_teds_struct": grouped["simple"]["teds_struct"],
            "simple_spans_pred": grouped["simple"]["spans_pred"],
            "complex_teds_struct": grouped["complex"]["teds_struct"],
            "complex_teds": grouped["complex"]["teds"],
            "complex_span_precision": grouped["complex"]["span_precision"],
            "complex_span_recall": grouped["complex"]["span_recall"],
            "all_teds_struct": grouped["all"]["teds_struct"],
        }
        table_rows.append(row)
        setting_dir = out_dir / f"gap{gap:g}_col{col_frac:g}"
        setting_dir.mkdir(parents=True, exist_ok=True)
        (setting_dir / "summary.json").write_text(json.dumps(grouped, indent=2), encoding="utf-8")
        with open(setting_dir / "per_table.csv", "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(per_table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(per_table)
        print(
            f"gap={gap:g} col_frac={col_frac:g} rows_added={added} "
            f"changed simple/complex={changed['simple']}/{changed['complex']} "
            f"grid_ok simple/complex={shape_ok['simple']}/{shape_ok['complex']} "
            f"simple_TEDS-s={row['simple_teds_struct']:.4f} "
            f"complex_TEDS-s={row['complex_teds_struct']:.4f} "
            f"spanP={row['complex_span_precision']:.3f} spanR={row['complex_span_recall']:.3f}"
        )

    base = table_rows[0]
    feasible = [
        r for r in table_rows[1:]
        if r["simple_teds_struct"] + 1e-9 >= base["simple_teds_struct"] - args.max_simple_drop
        and r["complex_teds_struct"] >= base["complex_teds_struct"] + args.min_complex_gain
    ]
    if feasible:
        winner = max(
            feasible,
            key=lambda r: (r["complex_teds_struct"], r["complex_span_recall"], r["row_split_gap"]),
        )
        choice = {
            "decision": "freeze",
            "note": (
                f"Freeze row_split_gap={winner['row_split_gap']} "
                f"row_split_col_frac={winner['row_split_col_frac']}: complex TEDS-struct "
                f"{base['complex_teds_struct']:.4f} -> {winner['complex_teds_struct']:.4f}, "
                f"simple {base['simple_teds_struct']:.4f} -> {winner['simple_teds_struct']:.4f}."
            ),
            "winner": winner,
        }
    else:
        choice = {
            "decision": "keep_off",
            "note": "No setting raised complex TEDS-struct without hurting simple tables.",
            "winner": base,
        }
    report = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "split": args.split,
        "manifest": manifest,
        "dump": str(args.dump),
        "baseline_csv": str(args.baseline_csv),
        "decoder": decode_kw,
        "max_simple_drop": args.max_simple_drop,
        "min_complex_gain": args.min_complex_gain,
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
