"""Phase A sanity check: ground-truth boxes through labels, decoder, and metrics.

Reference: XML boxes -> decoder -> words -> HTML.
Round trip: the YOLO label files written by pubtables_to_yolo.py, read back
-> decoder -> words -> HTML. Scores near 1.0 mean the converter, decoder,
and metric code agree; lower scores point to a bug, not a model error.

Also runs metric self-tests (identical tables score 1.0, damaged tables
score lower) and decoder consistency counts against the raw XML.

  python scripts/phase_a_sanity_check.py
  python scripts/phase_a_sanity_check.py --manifest structure_val --split val
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.grits import grits
from src.eval.spans import span_scores
from src.eval.teds import TEDS
from src.pubtables.paths import PubTablesPaths, label_path_for
from src.pubtables.structure import assign_words, decode_structure, structure_to_html
from src.pubtables.voc import read_structure_xml
from src.pubtables.yolo import read_yolo_objects

PASS_THRESHOLD = 0.99
METRICS = ("teds", "teds_struct", "grits_top", "grits_con", "grits_loc")
SPAN_COUNTS = ("spans_true", "spans_pred", "spans_matched")


def build(objects: list[dict], words: list[dict]) -> dict:
    structure = decode_structure(objects)
    assign_words(structure["cells"], words)
    return structure


def score(pred: dict, true: dict, teds_full: TEDS, teds_struct: TEDS) -> dict:
    out = {
        "teds": teds_full.evaluate(structure_to_html(pred), structure_to_html(true)),
        "teds_struct": teds_struct.evaluate(
            structure_to_html(pred, with_text=False), structure_to_html(true, with_text=False)
        ),
    }
    g = grits(true["cells"], pred["cells"])
    out.update({k: g[k] for k in ("grits_top", "grits_con", "grits_loc")})
    out.update(span_scores(true["cells"], pred["cells"]))
    return out


def self_test(objects: list[dict], words: list[dict], teds_full: TEDS, teds_struct: TEDS) -> dict:
    true = build(objects, words)
    same = score(build(objects, words), true, teds_full, teds_struct)

    rows = [o for o in objects if o["label"] == "table row"]
    last_row = max(rows, key=lambda o: o["bbox"][1])
    no_last_row = score(build([o for o in objects if o is not last_row], words), true, teds_full, teds_struct)

    span_labels = ("table spanning cell", "table projected row header")
    no_spans = score(build([o for o in objects if o["label"] not in span_labels], words), true, teds_full, teds_struct)

    checks = {
        "identical_scores_1": all(abs(same[m] - 1.0) < 1e-9 for m in METRICS + ("span_f1",)),
        "missing_row_lowers_teds_struct": no_last_row["teds_struct"] < 1.0,
        "missing_row_lowers_grits_top": no_last_row["grits_top"] < 1.0,
        "missing_spans_lowers_teds_struct": no_spans["teds_struct"] < 1.0,
        "missing_spans_lowers_grits_top": no_spans["grits_top"] < 1.0,
        "missing_spans_zero_span_recall": no_spans["span_recall"] == 0.0,
    }
    return {"checks": checks, "identical": same, "missing_last_row": no_last_row, "missing_spans": no_spans}


def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {"tables": 0}
    means = {m: round(statistics.mean(r[m] for r in rows), 4) for m in METRICS}
    counts = {k: sum(r[k] for r in rows) for k in SPAN_COUNTS}
    # Span precision/recall are pooled over all spans, not averaged per table.
    precision = counts["spans_matched"] / counts["spans_pred"] if counts["spans_pred"] else 1.0
    recall = counts["spans_matched"] / counts["spans_true"] if counts["spans_true"] else 1.0
    return {
        "tables": len(rows),
        **means,
        "span_precision": round(precision, 4),
        "span_recall": round(recall, 4),
        **counts,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--manifest", default="structure_test_smoke50")
    p.add_argument("--split", default="test")
    p.add_argument("--out", type=Path, default=ROOT / "outputs" / "phase_a" / "sanity")
    args = p.parse_args()

    paths = PubTablesPaths()
    flags = paths.read_flags(args.split)
    ids = paths.read_manifest(args.manifest)
    teds_full, teds_struct = TEDS(), TEDS(structure_only=True)

    per_table: list[dict] = []
    self_test_result = None
    started = time.time()
    for n, table_id in enumerate(ids, 1):
        ann = read_structure_xml(paths.xml_path(args.split, table_id))
        words = json.loads(paths.words_path(table_id).read_text(encoding="utf-8"))
        complex_table = flags[table_id]["complex"] == "1"

        true = build(ann.objects, words)
        label = label_path_for(paths.image_path(args.split, table_id))
        if not label.exists():
            raise SystemExit(f"missing label {label}; run scripts/pubtables_to_yolo.py --splits {args.split}")
        pred = build(read_yolo_objects(label, ann.width, ann.height), words)
        metrics = score(pred, true, teds_full, teds_struct)

        raw_rows = sum(o["label"] == "table row" for o in ann.objects)
        raw_cols = sum(o["label"] == "table column" for o in ann.objects)
        raw_spans = sum(o["label"] in ("table spanning cell", "table projected row header") for o in ann.objects)
        assigned = sum(len(c["text"].split()) for c in true["cells"])
        per_table.append(
            {
                "id": table_id,
                "complex": int(complex_table),
                **{k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()},
                "rows_xml": raw_rows,
                "rows_decoded": true["num_rows"],
                "cols_xml": raw_cols,
                "cols_decoded": true["num_cols"],
                "spans_xml": raw_spans,
                "spans_placed": true["placed_spans"],
                "spans_dropped": true["dropped_spans"],
                "words": len(words),
                "words_in_cells": assigned,
            }
        )
        if self_test_result is None and complex_table:
            self_test_result = self_test(ann.objects, words, teds_full, teds_struct)
            self_test_result["table_id"] = table_id
        print(f"[{n}/{len(ids)}] {table_id} {'complex' if complex_table else 'simple '} "
              f"TEDS-struct={metrics['teds_struct']:.4f} GriTS-Top={metrics['grits_top']:.4f}")

    simple = [r for r in per_table if not r["complex"]]
    complex_rows = [r for r in per_table if r["complex"]]
    consistency = {
        "row_count_mismatch": sum(r["rows_xml"] != r["rows_decoded"] for r in per_table),
        "col_count_mismatch": sum(r["cols_xml"] != r["cols_decoded"] for r in per_table),
        "tables_with_dropped_spans": sum(r["spans_dropped"] > 0 for r in per_table),
        "words_total": sum(r["words"] for r in per_table),
        "words_in_cells": sum(r["words_in_cells"] for r in per_table),
    }
    below = [r["id"] for r in per_table if min(r["teds_struct"], r["grits_top"]) < PASS_THRESHOLD]
    summary = {
        "manifest": args.manifest,
        "split": args.split,
        "seconds": round(time.time() - started, 1),
        "simple": summarize(simple),
        "complex": summarize(complex_rows),
        "all": summarize(per_table),
        "consistency": consistency,
        "self_test": self_test_result,
        "tables_below_threshold": below,
    }
    passed = (
        summary["all"]["teds_struct"] >= PASS_THRESHOLD
        and summary["all"]["grits_top"] >= PASS_THRESHOLD
        and summary["all"]["span_precision"] >= PASS_THRESHOLD
        and summary["all"]["span_recall"] >= PASS_THRESHOLD
        and self_test_result is not None
        and all(self_test_result["checks"].values())
        and consistency["row_count_mismatch"] == 0
        and consistency["col_count_mismatch"] == 0
    )
    summary["passed"] = passed

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / f"{args.manifest}_per_table.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(per_table)
    (args.out / f"{args.manifest}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + json.dumps({k: summary[k] for k in ("simple", "complex", "all", "consistency")}, indent=2))
    print(f"self-test checks: {self_test_result['checks'] if self_test_result else 'no complex table'}")
    print(f"tables below {PASS_THRESHOLD}: {len(below)}")
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
