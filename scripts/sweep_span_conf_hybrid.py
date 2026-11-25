"""Val-only span_conf sweep with the frozen hybrid merge veto.

Uses dumped 12k boxes (no YOLO re-run, no test). Hard decoder stays frozen
except the span-box floor. Hybrid merge stays at the frozen threshold.

Goal: more true spans from weaker YOLO span boxes; hybrid should drop fakes.
Freeze in config only if complex span recall rises and all TEDS-struct stays
within ``--teds-budget`` of the span_conf=0.35 hybrid baseline.

  python scripts/sweep_span_conf_hybrid.py ^
    --dump outputs/phase_b/merge/val_boxes_12k.jsonl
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
from src.pubtables.learned_merge import MergeModel
from src.pubtables.paths import PubTablesPaths
from src.pubtables.predict import filter_objects
from src.pubtables.structure import pred_decode_kwargs
from src.pubtables.voc import read_structure_xml

SPAN_CONFS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35)


def git_head() -> str:
    import subprocess

    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True
        ).strip()
    except Exception:
        return ""


def load_dump(dump_path: Path) -> dict[str, list[dict]]:
    by_id: dict[str, list[dict]] = {}
    with dump_path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            by_id[row["id"]] = row["pred"]
    return by_id


def score_val(
    *,
    paths: PubTablesPaths,
    ids: list[str],
    flags: dict,
    dumps: dict[str, list[dict]],
    conf: float,
    span_conf: float,
    decode_kw: dict,
) -> dict:
    teds_full, teds_struct = TEDS(), TEDS(structure_only=True)
    per_table = []
    for table_id in ids:
        ann = read_structure_xml(paths.xml_path("val", table_id))
        words = json.loads(paths.words_path(table_id).read_text(encoding="utf-8"))
        true = decode_with_words(ann.objects, words)
        pred_objects = filter_objects(dumps[table_id], min_conf=conf, span_conf=span_conf)
        pred = decode_with_words(pred_objects, words, **decode_kw)
        metrics = score_structures(pred, true, teds_full, teds_struct)
        per_table.append(
            {
                "id": table_id,
                "complex": int(flags[table_id]["complex"] == "1"),
                **metrics,
            }
        )
    return group_summary(per_table), per_table


def main() -> int:
    cfg = load_config()
    sd = cfg["structure_detector"]
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dump", type=Path, default=ROOT / "outputs" / "phase_b" / "merge" / "val_boxes_12k.jsonl")
    p.add_argument("--merge-weights", type=Path, default=ROOT / "models" / "merge_logit.joblib")
    p.add_argument("--merge-threshold", type=float, default=0.90)
    p.add_argument("--conf", type=float, default=sd["conf"])
    p.add_argument("--teds-budget", type=float, default=0.01)
    p.add_argument(
        "--span-confs",
        default=",".join(str(x) for x in SPAN_CONFS),
    )
    p.add_argument("--out", type=Path, default=ROOT / "outputs" / "phase_b" / "structure_val_span_conf_hybrid")
    args = p.parse_args()

    if not args.dump.exists():
        raise SystemExit(f"missing dump {args.dump}")
    if not args.merge_weights.exists():
        raise SystemExit(f"missing merge weights {args.merge_weights}")

    span_confs = tuple(float(x.strip()) for x in args.span_confs.split(",") if x.strip())
    paths = PubTablesPaths(cfg)
    ids = paths.read_manifest("structure_val")
    flags = paths.read_flags("val")
    dumps = load_dump(args.dump)
    missing = [i for i in ids if i not in dumps]
    if missing:
        raise SystemExit(f"{len(missing)} ids missing from dump, e.g. {missing[0]}")

    merge_model = MergeModel.load(args.merge_weights)
    merge_model.threshold = float(args.merge_threshold)

    decode_kw = pred_decode_kwargs(cfg)
    decode_kw["learned_merge"] = True
    decode_kw["learned_merge_mode"] = "hybrid"
    decode_kw["learned_merge_model"] = merge_model
    decode_kw["learned_merge_weights"] = None
    decode_kw.pop("learned_merge_threshold", None)

    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    started = time.time()
    for span_conf in span_confs:
        t0 = time.time()
        grouped, per_table = score_val(
            paths=paths,
            ids=ids,
            flags=flags,
            dumps=dumps,
            conf=args.conf,
            span_conf=span_conf,
            decode_kw=decode_kw,
        )
        c = grouped["complex"]
        print(
            f"span_conf={span_conf:.2f} allTEDS={grouped['all']['teds_struct']:.4f} "
            f"cTEDS={c['teds_struct']:.4f} spanP={c['span_precision']:.3f} "
            f"spanR={c['span_recall']:.3f} simple_pred={grouped['simple']['spans_pred']} "
            f"in {time.time() - t0:.0f}s"
        )
        rows.append(
            {
                "span_conf": span_conf,
                "all_teds_struct": grouped["all"]["teds_struct"],
                "complex_teds_struct": c["teds_struct"],
                "simple_teds_struct": grouped["simple"]["teds_struct"],
                "complex_span_p": c["span_precision"],
                "complex_span_r": c["span_recall"],
                "complex_spans_pred": c["spans_pred"],
                "complex_spans_matched": c["spans_matched"],
                "simple_spans_pred": grouped["simple"]["spans_pred"],
                "grouped": grouped,
            }
        )
        setting_dir = args.out / f"span{span_conf:.2f}"
        setting_dir.mkdir(parents=True, exist_ok=True)
        (setting_dir / "summary.json").write_text(json.dumps(grouped, indent=2), encoding="utf-8")
        if per_table:
            with open(setting_dir / "per_table.csv", "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(per_table[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(per_table)

    baseline = next((r for r in rows if abs(r["span_conf"] - 0.35) < 1e-9), rows[-1])
    floor = baseline["all_teds_struct"] - args.teds_budget
    best = None
    for r in rows:
        ok = r["all_teds_struct"] >= floor
        key = (r["complex_span_r"], r["complex_span_p"], r["all_teds_struct"])
        print(
            f"pick? span_conf={r['span_conf']:.2f} ok={ok} "
            f"dR={r['complex_span_r'] - baseline['complex_span_r']:+.3f} "
            f"dP={r['complex_span_p'] - baseline['complex_span_p']:+.3f}"
        )
        if not ok:
            continue
        if best is None or key > (
            best["complex_span_r"],
            best["complex_span_p"],
            best["all_teds_struct"],
        ):
            best = r

    summary = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "git": git_head(),
        "dump": str(args.dump),
        "merge_weights": str(args.merge_weights),
        "merge_threshold": args.merge_threshold,
        "teds_budget": args.teds_budget,
        "baseline_span_conf": 0.35,
        "baseline": {k: v for k, v in baseline.items() if k != "grouped"},
        "selected": None
        if best is None
        else {k: v for k, v in best.items() if k != "grouped"},
        "seconds": round(time.time() - started, 1),
        "rows": [{k: v for k, v in r.items() if k != "grouped"} for r in rows],
    }
    (args.out / "sweep.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if best is None:
        print("no setting within TEDS budget; leaving span_conf=0.35")
    else:
        print(
            f"selected span_conf={best['span_conf']:.2f} "
            f"allTEDS={best['all_teds_struct']:.4f} "
            f"spanP={best['complex_span_p']:.3f} spanR={best['complex_span_r']:.3f}"
        )
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
