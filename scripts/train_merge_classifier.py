"""Train the neighbor-merge logistic model and freeze a val threshold.

Maximizes complex span F1 on dumped structure_val boxes subject to not
hurting all TEDS-struct by more than ``--teds-budget`` vs the hard-span
baseline. Writes ``models/merge_logit.joblib``. Does not score test.

  python scripts/train_merge_classifier.py ^
    --pairs outputs/phase_b/merge/merge_train_pairs.npz ^
    --val-dump outputs/phase_b/merge/val_boxes_12k.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

from src.config import load_config
from src.eval.report import decode_with_words, group_summary, score_structures
from src.eval.teds import TEDS
from src.pubtables.learned_merge import FEATURE_NAMES, MergeModel
from src.pubtables.paths import PubTablesPaths
from src.pubtables.predict import filter_objects
from src.pubtables.structure import pred_decode_kwargs
from src.pubtables.voc import read_structure_xml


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
    return group_summary(per_table)


def main() -> int:
    cfg = load_config()
    sd = cfg["structure_detector"]
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--val-dump", type=Path, required=True)
    p.add_argument("--out", type=Path, default=ROOT / "models" / "merge_logit.joblib")
    p.add_argument("--conf", type=float, default=sd["conf"])
    p.add_argument("--span-conf", type=float, default=sd["span_conf"])
    p.add_argument("--teds-budget", type=float, default=0.01)
    p.add_argument(
        "--baseline-teds",
        type=float,
        default=None,
        help="skip re-scoring hard-span baseline; use this all TEDS-struct floor anchor",
    )
    p.add_argument("--seed", type=int, default=20261120)
    args = p.parse_args()

    blob = np.load(args.pairs, allow_pickle=True)
    X = blob["X"]
    y = blob["y"].astype(int)
    names = tuple(blob["feature_names"].tolist())
    if names != FEATURE_NAMES:
        raise SystemExit(f"feature mismatch in {args.pairs}")

    X_train, X_hold, y_train, y_hold = train_test_split(
        X, y, test_size=0.1, random_state=args.seed, stratify=y
    )
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2000,
                    solver="lbfgs",
                    random_state=args.seed,
                ),
            ),
        ]
    )
    pipe.fit(X_train, y_train)
    hold_pred = pipe.predict(X_hold)
    print(classification_report(y_hold, hold_pred, digits=3))

    paths = PubTablesPaths(cfg)
    ids = paths.read_manifest("structure_val")
    flags = paths.read_flags("val")
    dumps = load_dump(args.val_dump)
    base_kw = pred_decode_kwargs(cfg)
    base_kw["learned_merge"] = False
    base_kw.pop("learned_merge_weights", None)
    # Do not let config threshold overwrite the sweep value.
    base_kw.pop("learned_merge_threshold", None)
    if args.baseline_teds is not None:
        baseline = {
            "all": {"teds_struct": float(args.baseline_teds)},
            "complex": {"span_precision": 0.7874, "span_recall": 0.6957, "teds_struct": 0.9426},
            "simple": {},
        }
        print(f"using cached baseline all TEDS-struct={args.baseline_teds:.4f}")
    else:
        print("scoring hard-span baseline on val…")
        baseline = score_val(
            paths=paths,
            ids=ids,
            flags=flags,
            dumps=dumps,
            conf=args.conf,
            span_conf=args.span_conf,
            decode_kw=base_kw,
        )
        print(
            f"baseline all TEDS-struct={baseline['all']['teds_struct']:.4f} "
            f"complex spanP={baseline['complex']['span_precision']:.3f} "
            f"spanR={baseline['complex']['span_recall']:.3f}"
        )

    model = MergeModel(pipeline=pipe, threshold=0.5)
    thresholds = [0.75, 0.85, 0.90, 0.95]
    modes = ("add", "hybrid")
    best = None
    floor = baseline["all"]["teds_struct"] - args.teds_budget
    for mode in modes:
        for thr in thresholds:
            model.threshold = thr
            kw = dict(base_kw)
            kw["learned_merge"] = True
            kw["learned_merge_model"] = model
            kw["learned_merge_weights"] = None
            kw["learned_merge_mode"] = mode
            # Critical: do not pass learned_merge_threshold here; it would
            # overwrite model.threshold inside decode_structure.
            grouped = score_val(
                paths=paths,
                ids=ids,
                flags=flags,
                dumps=dumps,
                conf=args.conf,
                span_conf=args.span_conf,
                decode_kw=kw,
            )
            c = grouped["complex"]
            span_f1 = 0.0
            if c["span_precision"] + c["span_recall"] > 0:
                span_f1 = 2 * c["span_precision"] * c["span_recall"] / (
                    c["span_precision"] + c["span_recall"]
                )
            ok = grouped["all"]["teds_struct"] >= floor
            print(
                f"mode={mode} thr={thr:.2f} allTEDS={grouped['all']['teds_struct']:.4f} "
                f"cTEDS={c['teds_struct']:.4f} spanP={c['span_precision']:.3f} "
                f"spanR={c['span_recall']:.3f} F1={span_f1:.3f} ok={ok}"
            )
            if not ok:
                continue
            # Prefer higher F1, then recall, then precision.
            key = (span_f1, c["span_recall"], c["span_precision"], -abs(thr - 0.5))
            if best is None or key > best[0]:
                best = (key, mode, thr, grouped)

    if best is None:
        raise SystemExit("no threshold kept all TEDS-struct within budget; refusing to freeze")

    mode, thr, grouped = best[1], best[2], best[3]
    model.threshold = thr
    model.save(args.out)
    meta = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "git": git_head(),
        "pairs": str(args.pairs),
        "val_dump": str(args.val_dump),
        "out": str(args.out),
        "mode": mode,
        "threshold": thr,
        "teds_budget": args.teds_budget,
        "baseline": baseline,
        "selected": grouped,
        "coef": {
            name: float(w)
            for name, w in zip(FEATURE_NAMES, pipe.named_steps["clf"].coef_[0])
        },
    }
    meta_path = args.out.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"froze mode={mode} thr={thr:.2f} -> {args.out}")
    print(
        f"selected all TEDS-struct={grouped['all']['teds_struct']:.4f} "
        f"complex spanP={grouped['complex']['span_precision']:.3f} "
        f"spanR={grouped['complex']['span_recall']:.3f}"
    )
    print(f"wrote {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
