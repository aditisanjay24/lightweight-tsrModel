"""Train an add-only merge head on missed free-slot pairs (recall push).

Keeps the frozen hard-span decoder. Does not veto. Sweeps add thresholds on
structure_val dumps. Prefers higher complex span recall if all TEDS-struct
stays within ``--teds-budget`` and complex span precision stays within
``--precision-budget`` of the hard-span baseline.

Also tries stacking with the frozen hybrid veto model when
``--veto-weights`` is set (mode=stack).

Does not score test.

  python scripts/train_merge_add.py ^
    --pairs outputs/phase_b/merge/merge_train_missed_pairs.npz ^
    --val-dump outputs/phase_b/merge/val_boxes_12k.jsonl ^
    --veto-weights models/merge_logit.joblib --veto-threshold 0.90
"""
from __future__ import annotations

import argparse
import json
import sys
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


def span_f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r > 0 else 0.0


def main() -> int:
    cfg = load_config()
    sd = cfg["structure_detector"]
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--val-dump", type=Path, required=True)
    p.add_argument("--out", type=Path, default=ROOT / "models" / "merge_add_logit.joblib")
    p.add_argument("--conf", type=float, default=sd["conf"])
    p.add_argument("--span-conf", type=float, default=sd["span_conf"])
    p.add_argument("--teds-budget", type=float, default=0.01)
    p.add_argument("--precision-budget", type=float, default=0.02)
    p.add_argument("--baseline-teds", type=float, default=0.9583)
    p.add_argument("--baseline-span-p", type=float, default=0.7874)
    p.add_argument("--baseline-span-r", type=float, default=0.6957)
    p.add_argument("--veto-weights", type=Path, default=None)
    p.add_argument("--veto-threshold", type=float, default=0.90)
    p.add_argument("--seed", type=int, default=20261120)
    args = p.parse_args()

    blob = np.load(args.pairs, allow_pickle=True)
    X = blob["X"]
    y = blob["y"].astype(int)
    names = tuple(blob["feature_names"].tolist())
    if names != FEATURE_NAMES:
        raise SystemExit(f"feature mismatch in {args.pairs}")
    if len(np.unique(y)) < 2:
        raise SystemExit("need both merge and non-merge labels in pairs")

    X_train, X_hold, y_train, y_hold = train_test_split(
        X, y, test_size=0.1, random_state=args.seed, stratify=y
    )
    # Missed merges are ~1% of free pairs; downsample negatives so the head
    # actually learns to fire, then keep a balanced logistic.
    rng = np.random.RandomState(args.seed)
    pos = np.where(y_train == 1)[0]
    neg = np.where(y_train == 0)[0]
    neg_keep = rng.choice(neg, size=min(len(neg), 5 * len(pos)), replace=False)
    keep = np.concatenate([pos, neg_keep])
    rng.shuffle(keep)
    X_fit, y_fit = X_train[keep], y_train[keep]
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=4000,
                    solver="lbfgs",
                    random_state=args.seed,
                ),
            ),
        ]
    )
    pipe.fit(X_fit, y_fit)
    print(
        f"fit_pairs={len(y_fit)} merge={int(y_fit.sum())} "
        f"neg={len(y_fit) - int(y_fit.sum())} (5:1 downsample)"
    )
    print(classification_report(y_hold, pipe.predict(X_hold), digits=3))
    print(f"pairs={len(y)} merge={int(y.sum())} rate={float(y.mean()):.4f}")

    paths = PubTablesPaths(cfg)
    ids = paths.read_manifest("structure_val")
    flags = paths.read_flags("val")
    dumps = load_dump(args.val_dump)

    base_kw = pred_decode_kwargs(cfg)
    base_kw["learned_merge"] = False
    for k in (
        "learned_merge_weights",
        "learned_merge_threshold",
        "learned_merge_add_weights",
        "learned_merge_add_threshold",
    ):
        base_kw.pop(k, None)

    floor_teds = args.baseline_teds - args.teds_budget
    floor_p = args.baseline_span_p - args.precision_budget
    print(
        f"anchors TEDS={args.baseline_teds:.4f} spanP={args.baseline_span_p:.3f} "
        f"spanR={args.baseline_span_r:.3f} | floors TEDS>={floor_teds:.4f} P>={floor_p:.3f}"
    )

    add_model = MergeModel(pipeline=pipe, threshold=0.5)
    veto_model = None
    if args.veto_weights and args.veto_weights.exists():
        veto_model = MergeModel.load(args.veto_weights)
        veto_model.threshold = float(args.veto_threshold)

    thresholds = [0.25, 0.35, 0.45, 0.55, 0.65, 0.75]
    trials = [("add", None)]
    if veto_model is not None:
        trials.append(("stack", veto_model))

    best = None
    for mode, veto in trials:
        for thr in thresholds:
            add_model.threshold = thr
            kw = dict(base_kw)
            kw["learned_merge"] = True
            kw["learned_merge_mode"] = mode
            kw["learned_merge_add_model"] = add_model
            if veto is not None:
                kw["learned_merge_model"] = veto
            else:
                # add mode still needs a primary model object for the use_learned gate
                kw["learned_merge_model"] = add_model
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
            f1 = span_f1(c["span_precision"], c["span_recall"])
            ok = (
                grouped["all"]["teds_struct"] >= floor_teds
                and c["span_precision"] >= floor_p
            )
            recall_gain = c["span_recall"] - args.baseline_span_r
            print(
                f"mode={mode} thr={thr:.2f} allTEDS={grouped['all']['teds_struct']:.4f} "
                f"cTEDS={c['teds_struct']:.4f} spanP={c['span_precision']:.3f} "
                f"spanR={c['span_recall']:.3f} dR={recall_gain:+.3f} F1={f1:.3f} ok={ok}"
            )
            if not ok:
                continue
            # Prefer recall gain, then F1, then precision.
            key = (c["span_recall"], f1, c["span_precision"], -abs(thr - 0.5))
            if best is None or key > best[0]:
                best = (key, mode, thr, grouped)

    if best is None:
        raise SystemExit(
            "no add threshold kept TEDS/precision budgets; refusing to freeze"
        )

    mode, thr, grouped = best[1], best[2], best[3]
    add_model.threshold = thr
    add_model.save(args.out)
    meta = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "git": git_head(),
        "pairs": str(args.pairs),
        "val_dump": str(args.val_dump),
        "out": str(args.out),
        "mode": mode,
        "threshold": thr,
        "veto_weights": str(args.veto_weights) if args.veto_weights else None,
        "veto_threshold": args.veto_threshold if veto_model else None,
        "teds_budget": args.teds_budget,
        "precision_budget": args.precision_budget,
        "baseline": {
            "all_teds_struct": args.baseline_teds,
            "complex_span_precision": args.baseline_span_p,
            "complex_span_recall": args.baseline_span_r,
        },
        "selected": grouped,
        "coef": {
            name: float(w)
            for name, w in zip(FEATURE_NAMES, pipe.named_steps["clf"].coef_[0])
        },
    }
    meta_path = args.out.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"froze mode={mode} add_thr={thr:.2f} -> {args.out}")
    print(
        f"selected all TEDS-struct={grouped['all']['teds_struct']:.4f} "
        f"complex spanP={grouped['complex']['span_precision']:.3f} "
        f"spanR={grouped['complex']['span_recall']:.3f}"
    )
    print(f"wrote {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
