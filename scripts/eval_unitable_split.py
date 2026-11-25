"""Score published UniTable-Large structure on a frozen PubTables split.

Structure-only: UniTable HTML tokens, official word files, our TEDS / GriTS /
span code. UniTable's own cell-content head is not used. Test is refused
unless you pass --allow-test.

  python scripts/eval_unitable_split.py --split val
  python scripts/eval_unitable_split.py --split test --allow-test
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.eval.report import decode_with_words, group_summary, score_structures
from src.eval.teds import TEDS
from src.pubtables.paths import PubTablesPaths
from src.pubtables.voc import read_structure_xml
from src.pubtables.structure import structure_to_html
from src.unitable_eval.backend import DEFAULT_UNITABLE_ROOT, UniTableStructureRecognizer
from src.unitable_eval.parse import tokens_to_html


def git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def main() -> int:
    cfg = load_config()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--split", choices=("train", "val", "test"), default="val")
    p.add_argument("--manifest", default=None, help="defaults to structure_<split>")
    p.add_argument("--unitable-root", type=Path, default=DEFAULT_UNITABLE_ROOT)
    p.add_argument("--device", default=cfg["inference"]["device"])
    p.add_argument("--max-decode-len", type=int, default=512)
    p.add_argument("--allow-test", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    if args.split == "test" and not args.allow_test:
        raise SystemExit("refusing to score the frozen test set; pass --allow-test only for the Phase C paper run")

    manifest = args.manifest or f"structure_{args.split}"
    paths = PubTablesPaths(cfg)
    ids = paths.read_manifest(manifest)
    flags = paths.read_flags(args.split)
    out_dir = args.out or (ROOT / "outputs" / "phase_c" / f"unitable_{manifest}")
    out_dir.mkdir(parents=True, exist_ok=True)

    recognizer = UniTableStructureRecognizer(
        root=args.unitable_root, device=args.device, max_decode_len=args.max_decode_len
    )
    teds_full, teds_struct = TEDS(), TEDS(structure_only=True)
    per_table = []
    started = time.time()

    for n, table_id in enumerate(ids, 1):
        image_path = paths.image_path(args.split, table_id)
        ann = read_structure_xml(paths.xml_path(args.split, table_id))
        words = json.loads(paths.words_path(table_id).read_text(encoding="utf-8"))
        true = decode_with_words(ann.objects, words)
        image = Image.open(image_path).convert("RGB")
        pred = recognizer.recognize(image, words)
        metrics = score_structures(pred, true, teds_full, teds_struct)
        html_tokens = pred.get("html_tokens") or []
        if html_tokens:
            # TEDS-struct from the raw HTML token string, not the cell parser.
            metrics["teds_struct"] = teds_struct.evaluate(
                tokens_to_html(html_tokens),
                structure_to_html(true, with_text=False),
            )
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
                "n_html_tokens": len(pred.get("html_tokens") or []),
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
        "system": "unitable-large-structure",
        "unitable_root": str(args.unitable_root),
        "weights": "unitable_large_structure.pt",
        "device": str(args.device),
        "max_decode_len": args.max_decode_len,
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
