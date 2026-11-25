"""Grow the train set without editing the frozen 4k / val / test lists.

Default: ``structure_train_12k.txt`` = original 4,000 IDs plus 8,000 new
official-train tables (5,600 complex + 2,400 simple). Sampling seed 20261118.

Grow 12k -> 20k without rewriting 12k:

  python scripts/expand_structure_train.py --base-manifest structure_train_12k --out-name structure_train_20k --seed 20261121
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pubtables.paths import PubTablesPaths
from src.pubtables.voc import has_label, is_complex, read_structure_xml

SEED = 20261118
N_EXTRA_COMPLEX = 5600
N_EXTRA_SIMPLE = 2400


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--extra-complex", type=int, default=N_EXTRA_COMPLEX)
    p.add_argument("--extra-simple", type=int, default=N_EXTRA_SIMPLE)
    p.add_argument(
        "--base-manifest",
        default="structure_train",
        help="existing train IDs to keep; extra tables are sampled outside this set",
    )
    p.add_argument("--out-name", default="structure_train_12k")
    args = p.parse_args()

    paths = PubTablesPaths()
    base = set(paths.read_manifest(args.base_manifest))
    blocked = set(base)
    for name in ("structure_val", "structure_test"):
        blocked.update(paths.read_manifest(name))
    xml_dir = paths.xml_path("train", "_").parent
    candidates = [p.stem for p in xml_dir.glob("*.xml") if p.stem not in blocked]
    rng = random.Random(args.seed)
    rng.shuffle(candidates)

    extra_complex: list[str] = []
    extra_simple: list[str] = []
    scanned = 0
    for table_id in candidates:
        if len(extra_complex) >= args.extra_complex and len(extra_simple) >= args.extra_simple:
            break
        scanned += 1
        objects = read_structure_xml(paths.xml_path("train", table_id)).objects
        # Prefer real spanning cells for the "complex" extra bucket; skip PRH-only.
        has_span = has_label(objects, "table spanning cell")
        if has_span:
            if len(extra_complex) < args.extra_complex:
                extra_complex.append(table_id)
        elif not is_complex(objects) and len(extra_simple) < args.extra_simple:
            extra_simple.append(table_id)
        if scanned % 2000 == 0:
            print(
                f"scanned={scanned} extra_complex={len(extra_complex)} "
                f"extra_simple={len(extra_simple)}"
            )

    if len(extra_complex) < args.extra_complex or len(extra_simple) < args.extra_simple:
        raise SystemExit(
            f"not enough tables: complex {len(extra_complex)}/{args.extra_complex} "
            f"simple {len(extra_simple)}/{args.extra_simple}"
        )

    extra = extra_complex + extra_simple
    extra.sort()
    combined = sorted(base | set(extra))
    out_txt = paths.manifest_path(args.out_name)
    out_txt.write_text("\n".join(combined) + "\n", encoding="utf-8")

    source = f"extra_{args.seed}"
    extra_rows = [
        {"id": table_id, "complex": 1, "source": source}
        for table_id in extra_complex
    ] + [
        {"id": table_id, "complex": 0, "source": source}
        for table_id in extra_simple
    ]
    extra_rows.sort(key=lambda r: r["id"])
    flags_path = paths.manifests / f"{args.out_name}_extra_flags.csv"
    with open(flags_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "complex", "source"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(extra_rows)

    members = paths.manifests / f"{args.out_name}_extra_members.txt"
    members.write_text("\n".join(f"{i}.jpg" for i in extra) + "\n", encoding="utf-8")

    print(
        f"base={len(base)} extra={len(extra)} "
        f"(complex={len(extra_complex)} simple={len(extra_simple)}) "
        f"combined={len(combined)} scanned={scanned}"
    )
    print(f"wrote {out_txt}")
    print(f"wrote {flags_path}")
    print(f"wrote {members}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
