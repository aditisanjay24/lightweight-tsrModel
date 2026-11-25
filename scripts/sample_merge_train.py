"""Sample held-out official-train tables for the learned merge classifier.

The structure detector was trained on ``structure_train_12k``, so its boxes on
those images are too clean to learn merge errors from. This draws tables from
the official train split that are in none of the frozen manifests and writes
``structure_merge_train.txt`` plus a tar member list. Sampling seed 20261120.

  python scripts/sample_merge_train.py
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
from src.pubtables.voc import is_complex, read_structure_xml

SEED = 20261120
N_COMPLEX = 2000
N_SIMPLE = 1000
EXCLUDE = ("structure_train", "structure_train_12k", "structure_val", "structure_test")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--complex", type=int, default=N_COMPLEX)
    p.add_argument("--simple", type=int, default=N_SIMPLE)
    p.add_argument("--out-name", default="structure_merge_train")
    args = p.parse_args()

    paths = PubTablesPaths()
    used: set = set()
    for name in EXCLUDE:
        used |= set(paths.read_manifest(name))
    xml_dir = paths.xml_path("train", "_").parent
    candidates = sorted(p.stem for p in xml_dir.glob("*.xml") if p.stem not in used)
    rng = random.Random(args.seed)
    rng.shuffle(candidates)

    picked_complex: list[str] = []
    picked_simple: list[str] = []
    for table_id in candidates:
        if len(picked_complex) >= args.complex and len(picked_simple) >= args.simple:
            break
        if not paths.words_path(table_id).exists():
            continue
        if is_complex(read_structure_xml(paths.xml_path("train", table_id)).objects):
            if len(picked_complex) < args.complex:
                picked_complex.append(table_id)
        elif len(picked_simple) < args.simple:
            picked_simple.append(table_id)

    if len(picked_complex) < args.complex or len(picked_simple) < args.simple:
        raise SystemExit(
            f"not enough tables: complex {len(picked_complex)}/{args.complex} "
            f"simple {len(picked_simple)}/{args.simple}"
        )

    ids = sorted(picked_complex + picked_simple)
    paths.manifest_path(args.out_name).write_text("\n".join(ids) + "\n", encoding="utf-8")
    complex_set = set(picked_complex)
    with open(paths.manifests / f"{args.out_name}_flags.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "complex"], lineterminator="\n")
        writer.writeheader()
        writer.writerows({"id": i, "complex": int(i in complex_set)} for i in ids)
    members = paths.manifests / f"{args.out_name}_members.txt"
    missing = [i for i in ids if not paths.image_path("train", i).exists()]
    members.write_text("\n".join(f"{i}.jpg" for i in missing) + "\n", encoding="utf-8")
    print(
        f"picked={len(ids)} complex={len(picked_complex)} simple={len(picked_simple)} "
        f"need_extract={len(missing)}"
    )
    print(f"wrote {paths.manifest_path(args.out_name)}")
    print(f"wrote {members}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
