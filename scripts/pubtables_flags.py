"""Write the simple/complex flag for every table in the frozen manifests.

A table is complex when it has at least one spanning cell or projected row
header. Only the flag files are written; manifest IDs are never changed.

  python scripts/pubtables_flags.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pubtables.paths import SPLITS, PubTablesPaths
from src.pubtables.voc import has_label, is_complex, read_structure_xml


def main() -> int:
    paths = PubTablesPaths()
    for split in SPLITS:
        ids = paths.read_manifest(f"structure_{split}")
        rows = []
        for table_id in ids:
            objects = read_structure_xml(paths.xml_path(split, table_id)).objects
            rows.append(
                {
                    "id": table_id,
                    "complex": int(is_complex(objects)),
                    "has_spanning_cell": int(has_label(objects, "table spanning cell")),
                    "has_projected_row_header": int(has_label(objects, "table projected row header")),
                }
            )
        out = paths.flags_path(split)
        with open(out, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        n_complex = sum(r["complex"] for r in rows)
        print(f"{split}: {len(rows)} tables, complex={n_complex}, simple={len(rows) - n_complex} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
