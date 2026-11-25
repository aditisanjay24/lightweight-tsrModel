"""Convert the frozen PubTables-1M structure manifests to five-class YOLO labels.

Writes one label file per image next to the image's ``images`` folder (the
path Ultralytics expects), one image list per split, and the dataset YAML.

  python scripts/pubtables_to_yolo.py
  python scripts/pubtables_to_yolo.py --splits test
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml
from PIL import Image

from src.pubtables.paths import SPLITS, PubTablesPaths, label_path_for
from src.pubtables.voc import CLASS_ID, STRUCTURE_CLASSES, read_structure_xml
from src.pubtables.yolo import objects_to_yolo_lines


def convert_split(
    paths: PubTablesPaths,
    split: str,
    manifest: str | None = None,
    skip_existing_labels: bool = False,
) -> list[Path]:
    ids = paths.read_manifest(manifest or f"structure_{split}")
    image_paths: list[Path] = []
    class_counts: Counter = Counter()
    other_labels: Counter = Counter()
    missing_images = size_mismatch = skipped_boxes = reused_labels = 0

    for table_id in ids:
        image = paths.image_path(split, table_id)
        if not image.exists():
            missing_images += 1
            continue
        label = label_path_for(image)
        if skip_existing_labels and label.exists():
            image_paths.append(image)
            reused_labels += 1
            continue
        ann = read_structure_xml(paths.xml_path(split, table_id))
        with Image.open(image) as im:
            if im.size != (ann.width, ann.height):
                size_mismatch += 1
        lines, skipped = objects_to_yolo_lines(ann.objects, ann.width, ann.height)
        skipped_boxes += skipped
        for obj in ann.objects:
            if obj["label"] in CLASS_ID:
                class_counts[obj["label"]] += 1
            else:
                other_labels[obj["label"]] += 1
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("\n".join(lines) + "\n", encoding="utf-8")
        image_paths.append(image)

    print(
        f"[{split}] tables={len(ids)} labelled={len(image_paths)} "
        f"reused_labels={reused_labels} missing_images={missing_images} "
        f"size_mismatch={size_mismatch} skipped_boxes={skipped_boxes}"
    )
    for name in STRUCTURE_CLASSES:
        print(f"    {name:<28} {class_counts[name]}")
    if other_labels:
        print(f"    not converted: {dict(other_labels)}")
    if missing_images or size_mismatch:
        raise SystemExit(f"[{split}] fix missing or mismatched images before training")
    return image_paths


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    p.add_argument("--train-manifest", default=None, help="override train ID list, e.g. structure_train_12k")
    p.add_argument("--yaml-name", default="structure.yaml")
    p.add_argument(
        "--skip-existing-labels",
        action="store_true",
        help="reuse YOLO labels that already exist; only convert missing tables",
    )
    args = p.parse_args()

    paths = PubTablesPaths()
    paths.yolo_dir.mkdir(parents=True, exist_ok=True)
    listings = {}
    for split in args.splits:
        manifest = args.train_manifest if split == "train" and args.train_manifest else None
        images = convert_split(
            paths, split, manifest, skip_existing_labels=args.skip_existing_labels
        )
        listing_name = f"{manifest}.txt" if manifest else f"structure_{split}.txt"
        listing = paths.yolo_dir / listing_name
        listing.write_text("\n".join(str(i) for i in images) + "\n", encoding="utf-8")
        listings[split] = listing.name
        print(f"    list -> {listing}")

    data = {
        "path": str(paths.yolo_dir),
        "train": listings.get("train", "structure_train.txt"),
        "val": listings.get("val", "structure_val.txt"),
        "test": listings.get("test", "structure_test.txt"),
        "names": {i: name for i, name in enumerate(STRUCTURE_CLASSES)},
    }
    out = paths.yolo_dir / args.yaml_name
    out.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    print(f"dataset yaml -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
