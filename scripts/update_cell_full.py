"""Add new invoice cell crops from to_label into cell_full/train."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main() -> None:
    p = argparse.ArgumentParser(description="Copy invoice pairs from to_label into cell_full/train")
    p.add_argument(
        "--source",
        type=Path,
        default=ROOT / "data" / "cell_detection" / "to_label",
    )
    p.add_argument(
        "--dest",
        type=Path,
        default=ROOT / "data" / "cell_full",
    )
    p.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="train",
        help="Where to place new pairs (default: train)",
    )
    p.add_argument(
        "--all",
        action="store_true",
        help="Copy all invoice* pairs not already in cell_full",
    )
    p.add_argument("stems", nargs="*", help="Specific stems, e.g. invoice9_table0")
    args = p.parse_args()

    img_out = args.dest / "images" / args.split
    lbl_out = args.dest / "labels" / args.split
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    existing = set()
    for split in ("train", "val", "test"):
        d = args.dest / "images" / split
        if d.exists():
            existing |= {p.stem for p in d.iterdir() if p.suffix.lower() in IMAGE_EXTS}
    if args.all:
        stems = sorted(
            p.stem
            for p in args.source.iterdir()
            if p.suffix.lower() in IMAGE_EXTS and "invoice" in p.stem.lower()
        )
    else:
        stems = args.stems
        if not stems:
            raise SystemExit("Provide stem names or use --all")

    copied = 0
    for stem in stems:
        if stem in existing:
            print(f"skip (exists): {stem}")
            continue
        img = next((args.source / f"{stem}{ext}") for ext in IMAGE_EXTS if (args.source / f"{stem}{ext}").exists())
        lbl = args.source / f"{stem}.txt"
        if not lbl.exists() or not lbl.read_text(encoding="utf-8").strip():
            print(f"skip (no label): {stem}")
            continue
        shutil.copy2(img, img_out / img.name)
        shutil.copy2(lbl, lbl_out / lbl.name)
        n = len([ln for ln in lbl.read_text(encoding="utf-8").splitlines() if ln.strip()])
        print(f"added: {stem} ({n} boxes) -> {args.split}")
        copied += 1

    print(f"Done: {copied} new pair(s) in {args.split}")


if __name__ == "__main__":
    main()
