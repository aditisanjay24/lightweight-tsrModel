"""Verify YOLO annotations: normalization, alignment, overlaps, headers, empty cells."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2

from src.dataset.annotation_verify import draw_report, format_report_text, verify_image

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def resolve_dirs(dataset: str, split: str) -> tuple[Path, Path]:
    base = ROOT / "data" / f"{dataset}_detection"
    if split == "staging":
        return base / "staging" / "images", base / "staging" / "labels"
    return base / "images" / split, base / "labels" / split


def find_image_for_label(images_dir: Path, stem: str) -> Path | None:
    for ext in IMAGE_EXTS:
        p = images_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def run_single(
    image_path: Path,
    label_path: Path,
    out_dir: Path | None,
    no_empty_check: bool,
    show: bool,
) -> bool:
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"ERROR: cannot read image {image_path}")
        return False
    if not label_path.exists():
        print(f"ERROR: missing label {label_path}")
        return False

    label_text = label_path.read_text(encoding="utf-8")
    report = verify_image(
        img,
        label_text,
        str(image_path),
        str(label_path),
        check_empty=not no_empty_check,
    )
    print(format_report_text(report))
    print()

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        vis = draw_report(img, report)
        out_path = out_dir / f"{image_path.stem}_verify.jpg"
        cv2.imwrite(str(out_path), vis)
        print(f"Saved: {out_path}")

    if show:
        vis = draw_report(img, report)
        cv2.imshow("annotation verify (press key)", vis)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return report.ok


def run_batch(
    images_dir: Path,
    labels_dir: Path,
    out_dir: Path | None,
    limit: int | None,
    no_empty_check: bool,
) -> int:
    images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if limit:
        images = images[:limit]

    n_ok = 0
    n_warn = 0
    n_err = 0

    for img_path in images:
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            print(f"SKIP (no label): {img_path.name}")
            n_err += 1
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            print(f"SKIP (bad image): {img_path.name}")
            n_err += 1
            continue

        report = verify_image(
            img,
            lbl_path.read_text(encoding="utf-8"),
            str(img_path),
            str(lbl_path),
            check_empty=not no_empty_check,
        )

        status = "OK"
        if report.errors:
            status = "ERROR"
            n_err += 1
        elif report.warnings:
            status = "WARN"
            n_warn += 1
        else:
            n_ok += 1

        n_issues = len(report.errors) + len(report.warnings)
        print(f"[{status}] {img_path.name}  boxes={len([b for b in report.boxes if b.cls_id >= 0])}  issues={n_issues}")

        if out_dir is not None and n_issues > 0:
            out_dir.mkdir(parents=True, exist_ok=True)
            vis = draw_report(img, report)
            cv2.imwrite(str(out_dir / f"{img_path.stem}_verify.jpg"), vis)

    print(
        f"\nSummary: {len(images)} images — OK={n_ok}, WARN={n_warn}, ERROR={n_err}"
    )
    if out_dir:
        print(f"Visualizations (issues only): {out_dir}")
    return 0 if n_err == 0 else 1


def main():
    p = argparse.ArgumentParser(
        description="Verify YOLO annotations with optional bbox visualization.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Checks performed:
  normalization   cx,cy,w,h in range; box inside image
  overlap         IoU between boxes (duplicate / bad merge)
  merged cells    unusually wide/large vs row peers (colspan hint)
  alignment       centers off column/row grid
  headers         top row tagged (cyan)
  empty cells     low ink in crop (heuristic, magenta)

Colors: green=OK  cyan=header  orange=warn  magenta=empty?  red=error

Examples:
  python scripts\\verify_annotations.py --image data\\raw\\invoice3.jpg --label path\\to\\label.txt --out outputs\\verify
  python scripts\\verify_annotations.py --dataset cell --split train --out outputs\\verify --limit 20
  python scripts\\verify_annotations.py --dataset table --split val --out outputs\\verify
        """,
    )
    p.add_argument("--image", type=Path, help="Single image path")
    p.add_argument("--label", type=Path, help="Single label .txt (required with --image)")
    p.add_argument("--dataset", choices=["table", "cell"], help="Dataset name under data/")
    p.add_argument("--split", choices=["staging", "train", "val"], default="train")
    p.add_argument("--images-dir", type=Path, default=None)
    p.add_argument("--labels-dir", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None, help="Save visualization JPGs here")
    p.add_argument("--limit", type=int, default=None, help="Max images in batch mode")
    p.add_argument("--no-empty-check", action="store_true", help="Skip empty-cell heuristic (faster)")
    p.add_argument("--show", action="store_true", help="Open window for single-image mode")
    args = p.parse_args()

    if args.image:
        if not args.label:
            raise SystemExit("--label required with --image")
        ok = run_single(args.image, args.label, args.out, args.no_empty_check, args.show)
        raise SystemExit(0 if ok else 1)

    if args.images_dir and args.labels_dir:
        images_dir, labels_dir = args.images_dir, args.labels_dir
    elif args.dataset:
        images_dir, labels_dir = resolve_dirs(args.dataset, args.split)
    else:
        raise SystemExit("Provide --image/--label, or --dataset, or --images-dir/--labels-dir")

    if not images_dir.is_dir():
        raise SystemExit(f"Images dir not found: {images_dir}")

    raise SystemExit(
        run_batch(images_dir, labels_dir, args.out, args.limit, args.no_empty_check)
    )


if __name__ == "__main__":
    main()
