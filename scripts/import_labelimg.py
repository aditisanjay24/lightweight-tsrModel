"""Import LabelImg YOLO export into project staging folders."""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source-images", type=Path, required=True)
    p.add_argument("--source-labels", type=Path, required=True)
    p.add_argument("--target", choices=["table", "cell"], required=True)
    args = p.parse_args()

    base = ROOT / "data" / f"{args.target}_detection" / "staging"
    out_img = base / "images"
    out_lbl = base / "labels"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    n = 0
    for img in sorted(args.source_images.iterdir()):
        if img.suffix.lower() not in IMAGE_EXTS:
            continue
        lbl = args.source_labels / f"{img.stem}.txt"
        shutil.copy2(img, out_img / img.name)
        if lbl.exists():
            shutil.copy2(lbl, out_lbl / lbl.name)
        else:
            (out_lbl / f"{img.stem}.txt").write_text("", encoding="utf-8")
        n += 1

    (base.parent / "classes.txt").write_text(f"{args.target}\n", encoding="utf-8")
    print(f"Imported {n} images to {out_img}")


if __name__ == "__main__":
    main()
