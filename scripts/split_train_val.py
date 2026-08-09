"""Split staging images/labels into train/val (80/20)."""
import argparse
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def split_dataset(dataset: str, val_ratio: float = 0.2, seed: int = 42):
    base = ROOT / "data" / f"{dataset}_detection"
    staging_img = base / "staging" / "images"
    staging_lbl = base / "staging" / "labels"

    images = sorted(p for p in staging_img.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        raise SystemExit(f"No images in {staging_img}")

    random.seed(seed)
    random.shuffle(images)
    n_val = max(1, int(len(images) * val_ratio))
    val_set = set(images[:n_val])

    for split, subset in [("train", images[n_val:]), ("val", images[:n_val])]:
        (base / "images" / split).mkdir(parents=True, exist_ok=True)
        (base / "labels" / split).mkdir(parents=True, exist_ok=True)
        for img in subset:
            lbl = staging_lbl / f"{img.stem}.txt"
            shutil.copy2(img, base / "images" / split / img.name)
            if lbl.exists():
                shutil.copy2(lbl, base / "labels" / split / lbl.name)
            else:
                (base / "labels" / split / f"{img.stem}.txt").write_text("", encoding="utf-8")

    print(f"Split {len(images)} images -> train={len(images)-n_val}, val={n_val}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["table", "cell"], required=True)
    p.add_argument("--val-ratio", type=float, default=0.2)
    args = p.parse_args()
    split_dataset(args.dataset, args.val_ratio)


if __name__ == "__main__":
    main()
