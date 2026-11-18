"""Train YOLOv11m on the frozen PubTables-1M structure subset.

Uses ``structure_train.txt`` / ``structure_val.txt`` only. The test list is
in the YAML for later scoring and is never used to pick a run.

  python scripts/train_structure_detector.py
  python scripts/train_structure_detector.py --epochs 30 --batch 2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config


def git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    cfg = load_config()
    sd = cfg["structure_detector"]
    tr = cfg["training"]["structure"]

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--epochs", type=int, default=tr["epochs"])
    p.add_argument("--batch", type=int, default=tr["batch"])
    p.add_argument("--imgsz", type=int, default=sd["imgsz"])
    p.add_argument("--device", default=cfg["inference"]["device"])
    p.add_argument("--name", default=tr["name"])
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    from ultralytics import YOLO

    data_yaml = ROOT / cfg["pubtables"]["yolo_dir"] / "structure.yaml"
    if not data_yaml.exists():
        raise SystemExit(f"missing {data_yaml}; run scripts/pubtables_to_yolo.py")

    last_ckpt = ROOT / tr["project"] / args.name / "weights" / "last.pt"
    nested_last = ROOT / "runs" / "detect" / tr["project"] / args.name / "weights" / "last.pt"
    if args.resume:
        ckpt = nested_last if nested_last.exists() else last_ckpt
        if not ckpt.exists():
            raise SystemExit(f"--resume set but missing {ckpt}")
        model = YOLO(str(ckpt))
    else:
        model = YOLO(sd["model"])
    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=tr.get("patience", 10),
        project=tr["project"],
        name=args.name,
        exist_ok=True,
        device=args.device,
        workers=tr.get("workers", 2),
        amp=True,
        mosaic=0.1,
        mixup=0.0,
        copy_paste=0.0,
        degrees=0.0,
        shear=0.0,
        perspective=0.0,
        fliplr=0.0,
        flipud=0.0,
        scale=0.2,
        translate=0.05,
        close_mosaic=5,
        plots=not args.resume,
        resume=args.resume,
    )

    save_dir = Path(results.save_dir)
    best = save_dir / "weights" / "best.pt"
    dest = ROOT / cfg["paths"]["structure_weights"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if best.exists():
        shutil.copy2(best, dest)

    stamp = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "git": git_head(),
        "data_yaml": str(data_yaml),
        "save_dir": str(save_dir),
        "best_pt": str(best),
        "copied_to": str(dest) if dest.exists() else None,
        "best_md5": md5(best) if best.exists() else None,
        "epochs": args.epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "device": str(args.device),
        "model": sd["model"],
        "names": list(getattr(results, "names", {}).values()) if getattr(results, "names", None) else None,
    }
    (save_dir / "phase_b_run.json").write_text(json.dumps(stamp, indent=2), encoding="utf-8")
    print(json.dumps(stamp, indent=2))
    print(f"val-selected weights -> {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
