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
    p.add_argument("--data", type=Path, default=None, help="Ultralytics dataset yaml")
    p.add_argument(
        "--copy-to",
        type=Path,
        default=None,
        help="where to copy best.pt; default config paths.structure_weights",
    )
    p.add_argument("--workers", type=int, default=int(tr.get("workers", 0)))
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="start from these weights instead of yolo11m.pt (fine-tune; ignored with --resume)",
    )
    p.add_argument("--lr0", type=float, default=None, help="initial LR; default Ultralytics 0.01")
    p.add_argument("--cls", type=float, default=None, help="classification loss gain")
    p.add_argument("--patience", type=int, default=None)
    args = p.parse_args()

    from ultralytics import YOLO

    data_yaml = args.data or (ROOT / cfg["pubtables"]["yolo_dir"] / "structure.yaml")
    if not data_yaml.exists():
        raise SystemExit(f"missing {data_yaml}; run scripts/pubtables_to_yolo.py")

    last_ckpt = ROOT / tr["project"] / args.name / "weights" / "last.pt"
    nested_last = ROOT / "runs" / "detect" / tr["project"] / args.name / "weights" / "last.pt"
    if args.resume:
        ckpt = nested_last if nested_last.exists() else last_ckpt
        if not ckpt.exists():
            raise SystemExit(f"--resume set but missing {ckpt}")
        model = YOLO(str(ckpt))
    elif args.weights:
        if not args.weights.exists():
            raise SystemExit(f"missing --weights {args.weights}")
        model = YOLO(str(args.weights))
    else:
        model = YOLO(sd["model"])
    train_kw = dict(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience if args.patience is not None else tr.get("patience", 10),
        project=tr["project"],
        name=args.name,
        exist_ok=True,
        device=args.device,
        workers=args.workers,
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
        plots=False,
        resume=args.resume,
    )
    if args.lr0 is not None:
        train_kw["lr0"] = args.lr0
    if args.cls is not None:
        train_kw["cls"] = args.cls
    # Resume must not re-apply argparse defaults (imgsz 640, lr0 0.01, cls 0.5).
    # Those overrides restart the run and drop a 768 fine-tune back to 640.
    if args.resume:
        resume_kw = {"resume": True}
        if args.patience is not None:
            resume_kw["patience"] = args.patience
        results = model.train(**resume_kw)
    else:
        results = model.train(**train_kw)

    save_dir = Path(results.save_dir)
    best = save_dir / "weights" / "best.pt"
    dest = args.copy_to or (ROOT / cfg["paths"]["structure_weights"])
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
        "model": str(args.weights or sd["model"]),
        "lr0": args.lr0,
        "cls": args.cls,
        "names": list(getattr(results, "names", {}).values()) if getattr(results, "names", None) else None,
    }
    (save_dir / "phase_b_run.json").write_text(json.dumps(stamp, indent=2), encoding="utf-8")
    print(json.dumps(stamp, indent=2))
    print(f"val-selected weights -> {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
