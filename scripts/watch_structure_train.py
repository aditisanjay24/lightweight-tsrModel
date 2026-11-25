"""Restart a structure-detector run if Windows stalls an epoch save.

Watches ``results.csv`` / ``last.pt``. If neither is updated for
``--stall-minutes`` while training should still be going, kills only the
train process and resumes from last.pt with workers=0.

  python scripts/watch_structure_train.py --name yolo11m_pubtables_12k --data data/pubtables/yolo/structure_12k.yaml --copy-to models/structure_12k.pt
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config

MARKER = "scripts/train_structure_detector.py"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%S")


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _epoch(csv_path: Path) -> int:
    if not csv_path.exists():
        return 0
    try:
        with csv_path.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            return 0
        return int(float(rows[-1]["epoch"]))
    except (OSError, KeyError, ValueError):
        return 0


def _train_pids(name: str) -> list[int]:
    out = []
    try:
        import psutil  # type: ignore
    except ImportError:
        psutil = None
    if psutil is not None:
        for proc in psutil.process_iter(["pid", "cmdline"]):
            cmd = " ".join(proc.info.get("cmdline") or [])
            if MARKER in cmd.replace("\\", "/") and name in cmd and "watch_structure_train" not in cmd:
                out.append(proc.info["pid"])
        return out
    # Windows fallback: wmic-style via PowerShell
    ps = (
        "Get-CimInstance Win32_Process | "
        "Where-Object { $_.CommandLine -like '*train_structure_detector.py*' "
        f"-and $_.CommandLine -like '*{name}*' "
        "-and $_.CommandLine -notlike '*watch_structure_train*' } | "
        "Select-Object -ExpandProperty ProcessId"
    )
    raw = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    for line in raw.stdout.splitlines():
        line = line.strip()
        if line.isdigit():
            out.append(int(line))
    return out


def _kill(pids: list[int]) -> None:
    for pid in pids:
        try:
            os.kill(pid, 9)
        except OSError:
            pass
    time.sleep(4)


def _start_train(args: argparse.Namespace, resume: bool) -> subprocess.Popen:
    cmd = [
        sys.executable,
        "-u",
        str(ROOT / "scripts" / "train_structure_detector.py"),
        "--name",
        args.name,
        "--data",
        str(args.data),
        "--copy-to",
        str(args.copy_to),
        "--workers",
        "0",
        "--epochs",
        str(args.epochs),
        "--batch",
        str(args.batch),
    ]
    if resume:
        cmd.append("--resume")
    else:
        if args.weights:
            cmd.extend(["--weights", str(args.weights)])
        if args.lr0 is not None:
            cmd.extend(["--lr0", str(args.lr0)])
        if args.cls is not None:
            cmd.extend(["--cls", str(args.cls)])
        if getattr(args, "imgsz", None) is not None:
            cmd.extend(["--imgsz", str(args.imgsz)])
    if getattr(args, "patience", None) is not None:
        cmd.extend(["--patience", str(args.patience)])
    log_path = ROOT / "outputs" / "phase_b" / f"{args.name}_watch_train.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "a", encoding="utf-8")
    print(f"[{_now()}] start", " ".join(cmd), f"log={log_path}", flush=True)
    return subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        stdout=log,
        stderr=log,
        stdin=subprocess.DEVNULL,
    )


def main() -> int:
    cfg = load_config()
    tr = cfg["training"]["structure"]
    sd = cfg["structure_detector"]
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--name", default="yolo11m_pubtables_12k")
    p.add_argument("--data", type=Path, default=ROOT / "data" / "pubtables" / "yolo" / "structure_12k.yaml")
    p.add_argument("--copy-to", type=Path, default=ROOT / "models" / "structure_12k.pt")
    p.add_argument("--stall-minutes", type=float, default=50)
    p.add_argument("--poll-seconds", type=float, default=60)
    p.add_argument("--epochs", type=int, default=int(tr["epochs"]))
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--weights", type=Path, default=None, help="start weights if last.pt is missing")
    p.add_argument("--lr0", type=float, default=None)
    p.add_argument("--cls", type=float, default=None)
    p.add_argument("--batch", type=int, default=int(tr["batch"]))
    p.add_argument("--imgsz", type=int, default=int(sd["imgsz"]))
    args = p.parse_args()

    last_ckpt = ROOT / "runs" / "detect" / tr["project"] / args.name / "weights" / "last.pt"
    csv_path = last_ckpt.parent.parent / "results.csv"
    train_log = ROOT / "outputs" / "phase_b" / f"{args.name}_watch_train.log"
    stall = args.stall_minutes * 60
    baseline = max(_mtime(csv_path), _mtime(last_ckpt), _mtime(train_log))
    last_beat = time.time()
    print(
        f"[{_now()}] watching {csv_path} stall={args.stall_minutes}m workers=0 on resume",
        flush=True,
    )
    if not last_ckpt.exists() and not _train_pids(args.name):
        print(f"[{_now()}] no last.pt; starting first run", flush=True)
        _start_train(args, resume=False)
        last_beat = time.time()
        time.sleep(max(args.poll_seconds, 90))

    while True:
        epoch = _epoch(csv_path)
        if epoch >= args.epochs:
            print(f"[{_now()}] done epoch={epoch}/{args.epochs}", flush=True)
            return 0
        pids = _train_pids(args.name)
        if not pids and train_log.exists():
            try:
                tail = train_log.read_text(encoding="utf-8", errors="ignore")[-4000:]
            except OSError:
                tail = ""
            if "Training stopped early" in tail:
                print(f"[{_now()}] done early-stop epoch={epoch}/{args.epochs}", flush=True)
                return 0
            if epoch > 0 and last_ckpt.exists() and last_ckpt.stat().st_size < 80_000_000:
                print(
                    f"[{_now()}] done stripped last.pt epoch={epoch}/{args.epochs}",
                    flush=True,
                )
                return 0
        newest = max(_mtime(csv_path), _mtime(last_ckpt), _mtime(train_log))
        if newest > baseline:
            baseline = newest
            last_beat = time.time()
        age = time.time() - last_beat
        print(
            f"[{_now()}] epoch={epoch}/{args.epochs} quiet={age/60:.1f}m pids={pids}",
            flush=True,
        )
        dead = not pids and epoch < args.epochs and last_ckpt.exists()
        hung = bool(pids) and age >= stall
        if not dead and not hung:
            time.sleep(args.poll_seconds)
            continue
        if not last_ckpt.exists():
            print(f"[{_now()}] missing {last_ckpt}; wait", flush=True)
            time.sleep(args.poll_seconds)
            continue
        print(f"[{_now()}] stall or missing process; resume from last.pt", flush=True)
        if pids:
            _kill(pids)
            leftover = _train_pids(args.name)
            if leftover:
                _kill(leftover)
        child = _start_train(args, resume=True)
        last_beat = time.time()
        # give Ultralytics time to open the csv before we judge a stall
        time.sleep(max(args.poll_seconds, 90))
        if child.poll() not in (None, 0) and _epoch(csv_path) < args.epochs:
            print(f"[{_now()}] train exited {child.returncode}; will retry", flush=True)
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
