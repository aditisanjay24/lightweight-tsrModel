"""
Built-in YOLO bounding-box labeler for table and cell detection.

Usage:
  python tools/label_gui.py --mode table
  python tools/label_gui.py --mode cell

Keys:
  drag mouse     draw box
  s              save labels + image to staging
  n / p          next / previous image
  d              delete last box
  c              clear all boxes
  q / ESC        quit
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def xyxy_to_yolo(x1, y1, x2, y2, w, h, cls_id: int = 0) -> str:
    x1, x2 = sorted((max(0, x1), min(w, x2)))
    y1, y2 = sorted((max(0, y1), min(h, y2)))
    if x2 <= x1 or y2 <= y1:
        return ""
    cx = ((x1 + x2) / 2) / w
    cy = ((y1 + y2) / 2) / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    return f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def yolo_to_xyxy(line: str, w: int, h: int):
    parts = line.strip().split()
    if len(parts) < 5:
        return None
    _, cx, cy, bw, bh = map(float, parts[:5])
    x1 = int((cx - bw / 2) * w)
    y1 = int((cy - bh / 2) * h)
    x2 = int((cx + bw / 2) * w)
    y2 = int((cy + bh / 2) * h)
    return x1, y1, x2, y2


class LabelGUI:
    def __init__(self, mode: str, source: Path, out_img: Path, out_lbl: Path):
        self.mode = mode
        self.source = source
        self.out_img = out_img
        self.out_lbl = out_lbl
        self.out_img.mkdir(parents=True, exist_ok=True)
        self.out_lbl.mkdir(parents=True, exist_ok=True)

        self.images = list_images(source)
        if not self.images:
            raise SystemExit(f"No images in {source}")

        self.idx = 0
        self._loaded_idx = -1
        self.boxes: list[tuple[int, int, int, int]] = []
        self.drawing = False
        self.start = (0, 0)
        self.win = f"label_gui_{mode}"

    def load_existing(self, path: Path):
        self.boxes = []
        if not path.exists():
            return
        img = cv2.imread(str(self.images[self.idx]))
        if img is None:
            return
        h, w = img.shape[:2]
        for line in path.read_text(encoding="utf-8").splitlines():
            b = yolo_to_xyxy(line, w, h)
            if b:
                self.boxes.append(b)

    def save(self):
        src = self.images[self.idx]
        img = cv2.imread(str(src))
        if img is None:
            return
        h, w = img.shape[:2]
        dst_img = self.out_img / src.name
        dst_lbl = self.out_lbl / f"{src.stem}.txt"

        if src.resolve() != dst_img.resolve():
            shutil.copy2(src, dst_img)
        lines = []
        for box in self.boxes:
            line = xyxy_to_yolo(*box, w, h, cls_id=0)
            if line:
                lines.append(line)
        dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        print(f"Saved {dst_lbl.name} ({len(lines)} boxes)")

    def render(self):
        src = self.images[self.idx]
        img = cv2.imread(str(src))
        if img is None:
            return None
        vis = img.copy()
        for x1, y1, x2, y2 in self.boxes:
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            vis,
            f"{self.mode} [{self.idx+1}/{len(self.images)}] {src.name} | boxes={len(self.boxes)}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2,
        )
        return vis

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            vis = self.render()
            if vis is not None:
                cv2.rectangle(vis, self.start, (x, y), (255, 0, 0), 1)
                cv2.imshow(self.win, vis)
        elif event == cv2.EVENT_LBUTTONUP and self.drawing:
            self.drawing = False
            x1, y1 = self.start
            x2, y2 = x, y
            if abs(x2 - x1) > 3 and abs(y2 - y1) > 3:
                self.boxes.append((x1, y1, x2, y2))

    def run(self):
        cv2.namedWindow(self.win)
        cv2.setMouseCallback(self.win, self.on_mouse)

        while True:
            if self._loaded_idx != self.idx:
                lbl_path = self.out_lbl / f"{self.images[self.idx].stem}.txt"
                self.load_existing(lbl_path)
                self._loaded_idx = self.idx
            vis = self.render()
            if vis is None:
                self.idx = min(self.idx + 1, len(self.images) - 1)
                continue
            cv2.imshow(self.win, vis)
            key = cv2.waitKey(50) & 0xFF

            if key in (ord("q"), 27):
                break
            elif key == ord("s"):
                self.save()
            elif key == ord("n"):
                self.idx = min(self.idx + 1, len(self.images) - 1)
            elif key == ord("p"):
                self.idx = max(self.idx - 1, 0)
            elif key == ord("d") and self.boxes:
                self.boxes.pop()
            elif key == ord("c"):
                self.boxes = []

        cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["table", "cell"], required=True)
    p.add_argument("--source", type=Path, default=None)
    args = p.parse_args()

    if args.mode == "table":
        source = args.source or ROOT / "data" / "raw"
        out_img = ROOT / "data" / "table_detection" / "staging" / "images"
        out_lbl = ROOT / "data" / "table_detection" / "staging" / "labels"
    else:
        #source = args.source or ROOT / "data" / "cell_detection" / "staging" / "images"
        source = args.source or ROOT / "data" / "cell_detection" / "to_label"
        out_img = ROOT / "data" / "cell_detection" / "staging" / "images"
        out_lbl = ROOT / "data" / "cell_detection" / "staging" / "labels"

    (ROOT / "data" / f"{args.mode}_detection" / "classes.txt").write_text(
        f"{args.mode}\n", encoding="utf-8"
    )

    gui = LabelGUI(args.mode, source, out_img, out_lbl)
    gui.run()


if __name__ == "__main__":
    main()

