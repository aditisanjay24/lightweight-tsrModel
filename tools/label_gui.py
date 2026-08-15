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
  + / =          zoom in
  -              zoom out
  0              reset view (fit image)
  arrow keys     pan (w/a also move up/left)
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
VIEW_W = 1280
VIEW_H = 900
ZOOM_MIN = 0.15
ZOOM_MAX = 8.0
ZOOM_STEP = 1.25
PAN_FRAC = 0.25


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
        self._cached_img: np.ndarray | None = None
        self.boxes: list[tuple[int, int, int, int]] = []
        self.drawing = False
        self.start = (0, 0)
        self.preview_end: tuple[int, int] | None = None
        self.win = f"label_gui_{mode}"
        self.scale = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        # Last render mapping: display (ox,oy,dw,dh) <-> image crop (cw,ch)
        self._ox = 0
        self._oy = 0
        self._dw = VIEW_W
        self._dh = VIEW_H
        self._cw = 1.0
        self._ch = 1.0

    def _current_image(self) -> np.ndarray | None:
        if self._cached_img is not None and self._loaded_idx == self.idx:
            return self._cached_img
        img = cv2.imread(str(self.images[self.idx]))
        if img is not None:
            self._cached_img = img
        return img

    def _visible_wh(self) -> tuple[float, float]:
        img = self._current_image()
        if img is None:
            return 1.0, 1.0
        h, w = img.shape[:2]
        vis_w = min(float(w), VIEW_W / self.scale)
        vis_h = min(float(h), VIEW_H / self.scale)
        return vis_w, vis_h

    def _clamp_pan(self) -> None:
        img = self._current_image()
        if img is None:
            return
        h, w = img.shape[:2]
        vis_w, vis_h = self._visible_wh()
        self.pan_x = float(max(0.0, min(self.pan_x, max(0.0, w - vis_w))))
        self.pan_y = float(max(0.0, min(self.pan_y, max(0.0, h - vis_h))))

    def reset_view(self) -> None:
        img = self._current_image()
        if img is None:
            return
        h, w = img.shape[:2]
        self.scale = min(VIEW_W / w, VIEW_H / h)
        self.scale = max(ZOOM_MIN, min(ZOOM_MAX, self.scale))
        self.pan_x = 0.0
        self.pan_y = 0.0
        self._clamp_pan()

    def view_to_image(self, vx: int, vy: int) -> tuple[int, int]:
        img = self._current_image()
        if img is None or self._dw <= 0 or self._dh <= 0:
            return vx, vy
        h, w = img.shape[:2]
        ix = self.pan_x + (vx - self._ox) * self._cw / self._dw
        iy = self.pan_y + (vy - self._oy) * self._ch / self._dh
        return int(np.clip(ix, 0, w - 1)), int(np.clip(iy, 0, h - 1))

    def zoom_by(self, factor: float) -> None:
        vis_w, vis_h = self._visible_wh()
        cx = self.pan_x + vis_w / 2
        cy = self.pan_y + vis_h / 2
        self.scale = max(ZOOM_MIN, min(ZOOM_MAX, self.scale * factor))
        new_w, new_h = self._visible_wh()
        self.pan_x = cx - new_w / 2
        self.pan_y = cy - new_h / 2
        self._clamp_pan()

    def pan_by(self, dx: int, dy: int) -> None:
        vis_w, vis_h = self._visible_wh()
        self.pan_x += dx * vis_w * PAN_FRAC
        self.pan_y += dy * vis_h * PAN_FRAC
        self._clamp_pan()

    def _label_paths(self) -> list[Path]:
        stem = self.images[self.idx].stem
        return [
            self.source / f"{stem}.txt",
            self.out_lbl / f"{stem}.txt",
        ]

    def load_existing(self):
        self.boxes = []
        img = self._current_image()
        if img is None:
            return
        h, w = img.shape[:2]
        path = next((p for p in self._label_paths() if p.exists()), None)
        if path is None:
            return
        for line in path.read_text(encoding="utf-8").splitlines():
            b = yolo_to_xyxy(line, w, h)
            if b:
                self.boxes.append(b)

    def save(self):
        src = self.images[self.idx]
        img = self._current_image()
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
        text = "\n".join(lines) + ("\n" if lines else "")
        dst_lbl.write_text(text, encoding="utf-8")
        src_lbl = self.source / f"{src.stem}.txt"
        if src_lbl.resolve() != dst_lbl.resolve():
            src_lbl.write_text(text, encoding="utf-8")
        print(f"Saved {dst_lbl.name} ({len(lines)} boxes)")

    def render(self, preview: tuple[int, int, int, int] | None = None):
        src = self.images[self.idx]
        img = self._current_image()
        if img is None:
            return None

        vis = img.copy()
        boxes = list(self.boxes)
        if preview is not None:
            boxes.append(preview)
        thickness = max(1, int(round(2 / max(self.scale, 0.2))))
        for x1, y1, x2, y2 in boxes:
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), thickness)

        h, w = vis.shape[:2]
        self._clamp_pan()
        vis_w, vis_h = self._visible_wh()
        x1 = int(self.pan_x)
        y1 = int(self.pan_y)
        x2 = min(w, int(np.ceil(self.pan_x + vis_w)))
        y2 = min(h, int(np.ceil(self.pan_y + vis_h)))
        crop = vis[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        ch, cw = crop.shape[:2]
        disp_w = max(1, int(round(cw * self.scale)))
        disp_h = max(1, int(round(ch * self.scale)))
        disp_w = min(disp_w, VIEW_W)
        disp_h = min(disp_h, VIEW_H)
        resized = cv2.resize(crop, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((VIEW_H, VIEW_W, 3), dtype=np.uint8)
        ox = (VIEW_W - disp_w) // 2
        oy = (VIEW_H - disp_h) // 2
        canvas[oy : oy + disp_h, ox : ox + disp_w] = resized

        self._ox, self._oy = ox, oy
        self._dw, self._dh = disp_w, disp_h
        self._cw, self._ch = float(cw), float(ch)

        cv2.putText(
            canvas,
            (
                f"{self.mode} [{self.idx + 1}/{len(self.images)}] {src.name} | "
                f"boxes={len(self.boxes)} | zoom={self.scale:.2f}x"
            ),
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2,
        )
        cv2.putText(
            canvas,
            "+/- zoom  arrows/WA pan  0 fit  s save",
            (10, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (180, 180, 180),
            1,
        )
        return canvas

    def on_mouse(self, event, x, y, flags, param):
        ix, iy = self.view_to_image(x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start = (ix, iy)
            self.preview_end = (ix, iy)
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            self.preview_end = (ix, iy)
        elif event == cv2.EVENT_LBUTTONUP and self.drawing:
            self.drawing = False
            x1, y1 = self.start
            x2, y2 = ix, iy
            self.preview_end = None
            if abs(x2 - x1) > 3 and abs(y2 - y1) > 3:
                self.boxes.append((x1, y1, x2, y2))

    def _handle_key(self, key: int) -> bool:
        ch = key & 0xFF
        if ch in (ord("q"), 27):
            return True
        if ch == ord("s"):
            self.save()
        elif ch == ord("n"):
            self.idx = min(self.idx + 1, len(self.images) - 1)
        elif ch == ord("p"):
            self.idx = max(self.idx - 1, 0)
        elif ch == ord("d") and self.boxes:
            self.boxes.pop()
        elif ch == ord("c"):
            self.boxes = []
        elif ch in (ord("+"), ord("=")):
            self.zoom_by(ZOOM_STEP)
        elif ch == ord("-"):
            self.zoom_by(1 / ZOOM_STEP)
        elif ch == ord("0"):
            self.reset_view()
        elif ch == ord("w"):
            self.pan_by(0, -1)
        elif ch == ord("a"):
            self.pan_by(-1, 0)
        elif key in (2424832, 65361):
            self.pan_by(-1, 0)
        elif key in (2555904, 65363):
            self.pan_by(1, 0)
        elif key in (2490368, 65362):
            self.pan_by(0, -1)
        elif key in (2621440, 65364):
            self.pan_by(0, 1)
        return False

    def run(self):
        cv2.namedWindow(self.win, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.win, self.on_mouse)

        while True:
            if self._loaded_idx != self.idx:
                self._cached_img = None
                self.load_existing()
                self.reset_view()
                self._loaded_idx = self.idx

            preview = None
            if self.drawing and self.preview_end is not None:
                x1, y1 = self.start
                x2, y2 = self.preview_end
                preview = (x1, y1, x2, y2)

            vis = self.render(preview=preview)
            if vis is None:
                self.idx = min(self.idx + 1, len(self.images) - 1)
                continue
            cv2.imshow(self.win, vis)

            key = cv2.waitKeyEx(50)
            if key == -1:
                continue
            if self._handle_key(key):
                break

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
