"""Heuristic checks and visualization for YOLO table/cell annotations."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.dataset.yolo_geom import parse_yolo_line, yolo_to_xyxy
from src.detection.nms import iou

# BGR colors for OpenCV
COLOR_OK = (80, 200, 80)
COLOR_HEADER = (255, 200, 0)
COLOR_WARN = (0, 180, 255)
COLOR_ERROR = (60, 60, 255)
COLOR_EMPTY = (200, 120, 255)


@dataclass
class AnnotatedBox:
    line_no: int
    cls_id: int
    cx: float
    cy: float
    w: float
    h: float
    x1: int
    y1: int
    x2: int
    y2: int
    issues: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)

    @property
    def xyxy(self) -> List[int]:
        return [self.x1, self.y1, self.x2, self.y2]

    @property
    def area(self) -> int:
        return max(0, self.x2 - self.x1) * max(0, self.y2 - self.y1)


@dataclass
class VerifyReport:
    image_path: str
    label_path: str
    image_size: Tuple[int, int]
    boxes: List[AnnotatedBox]
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    info: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors and not any(b.issues for b in self.boxes if _is_error_tag(b))


def _is_error_tag(box: AnnotatedBox) -> bool:
    error_keys = {"normalization", "overlap_severe", "duplicate"}
    return any(t in error_keys for t in box.tags) or any(
        k in i for i in box.issues for k in ("out of range", "invalid size", "outside image")
    )


def load_boxes(label_text: str, img_w: int, img_h: int) -> List[AnnotatedBox]:
    boxes: List[AnnotatedBox] = []
    for ln, line in enumerate(label_text.splitlines(), 1):
        if not line.strip():
            continue
        parsed = parse_yolo_line(line)
        if parsed is None:
            boxes.append(
                AnnotatedBox(ln, -1, 0, 0, 0, 0, 0, 0, 0, 0, issues=[f"line {ln}: bad YOLO format"])
            )
            continue
        cls_id, cx, cy, w, h = parsed
        x1, y1, x2, y2 = yolo_to_xyxy(cx, cy, w, h, img_w, img_h)
        boxes.append(
            AnnotatedBox(
                line_no=ln,
                cls_id=cls_id,
                cx=cx,
                cy=cy,
                w=w,
                h=h,
                x1=int(x1),
                y1=int(y1),
                x2=int(x2),
                y2=int(y2),
            )
        )
    return boxes


def _cluster_centers(values: Sequence[float], gap: float) -> List[float]:
    if not values:
        return []
    sorted_vals = sorted(values)
    clusters: List[List[float]] = [[sorted_vals[0]]]
    for v in sorted_vals[1:]:
        if v - clusters[-1][-1] <= gap:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    return [float(np.median(c)) for c in clusters]


def _nearest_cluster_dist(value: float, centers: Sequence[float]) -> float:
    if not centers:
        return 0.0
    return min(abs(value - c) for c in centers)


def check_normalization(box: AnnotatedBox, img_w: int, img_h: int, eps: float = 1e-4) -> None:
    if box.w <= 0 or box.h <= 0:
        box.issues.append(f"line {box.line_no}: invalid size w={box.w:.4f} h={box.h:.4f}")
        box.tags.append("normalization")
        return

    if not (0 - eps <= box.cx <= 1 + eps and 0 - eps <= box.cy <= 1 + eps):
        box.issues.append(f"line {box.line_no}: center out of range ({box.cx:.4f}, {box.cy:.4f})")
        box.tags.append("normalization")

    if box.w > 1 + eps or box.h > 1 + eps:
        box.issues.append(f"line {box.line_no}: width/height > 1 (w={box.w:.4f}, h={box.h:.4f})")
        box.tags.append("normalization")

    if box.x1 < -1 or box.y1 < -1 or box.x2 > img_w + 1 or box.y2 > img_h + 1:
        box.issues.append(f"line {box.line_no}: box extends outside image")
        box.tags.append("normalization")


def check_overlaps(boxes: List[AnnotatedBox], iou_warn: float = 0.15, iou_error: float = 0.45) -> None:
    for i, a in enumerate(boxes):
        if a.cls_id < 0:
            continue
        for b in boxes[i + 1 :]:
            if b.cls_id < 0:
                continue
            ov = iou(a.xyxy, b.xyxy)
            if ov >= iou_error:
                msg = f"lines {a.line_no}/{b.line_no}: severe overlap IoU={ov:.2f} (possible merged/duplicate)"
                a.issues.append(msg)
                b.issues.append(msg)
                a.tags.append("overlap_severe")
                b.tags.append("overlap_severe")
            elif ov >= iou_warn:
                msg = f"lines {a.line_no}/{b.line_no}: overlap IoU={ov:.2f}"
                if "overlap" not in a.tags:
                    a.tags.append("overlap")
                if "overlap" not in b.tags:
                    b.tags.append("overlap")
                if msg not in a.issues:
                    a.issues.append(msg)


def check_merged_cells(boxes: List[AnnotatedBox], span_ratio: float = 1.8) -> None:
    """Flag boxes much wider/taller than row/column peers (possible colspan/rowspan)."""
    valid = [b for b in boxes if b.cls_id >= 0 and b.area > 0]
    if len(valid) < 3:
        return

    areas = [b.area for b in valid]
    median_area = float(np.median(areas))
    widths = [b.x2 - b.x1 for b in valid]
    heights = [b.y2 - b.y1 for b in valid]
    med_w = float(np.median(widths)) or 1.0
    med_h = float(np.median(heights)) or 1.0

    row_centers = _cluster_centers([b.cy for b in valid], gap=0.04)
    for b in valid:
        row_peers = [p for p in valid if _nearest_cluster_dist(p.cy, row_centers) < 0.02 and abs(p.cy - b.cy) < 0.04]
        if len(row_peers) >= 2:
            peer_ws = [p.x2 - p.x1 for p in row_peers]
            if (b.x2 - b.x1) > span_ratio * float(np.median(peer_ws)):
                b.tags.append("merged_candidate")
                b.issues.append(
                    f"line {b.line_no}: width >> row median (possible colspan / merged cell)"
                )

        if b.area > span_ratio * median_area and (b.x2 - b.x1) > 1.5 * med_w:
            if "merged_candidate" not in b.tags:
                b.tags.append("merged_candidate")
                b.issues.append(f"line {b.line_no}: large area vs median (possible merged cell)")


def check_alignment(boxes: List[AnnotatedBox], img_w: int, img_h: int, tol_frac: float = 0.025) -> None:
    valid = [b for b in boxes if b.cls_id >= 0]
    if len(valid) < 4:
        return

    col_centers = _cluster_centers([b.cx for b in valid], gap=0.035)
    row_centers = _cluster_centers([b.cy for b in valid], gap=0.035)
    if len(col_centers) < 2 and len(row_centers) < 2:
        return

    tol_x = tol_frac * img_w
    tol_y = tol_frac * img_h

    for b in valid:
        cx_px = b.cx * img_w
        cy_px = b.cy * img_h
        col_px = [_nearest_cluster_dist(b.cx, col_centers) * img_w]
        row_px = [_nearest_cluster_dist(b.cy, row_centers) * img_h]
        mis_x = col_px[0] > tol_x if col_centers else False
        mis_y = row_px[0] > tol_y if row_centers else False
        if mis_x or mis_y:
            b.tags.append("misaligned")
            parts = []
            if mis_x:
                parts.append(f"dx={col_px[0]:.0f}px")
            if mis_y:
                parts.append(f"dy={row_px[0]:.0f}px")
            b.issues.append(f"line {b.line_no}: grid misalignment ({', '.join(parts)})")


def check_headers(boxes: List[AnnotatedBox]) -> None:
    valid = [b for b in boxes if b.cls_id >= 0]
    if not valid:
        return

    row_centers = _cluster_centers([b.cy for b in valid], gap=0.04)
    if not row_centers:
        return

    top_row = row_centers[0]
    header_boxes = [b for b in valid if abs(b.cy - top_row) < 0.035]
    if not header_boxes:
        return

    data_boxes = [b for b in valid if b not in header_boxes]
    if not data_boxes:
        for b in header_boxes:
            b.tags.append("header")
        return

    med_header_h = float(np.median([b.h for b in header_boxes]))
    med_data_h = float(np.median([b.h for b in data_boxes]))
    for b in header_boxes:
        b.tags.append("header")
        if med_data_h > 0 and med_header_h < 0.7 * med_data_h:
            b.issues.append(f"line {b.line_no}: header row (shorter boxes than data rows)")


def check_empty_cells(
    image: np.ndarray,
    boxes: List[AnnotatedBox],
    std_thresh: float = 12.0,
    mean_thresh: float = 210.0,
    ink_ratio_thresh: float = 0.025,
) -> None:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    ih, iw = gray.shape[:2]

    for b in boxes:
        if b.cls_id < 0:
            continue
        x1, y1 = max(0, b.x1), max(0, b.y1)
        x2, y2 = min(iw, b.x2), min(ih, b.y2)
        if x2 - x1 < 3 or y2 - y1 < 3:
            continue
        patch = gray[y1:y2, x1:x2]
        if patch.size == 0:
            continue

        mean_val = float(np.mean(patch))
        std_val = float(np.std(patch))
        _, binary = cv2.threshold(patch, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        ink_ratio = float(np.count_nonzero(binary)) / patch.size

        if (std_val < std_thresh and mean_val > mean_thresh) or ink_ratio < ink_ratio_thresh:
            b.tags.append("empty_candidate")
            b.issues.append(
                f"line {b.line_no}: possibly empty cell (std={std_val:.1f}, ink={ink_ratio:.3f})"
            )


def box_color(box: AnnotatedBox) -> Tuple[int, int, int]:
    if "normalization" in box.tags or "overlap_severe" in box.tags:
        return COLOR_ERROR
    if "empty_candidate" in box.tags:
        return COLOR_EMPTY
    if "merged_candidate" in box.tags or "overlap" in box.tags or "misaligned" in box.tags:
        return COLOR_WARN
    if "header" in box.tags:
        return COLOR_HEADER
    return COLOR_OK


def draw_report(image: np.ndarray, report: VerifyReport, show_labels: bool = True) -> np.ndarray:
    vis = image.copy()
    ih, iw = vis.shape[:2]

    for i, box in enumerate(report.boxes):
        if box.cls_id < 0:
            continue
        color = box_color(box)
        cv2.rectangle(vis, (box.x1, box.y1), (box.x2, box.y2), color, 2)
        if show_labels:
            tag = box.tags[0] if box.tags else "ok"
            cv2.putText(
                vis,
                f"{i}:{tag}",
                (box.x1 + 2, max(box.y1 + 14, 14)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                color,
                1,
                cv2.LINE_AA,
            )

    # Legend
    y0 = max(20, ih - 75)
    for i, (text, color) in enumerate(
        [("OK", COLOR_OK), ("header", COLOR_HEADER), ("warn", COLOR_WARN), ("empty?", COLOR_EMPTY), ("error", COLOR_ERROR)]
    ):
        cv2.putText(vis, text, (8, y0 + i * 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    return vis


def verify_image(
    image: np.ndarray,
    label_text: str,
    image_path: str = "",
    label_path: str = "",
    check_empty: bool = True,
) -> VerifyReport:
    ih, iw = image.shape[:2]
    boxes = load_boxes(label_text, iw, ih)
    report = VerifyReport(
        image_path=image_path,
        label_path=label_path,
        image_size=(iw, ih),
        boxes=boxes,
    )

    for box in boxes:
        if box.cls_id >= 0:
            check_normalization(box, iw, ih)

    check_overlaps(boxes)
    check_merged_cells(boxes)
    check_alignment(boxes, iw, ih)
    check_headers(boxes)
    if check_empty:
        check_empty_cells(image, boxes)

    for box in boxes:
        if box.cls_id < 0:
            report.errors.extend(box.issues)
        elif any(t in box.tags for t in ("normalization", "overlap_severe")):
            report.errors.extend(box.issues)
        elif box.issues:
            report.warnings.extend(box.issues)

    header_count = sum(1 for b in boxes if "header" in b.tags)
    if header_count:
        report.info.append(f"{header_count} box(es) in top header row")

    empty_count = sum(1 for b in boxes if "empty_candidate" in b.tags)
    if empty_count:
        report.info.append(f"{empty_count} possibly empty cell(s) (heuristic)")

    merge_count = sum(1 for b in boxes if "merged_candidate" in b.tags)
    if merge_count:
        report.info.append(f"{merge_count} possible merged-cell box(es)")

    return report


def format_report_text(report: VerifyReport) -> str:
    lines = [
        f"Image: {report.image_path or '(array)'}",
        f"Label: {report.label_path or '(text)'}",
        f"Size:  {report.image_size[0]}x{report.image_size[1]}  boxes: {len([b for b in report.boxes if b.cls_id >= 0])}",
    ]
    if report.info:
        lines.append("Info:")
        lines.extend(f"  - {m}" for m in report.info)
    if report.warnings:
        lines.append(f"Warnings ({len(report.warnings)}):")
        for w in report.warnings[:30]:
            lines.append(f"  ! {w}")
        if len(report.warnings) > 30:
            lines.append(f"  ... +{len(report.warnings) - 30} more")
    if report.errors:
        lines.append(f"Errors ({len(report.errors)}):")
        lines.extend(f"  X {e}" for e in report.errors)
    if not report.errors and not report.warnings:
        lines.append("No issues detected.")
    return "\n".join(lines)
