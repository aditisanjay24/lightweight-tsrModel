"""Measure CPU wall-clock time per page for the two-stage pipeline.

Splits detect-only time (YOLO table + cell) from full time (adds OCR + structure)
so the difference attributes cost to OCR.
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.pipeline.document_io import iter_document_pages
from src.pipeline.runner import run_pipeline_on_page

IMAGES = [
    "data/raw/invoice1.jpg",
    "data/raw/invoice2.jpg",
    "data/raw/invoice3.jpg",
    "data/raw/invoice21.jpg",
    "data/raw/invoice-2t.jpg",
]

cfg = load_config()
cfg.setdefault("inference", {})["save_debug"] = False

pages = []
for img in IMAGES:
    p = ROOT / img
    if not p.exists():
        continue
    for page in iter_document_pages(str(p)):
        pages.append((img, page))

# warmup so model-load time is excluded from reported numbers
if pages:
    run_pipeline_on_page(pages[0][1], cfg, detect_only=True)
    run_pipeline_on_page(pages[0][1], cfg)

det_times, full_times, shapes = [], [], []
for name, page in pages:
    t0 = time.perf_counter()
    d = run_pipeline_on_page(page, cfg, detect_only=True)
    t1 = time.perf_counter()
    tabs = run_pipeline_on_page(page, cfg)
    t2 = time.perf_counter()

    det = t1 - t0
    full = t2 - t1
    det_times.append(det)
    full_times.append(full)
    cells = sum(len(t.get("cells") or []) for t in tabs)
    filled = sum(
        1
        for t in tabs
        for c in (t.get("cells") or [])
        if (c.get("text") or "").strip()
    )
    h, w = page.image.shape[:2]
    shapes.append((name, w, h, len(tabs), cells, filled, det, full))
    print(
        "%-26s %4dx%-4d tables=%d cells=%-3d filled=%-3d detect=%5.2fs full=%6.2fs"
        % (Path(name).name, w, h, len(tabs), cells, filled, det, full)
    )

if det_times:
    n = len(det_times)
    print()
    print("pages=%d" % n)
    print("avg detect-only : %.2f s/page" % (sum(det_times) / n))
    print("avg full (OCR)  : %.2f s/page" % (sum(full_times) / n))
    print("avg OCR share   : %.2f s/page"
          % ((sum(full_times) - sum(det_times)) / n))
