"""Compare grid shape / OCR fill across baseline, local_repair and Gemini runs."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ["pipeline_baseline", "pipeline_local", "pipeline_gemini", "pipeline_gemini_check"]


def stats(table):
    cells = table.get("cells") or []
    rows = {c.get("row") for c in cells if c.get("row") is not None}
    cols = {c.get("col") for c in cells if c.get("col") is not None}
    filled = sum(1 for c in cells if (c.get("text") or "").strip())
    return len(rows), len(cols), len(cells), filled


for run in RUNS:
    base = ROOT / "outputs" / run
    if not base.exists():
        continue
    print("=== %s ===" % run)
    for page_dir in sorted(base.iterdir()):
        jf = page_dir / "result.json"
        if not jf.exists():
            continue
        d = json.loads(jf.read_text(encoding="utf-8"))
        for i, t in enumerate(d.get("tables") or []):
            r, c, n, f = stats(t)
            pct = (100.0 * f / n) if n else 0.0
            print(
                "  %-14s t%d  %2dx%-2d cells=%-3d filled=%-3d (%4.1f%%)  src=%s"
                % (page_dir.name, i, r, c, n, f, pct, t.get("source") or "baseline")
            )
    print()
