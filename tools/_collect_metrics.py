"""Collect final-epoch YOLO metrics from runs/ for reporting."""
import csv
import glob
import json

rows = []
for f in glob.glob("runs/detect/runs/*/*/results.csv"):
    with open(f) as fh:
        r = list(csv.DictReader(fh))
    if not r:
        continue
    last = {k.strip(): v for k, v in r[-1].items()}

    def g(name):
        for k in last:
            if name in k:
                return last[k]
        return ""

    rows.append(
        {
            "run": f.replace("runs/detect/runs/", "").replace("\\", "/"),
            "epochs": len(r),
            "mAP50": g("mAP50(B)"),
            "mAP50_95": g("mAP50-95(B)"),
            "P": g("precision(B)"),
            "R": g("recall(B)"),
        }
    )

rows.sort(key=lambda x: x["run"])
for d in rows:
    def fmt(x):
        try:
            return "%.4f" % float(x)
        except Exception:
            return str(x)[:8]

    print(
        "%-50s ep=%-4d mAP50=%-8s mAP50-95=%-8s P=%-8s R=%-8s"
        % (d["run"], d["epochs"], fmt(d["mAP50"]), fmt(d["mAP50_95"]), fmt(d["P"]), fmt(d["R"]))
    )

print()
print(json.dumps(rows[-1] if rows else {}, indent=2))
