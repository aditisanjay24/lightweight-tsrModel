"""Match shipped models/*.pt to the training run that produced them."""
import glob
import hashlib
import os

def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

shipped = {p: md5(p) for p in glob.glob("models/*.pt")}
run_w = {}
for p in glob.glob("runs/detect/runs/*/*/weights/*.pt"):
    run_w[p.replace("\\", "/")] = md5(p)

for sp, sh in shipped.items():
    matches = [r for r, h in run_w.items() if h == sh]
    print("%-28s %s  <- %s" % (sp, sh[:10], matches if matches else "NO MATCH"))

print("\n--- run weight inventory ---")
for r in sorted(run_w):
    print("%-70s %5.1f MB" % (r, os.path.getsize(r) / 1e6))
