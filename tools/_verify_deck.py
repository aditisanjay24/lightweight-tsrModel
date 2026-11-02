"""Print slide order, text and table geometry of the rebuilt deck."""
import sys
from pptx import Presentation

PATH = sys.argv[1] if len(sys.argv) > 1 else (
    r"d:\Aditi\Research\samba sadashiv\TSR\Aditi_TSR_IPS_2026_v2.pptx"
)
prs = Presentation(PATH)
H = prs.slide_height / 914400

for i, s in enumerate(prs.slides, 1):
    title = s.shapes.title.text.strip() if s.shapes.title is not None else "(no title)"
    print("\n--- slide %2d  [%s]  %s" % (i, s.slide_layout.name, title))
    for sh in s.shapes:
        if sh.has_table:
            t = sh.table
            bottom = (sh.top + sh.height) / 914400
            print("    TABLE %dx%d  top=%.2fin bottom=%.2fin (slide %.2fin)%s"
                  % (len(t.rows), len(t.columns), sh.top / 914400, bottom, H,
                     "  <-- OVERFLOW" if bottom > H else ""))
            for r in t.rows:
                print("      | " + " | ".join(
                    c.text.replace("\n", " ")[:34] for c in r.cells))
        elif sh.has_text_frame and sh != s.shapes.title:
            txt = sh.text_frame.text.strip()
            if not txt:
                continue
            bottom = (sh.top + sh.height) / 914400 if sh.top is not None else 0
            flag = "  <-- OVERFLOW" if bottom > H else ""
            print("    TEXT bottom=%.2fin%s" % (bottom, flag))
            for line in txt.split("\n"):
                print("      . " + line[:110])
        elif sh.shape_type is not None and not sh.has_text_frame:
            print("    SHAPE %s" % sh.shape_type)
