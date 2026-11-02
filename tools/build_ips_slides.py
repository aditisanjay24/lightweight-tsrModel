"""Add the missing method/results/analysis slides to the IPS 2026 deck.

Reads the original deck, appends new slides built from measured project data,
reorders them into the narrative, and writes a new file. The original is left
untouched.

Measured inputs used here come from:
  tools/_collect_metrics.py   (final-epoch YOLO metrics in runs/)
  tools/_benchmark_cpu.py     (CPU wall-clock, 5 invoice pages, 4-core CPU)
  tools/_compare_outputs.py   (grid shape + OCR fill across pipeline variants)
"""
from copy import deepcopy
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

SRC = Path(r"d:\Aditi\Research\samba sadashiv\TSR\Aditi_TSR_IPS_2026.pptx")
DST = SRC.with_name("Aditi_TSR_IPS_2026_v2.pptx")

LAYOUT_TITLE_BODY = 2
LAYOUT_TITLE_ONLY = 4

ACCENT = RGBColor(0x1F, 0x3B, 0x73)
HEADER_BG = RGBColor(0x1F, 0x3B, 0x73)
HEADER_FG = RGBColor(0xFF, 0xFF, 0xFF)


def set_title(slide, text):
    """Set a bold title at a size that keeps it on one line (titles wrap into
    the body otherwise, because this template's title box is one line tall)."""
    slide.shapes.title.text = text
    for p in slide.shapes.title.text_frame.paragraphs:
        for r in p.runs:
            r.font.bold = True
            r.font.size = Pt(26)


def bullet_slide(prs, title, bullets):
    """bullets: list of (level, text)."""
    slide = prs.slides.add_slide(prs.slide_layouts[LAYOUT_TITLE_BODY])
    set_title(slide, title)
    body = None
    for ph in slide.placeholders:
        if ph.placeholder_format.idx != 0:
            body = ph
            break
    tf = body.text_frame
    tf.clear()
    tf.word_wrap = True
    for i, (lvl, text) in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = text
        p.level = lvl
        for r in p.runs:
            r.font.size = Pt(15 if lvl == 0 else 13)
            if lvl == 0 and text.endswith(":"):
                r.font.bold = True
    return slide


def table_slide(prs, title, headers, rows, note=None, col_widths=None,
                font_pt=10.5, top=1.25):
    slide = prs.slides.add_slide(prs.slide_layouts[LAYOUT_TITLE_ONLY])
    set_title(slide, title)

    n_rows = len(rows) + 1
    n_cols = len(headers)
    height = Inches(min(0.32 * n_rows + 0.1, 3.5))
    shape = slide.shapes.add_table(
        n_rows, n_cols, Inches(0.42), Inches(top), Inches(9.15), height
    )
    tbl = shape.table

    if col_widths:
        total = sum(col_widths)
        for i, w in enumerate(col_widths):
            tbl.columns[i].width = Inches(9.15 * w / total)

    for c, text in enumerate(headers):
        cell = tbl.cell(0, c)
        cell.text = text
        cell.fill.solid()
        cell.fill.fore_color.rgb = HEADER_BG
        for p in cell.text_frame.paragraphs:
            for r in p.runs:
                r.font.size = Pt(font_pt)
                r.font.bold = True
                r.font.color.rgb = HEADER_FG

    for r_i, row in enumerate(rows, start=1):
        for c_i, text in enumerate(row):
            cell = tbl.cell(r_i, c_i)
            cell.text = str(text)
            for p in cell.text_frame.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(font_pt)

    if note:
        box = slide.shapes.add_textbox(
            Inches(0.42), Inches(top) + height + Inches(0.1),
            Inches(9.15), Inches(0.9)
        )
        tf = box.text_frame
        tf.word_wrap = True
        for i, line in enumerate(note):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = line
            for r in p.runs:
                r.font.size = Pt(11)
                r.font.color.rgb = ACCENT
                r.font.bold = i == 0
    return slide


def move_slides(prs, order):
    """Reorder slides; `order` holds 0-based indices of the current deck."""
    sldIdLst = prs.slides._sldIdLst
    ids = list(sldIdLst)
    for sid in ids:
        sldIdLst.remove(sid)
    for i in order:
        sldIdLst.append(ids[i])


def main():
    prs = Presentation(str(SRC))
    n_original = len(prs.slides)

    # ---------------- new slide 1: proposed method ----------------
    bullet_slide(
        prs,
        "Proposed Two-Stage Pipeline",
        [
            (0, "Stage 1 - Table detection: YOLO11n on the full page (imgsz 640) returns table regions"),
            (0, "Stage 2 - Cell detection: YOLO11n on each table crop (imgsz 768) returns cell boxes"),
            (0, "Structure assignment (geometric, no learned decoder):"),
            (1, "Row / column clustering from box geometry, span inference, empty-cell recovery"),
            (0, "Text extraction: PaddleOCR per cell with adaptive padding and inset"),
            (0, "Export: JSON + HTML carrying row, col, rowspan, colspan"),
            (0, "Design rationale:"),
            (1, "CPU-only, every stage inspectable, failures localised to one stage"),
            (1, "Detector weights are 5.4 MB per stage - deployable without GPU"),
        ],
    )

    # ---------------- new slide 2: dataset and training ----------------
    table_slide(
        prs,
        "Dataset and Training Setup",
        ["Dataset", "Purpose", "Train", "Val", "Source"],
        [
            ["table_detection", "Table localisation", "1,080", "341",
             "ICDAR cTDaR, PubTables, Roboflow, in-house"],
            ["cell_detection", "General cell boxes", "1,920", "586",
             "Mixed public + in-house (content-tight + full-grid)"],
            ["cell_full", "Invoice ruled-grid finetune", "29", "2",
             "In-house invoice crops"],
        ],
        note=[
            "Backbone: YOLO11n for both stages (5.4 MB weights each).",
            "Annotation pipeline converts VOC XML, ICDAR XML and Roboflow exports into a single YOLO format.",
        ],
        col_widths=[1.5, 1.8, 0.7, 0.6, 3.6],
    )

    # ---------------- new slide 3: detector accuracy ----------------
    table_slide(
        prs,
        "Results: Detection Accuracy",
        ["Stage", "Weights", "Epochs", "mAP@50", "mAP@50-95", "Precision", "Recall"],
        [
            ["Table detection", "table_best.pt", "10", "0.808", "0.679", "0.864", "0.775"],
            ["Cell detection (general)", "cell_best.pt", "20", "0.740", "0.455", "0.855", "0.732"],
            ["Cell detection (invoice grid)", "cell_full_n.pt", "56", "0.995", "0.771", "0.999", "1.000"],
        ],
        note=[
            "Measured on each model's own validation split (final training epoch).",
            "The invoice-grid model is domain-specific and validated on a small set, so it is indicative rather than a generalisation claim.",
        ],
        col_widths=[2.3, 1.5, 0.8, 0.9, 1.1, 1.0, 0.9],
    )

    # ---------------- new slide 4: efficiency ----------------
    table_slide(
        prs,
        "Results: Efficiency on CPU (No GPU)",
        ["Stage", "Mean time per page", "Share of runtime"],
        [
            ["Table + cell detection (two-stage YOLO)", "2.09 s", "8 %"],
            ["OCR + structure assignment", "25.26 s", "92 %"],
            ["Full pipeline, end to end", "27.35 s", "100 %"],
        ],
        note=[
            "Setup: 4-core Intel CPU, no GPU; mean over 5 invoice pages, models pre-loaded.",
            "Key finding: detection is not the bottleneck - text recognition dominates and is the next optimisation target.",
        ],
        col_widths=[4.2, 2.5, 2.4],
    )

    # ---------------- new slide 5: structure quality ----------------
    table_slide(
        prs,
        "Results: Structure Quality",
        ["Document", "YOLO + PaddleOCR", "+ Rule-based repair", "+ VLM hybrid"],
        [
            ["invoice1 (main table)", "9 x 8, 47 % cells filled", "7 x 8, 98 % filled", "-"],
            ["invoice2 (main table)", "8 x 8, 26 % filled", "8 x 8, 73 % filled", "-"],
            ["invoice21 (main table)", "7 x 11, 20 % filled", "2 x 11, 82 % filled", "6 x 11 logical rows"],
        ],
        note=[
            "Rule-based repair recovers most missing cell text without any cloud service.",
            "Remaining gap is logical row grouping on multi-panel layouts, where the VLM still produces the cleanest structure.",
        ],
        col_widths=[2.2, 2.4, 2.3, 2.3],
    )

    # ---------------- new slide 6: error analysis ----------------
    bullet_slide(
        prs,
        "Error Analysis: Delivery Challan",
        [
            (0, "Detection threshold bug (fixed):"),
            (1, "Correct table was detected at confidence 0.74 but covered 57 % of the page"),
            (1, "A 55 % area cap discarded it, leaving only a 5-cell fragment; cap raised to 75 %"),
            (0, "Remaining structural errors:"),
            (1, "Header panel and line-item grid fall inside one region, so rows are over-segmented"),
            (1, "Mixed labelling conventions (text-tight vs full-cell boxes) inflate the inferred grid"),
            (1, "Multi-line description cells break alignment with single-line numeric cells"),
            (0, "Interpretation: the limiting factor is grid assignment, not table localisation"),
        ],
    )

    # ---------------- new slide 7: contributions ----------------
    bullet_slide(
        prs,
        "Contributions to Date",
        [
            (0, "Comparative evaluation of TATR, TableNet, UniTable and TFLOP under a common setting"),
            (0, "A lightweight two-stage detection pipeline that runs entirely on CPU (2.09 s/page detection)"),
            (0, "An annotation conversion toolkit unifying VOC, ICDAR cTDaR and Roboflow exports into one YOLO schema"),
            (0, "A rule-based structure repair stage (header matching, row merge, missing row/column padding) that is dataset-agnostic"),
            (0, "A vision-language fallback used as an accuracy ceiling and optional repair, not as a core dependency"),
            (0, "One published review article and one comparative study under review"),
        ],
    )

    # ---------------- new slide 8: next steps ----------------
    table_slide(
        prs,
        "Next Steps: Optimisation Plan",
        ["Horizon", "Action", "Expected gain"],
        [
            ["0 - 2 months", "Use full-grid cell weights for ruled tables; grow invoice training set from 29 to 150+ crops; clean orphan labels and retrain base then finetune",
             "Fewer spurious rows and columns"],
            ["1 - 3 months", "Enable span inference, tune row/column gap thresholds, merge multi-line description rows",
             "Correct logical row count"],
            ["2 - 4 months", "Reduce OCR cost (92 % of runtime) via whole-table OCR, quantised or ONNX models, and skipping empty cells",
             "Target under 10 s per page"],
            ["Ongoing", "Report TEDS and GriTS on ICDAR and PubTables subsets against TATR and TFLOP",
             "Quantitative positioning of the thesis"],
        ],
        note=[
            "Objective alignment: analyse (done), optimise (in progress), evaluate with standard TSR metrics (next).",
        ],
        col_widths=[1.3, 5.3, 2.3],
        font_pt=9.5,
    )

    # ---------------- reorder into the narrative ----------------
    # original indices 0..16, new slides appended as 17..24 in creation order
    method, dataset, acc, eff, struct, err, contrib, nxt = range(
        n_original, n_original + 8
    )
    order = [
        0, 1, 2, 3, 4,          # title, contents, overview, objectives, prior work
        5,                      # pipeline dataflow image
        method, dataset,        # NEW
        6, 7, 8, 9,             # OUTPUT section + qualitative result slides
        acc, eff, struct, err,  # NEW
        10, 11,                 # difficulties, results achieved
        contrib, nxt,           # NEW
        12, 13, 14,             # references
        15, 16,                 # publications
    ]
    assert sorted(order) == list(range(n_original + 8)), "slide order must be a permutation"
    move_slides(prs, order)

    # ---------------- refresh the contents slide ----------------
    contents = prs.slides[1]
    body = None
    for sh in contents.shapes:
        if sh.has_text_frame and sh != contents.shapes.title:
            body = sh
            break
    if body is not None:
        tf = body.text_frame
        template_p = deepcopy(tf.paragraphs[0]._p)
        tf.clear()
        items = [
            "Overview and objectives",
            "Work done previously",
            "Proposed two-stage pipeline",
            "Dataset and training setup",
            "Results: accuracy, efficiency, structure quality",
            "Error analysis and difficulties",
            "Contributions and next steps",
            "Publications",
        ]
        for i, text in enumerate(items):
            if i == 0:
                p = tf.paragraphs[0]
            else:
                tf._txBody.append(deepcopy(template_p))
                p = tf.paragraphs[-1]
            for r in list(p.runs):
                r._r.getparent().remove(r._r)
            run = p.add_run()
            run.text = text
            run.font.size = Pt(16)

    prs.save(str(DST))
    print("wrote %s" % DST)
    print("slides: %d -> %d" % (n_original, len(prs.slides)))


if __name__ == "__main__":
    main()
