# Evaluation protocol (frozen in Phase A)

Fixed before any model is trained. Changing any rule below after results
exist must be reported in the paper.

## Data

- Subset and splits: [dataset card](dataset_card.md).
- Model and setting selection use `structure_val.txt` only.
- `structure_test.txt` is scored once per final system. Test images are not
  viewed, tuned on, or used for error analysis before that run.
- `structure_test_smoke50.txt` is used only to debug evaluation code.

## Pipeline under test

1. Structure detector (YOLOv11m) on the cropped table image predicts the five
   PubTables classes.
2. Decoder (`src/pubtables/structure.py`), fixed settings:
   - Rows and columns are de-duplicated: a band overlapping a higher-scoring
     band by more than 0.5 of the shorter length is dropped (`band_overlap`).
   - Grid cell = intersection of one row box and one column box.
   - Column header rows: rows with at least 0.5 of their area inside a column
     header box, extended to be contiguous from the first row (`header_iob`).
   - Projected row headers first, then spanning cells, each in score order,
     absorb the grid cells with at least 0.5 of their area inside the box
     (`span_iob`). The absorbed cells are completed to a rectangle; a span is
     dropped if that rectangle touches cells already claimed.
   - Remaining grid cells become 1x1 cells.
3. Text: each word goes to the cell holding the largest share of its box,
   if that share is at least 0.5. Words are ordered by block, line, span.
4. HTML: header rows in `<thead>`, all other rows in `<tbody>`, every cell
   a `<td>` with `rowspan`/`colspan`.

The ground truth uses the same decoder on the XML boxes. The sanity check
confirms that labels, decoder, and metrics reproduce it exactly.

## Metrics

| Metric | Definition | Code |
| --- | --- | --- |
| TEDS | Tree edit distance similarity on HTML, with cell text (PubTabNet definition) | `src/eval/teds.py` |
| TEDS-struct | TEDS with cell text removed | `src/eval/teds.py` |
| GriTS-Top | Grid similarity on cell topology (relative span boxes) | `src/eval/grits.py` |
| GriTS-Con | Grid similarity on cell text (longest common subsequence) | `src/eval/grits.py` |
| GriTS-Loc | Grid similarity on cell boxes (IoU) | `src/eval/grits.py` |
| Span precision and recall | A predicted multi-slot cell is correct only if its rows and columns exactly equal a ground-truth span | `src/eval/spans.py` |

TEDS and GriTS are the mean over tables. Span precision and recall are pooled
over all spans in the group.

Every result is reported in three groups: **simple**, **complex**, **all**,
using the `complex` flag in the manifest.

## Two settings

- **Structure-only (primary).** Official cropped image and official word
  text. OCR errors cannot affect it. This is the comparison with TATR.
- **End-to-end (secondary, later).** Page image, table detector, crop,
  structure, PaddleOCR text. Reported separately; never mixed with the
  structure-only score.

## Also reported later, defined now

| Measure | Definition |
| --- | --- |
| Detection | mAP@0.5 and mAP@0.5:0.95 per class on val; test once |
| OCR | character error rate and wrong-cell rate against official words |
| Efficiency | seconds per table and per page on CPU, peak RAM, hardware stated |
| Baseline | TATR structure model on the same 1,000 test crops, same code, hardware stated |

## Phase A sanity check

`python scripts/phase_a_sanity_check.py` on the 50 smoke tables, ground-truth
boxes written to YOLO labels and read back.

Result on 2026-11-16: TEDS, TEDS-struct, GriTS-Top, GriTS-Con, and GriTS-Loc
all 1.0 for simple (22), complex (28), and all (50) tables; 135 of 135 spans
matched; no row or column count differs from the XML; no span dropped.
Removing one row lowers TEDS-struct to 0.951 and GriTS-Top to 0.978; removing
all spans lowers them to 0.841 and 0.860. Output:
`outputs/phase_a/sanity/`.
