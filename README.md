# Table Structure Recognition (TSR)

YOLOv11 table detection → YOLOv11 cell detection → (planned) OCR → structure decoder → GNN → HTML.

**Project path:** `D:\ML\table-structure-recognition`

## Prerequisites

- **Python 3.10** (recommended on Windows)
- **8 GB RAM, CPU** — use `yolo11n`, `imgsz: 640`, `batch: 1–2`
- Weights in `models/table_best.pt` and `models/cell_best.pt` after training

```powershell
cd D:\ML\table-structure-recognition
python -m venv .venv
.\.venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt
pip install paddlepaddle
```

## Quick workflow

### 1. Label tables (full pages)

```powershell
python tools\label_gui.py --mode table
# or LabelImg (YOLO format, class: table) + import_labelimg.py
python scripts\split_train_val.py --dataset table
python scripts\train_table_detector.py
copy runs\detect\runs\table\yolo11m_borderless-6\weights\best.pt models\table_best.pt
```

### 2. Label cells (cropped tables)

```powershell
python scripts\prepare_cell_crops.py
python tools\label_gui.py --mode cell --source data\cell_detection\to_label
python scripts\split_train_val.py --dataset cell
python scripts\train_cell_detector.py
copy runs\detect\runs\cell\yolo11m_cells_borderless\weights\best.pt models\cell_best.pt
```

### 3. Run inference

```powershell
python -m src.pipeline.detection_stage --image data\raw\invoice2.jpg --json-out outputs\result.json
```

Options: `--max-tables 2`, `--table-conf 0.01`, `--cell-conf 0.05`

Debug overlays: `outputs/debug/`

## Import Roboflow datasets

Download a Roboflow export as **YOLOv8/v11 PyTorch TXT** and unzip into:

- `data/roboflow/table-cell-detection/` — full pages with `cell` + `table`
- `data/roboflow/table-extraction-pdf/` — full pages with **class 1 = table**, **class 2 = cells**

### Table Cell Detection

```powershell
python scripts\import_roboflow.py --dataset-name table-cell-detection --splits train,valid
```

### Table Extraction PDF (use dedicated importer)

Crops each **class-1** table on the page and transforms **class-2** cells into crop coordinates. Multi-table pages (e.g. two tables on one page) produce one crop per table with all cells inside that table.

```powershell
python scripts\import_roboflow_pdf.py --dataset-name table-extraction-pdf --splits train,valid

# Draw cell boxes on crops for visual QA
python scripts\import_roboflow_pdf.py --dataset-name table-extraction-pdf --visualize outputs\debug\pdf_import

python scripts\validate_yolo_labels.py --dataset cell --split staging
python scripts\split_train_val.py --dataset table
python scripts\split_train_val.py --dataset cell
```


| Class index | `data.yaml` name | Imported as              |
| ----------- | ---------------- | ------------------------ |
| **1**       | `bordered`       | Table crop (one per box) |
| **2**       | `borderless`     | Cell → class `0` on crop |
| 0           | `cell`           | Cell (rarely used)       |


Files with class 1 only (tableBordersOnly) are skipped for cell training.

**Note:** Train the **table** model on Table Cell Detection + your invoice labels. PDF dataset is mainly for **cell** training.

## Label format

YOLO `.txt` per image: `class_id x_center y_center width height` (normalized 0–1).

- **Table dataset:** class `0` = table (one or more boxes per page)
- **Cell dataset:** class `0` = cell (one box per logical cell on cropped table)

### Verify annotations

Check normalization, grid alignment, overlaps, headers, and possibly empty cells; save bbox overlays:

```powershell
python scripts\verify_annotations.py --image path\to\image.jpg --label path\to\label.txt --out outputs\verify

python scripts\verify_annotations.py --dataset cell --split train --out outputs\verify --limit 50
```

Colors: green=OK, cyan=header row, orange=overlap/misalign/merge hint, magenta=empty?, red=normalization error.

## Config (`config.yaml`)


| Key                    | Default | Purpose                               |
| ---------------------- | ------- | ------------------------------------- |
| `inference.max_tables` | 2       | Max tables per page (ITEMS + SUMMARY) |
| `table_detector.conf`  | 0.01    | Table confidence threshold            |
| `cell_detector.conf`   | 0.05    | Cell confidence threshold             |
| `inference.device`     | cpu     | Use `cpu` on machines without CUDA    |


Low-confidence fallback runs automatically when nothing passes the threshold (weak/small models).

## Troubleshooting


| Problem                               | Fix                                                                             |
| ------------------------------------- | ------------------------------------------------------------------------------- |
| Output `[]`                           | Lower `table_detector.conf`; ensure `models/table_best.pt` exists               |
| 5 tables instead of 2                 | Set `inference.max_tables: 2`; retrain with consistent labels                   |
| Few/no cells                          | Lower `cell_detector.conf`; label all cells on crops; retrain cell model        |
| `label_gui` SameFileError (cell mode) | Use `--source` folder different from staging, or fixed in latest `label_gui.py` |
| Slow training                         | `yolo11n`, `imgsz: 640`, `batch: 2`, `workers: 0`                               |


**Accuracy** needs **80+ labeled pages** and consistent cell boxes — config tweaks alone are not enough.

## Phase 2 — full pipeline (OCR + structure + HTML)

After training table and cell detectors, use the main runner script:

```powershell
# Single image
python scripts\run_pipeline.py --input data\raw\PMC524480_006_00.jpg

# Folder of images
python scripts\run_pipeline.py --input data\raw --output outputs\batch

# PDF (installs pypdfium2 via requirements.txt)
python scripts\run_pipeline.py --input invoice.pdf --pdf-dpi 200

# Detection only (boxes, no OCR/HTML)
python scripts\run_pipeline.py --input data\raw\invoice2.jpg --detect-only
```

Outputs per document under `outputs/pipeline/<name>/`:
- `result.json` — tables, cells, OCR text, row/col, relation graph
- `result.html` — rendered table

Lower-level entry point (single image, fixed paths):

```powershell
python -m src.pipeline.full_pipeline --image data\raw\invoice2.jpg --json-out outputs\result.json --html-out outputs\result.html
```

Stages: **table detect** → **cell detect** → **PaddleOCR per cell** → **grid structure + relation graph** → **HTML export**.

Install OCR runtime (CPU):

```powershell
pip install paddlepaddle paddleocr
```

`config.yaml` sections: `ocr`, `structure`, `export`.

**Note:** Learned transformer/GNN decoders are optional future upgrades; the current structure stage uses heuristic grid decoding with adjacency edges (`graph` in JSON) for downstream use.

## Phase 3 (advanced — not implemented)

Learned transformer structure decoder and trained GNN on cell relation graphs.