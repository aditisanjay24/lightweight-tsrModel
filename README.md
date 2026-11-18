# Table Structure Recognition (TSR)

Lightweight two-stage pipeline: **YOLOv11m table detection -> YOLOv11m cell detection -> PaddleOCR -> grid structure decoder -> HTML export**.

## Prerequisites

- **Python 3.10** (recommended on Windows)
- **NVIDIA GPU** -- `inference.device: "0"`, `yolo11m`, `imgsz: 640`, `batch: 1` (6 GB VRAM)
- Pretrained weights: `models/table_best.pt` and `models/cell_best.pt` (see [Releases](https://github.com/aditisanjay24/lightweight-tsrModel/releases))

```powershell
git clone https://github.com/aditisanjay24/lightweight-tsrModel.git
cd lightweight-tsrModel
python -m venv .venv
.\.venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt
pip install -r requirements-cuda.txt
```

## Pipeline stages

| Stage | Module | Status |
| ----- | ------ | ------ |
| 1. Table detection | `src/detection/table_detector.py` | Implemented (YOLOv11m) |
| 2. Cell detection | `src/detection/cell_detector.py` | Implemented (YOLOv11m) |
| 3. OCR | `src/ocr/cell_ocr.py` | Implemented (PaddleOCR) |
| 4. Structure decoding | `src/structure/` | Implemented (heuristic grid + relation graph) |
| 5. HTML export | `src/export/html.py` | Implemented |
| 6. Learned transformer / GNN decoder | -- | Not implemented (future work) |

End-to-end runner: `scripts/run_pipeline.py`

## Quick start (inference)

Place released weights in `models/`, then:

```powershell
# Full pipeline: image or PDF -> JSON + HTML
python scripts\run_pipeline.py --input data\raw\invoice2.jpg

python scripts\run_pipeline.py --input invoice.pdf --pdf-dpi 200

# Detection only (boxes, no OCR/HTML)
python scripts\run_pipeline.py --input data\raw\invoice2.jpg --detect-only
```

Outputs under `outputs/pipeline/<name>/`:
- `result.json` -- tables, cells, OCR text, row/col indices, relation graph
- `result.html` -- rendered table

Lower-level entry point:

```powershell
python -m src.pipeline.full_pipeline --image data\raw\invoice2.jpg --json-out outputs\result.json --html-out outputs\result.html
```

Stages run in order: **table detect -> cell detect -> PaddleOCR per cell -> grid structure + relation graph -> HTML export**.

## Training (optional)

YOLO labels live under `data/table_detection/` and `data/cell_detection/` (images and labels are not shipped in this repo). Layout:

```
data/<dataset>/
  data.yaml
  classes.txt
  images/train|val/
  labels/train|val/
```

### 1. Label tables (full pages)

```powershell
python tools\label_gui.py --mode table
python scripts\split_train_val.py --dataset table
python scripts\train_table_detector.py
copy runs\detect\runs\table\yolo11m_borderless\weights\best.pt models\table_best.pt
```

### 2. Label cells (cropped tables)

```powershell
python scripts\prepare_cell_crops.py
python tools\label_gui.py --mode cell --source data\cell_detection\to_label
python scripts\split_train_val.py --dataset cell
python scripts\train_cell_detector.py
copy runs\detect\runs\cell\yolo11m_cells_borderless\weights\best.pt models\cell_best.pt
```

### Label format

YOLO `.txt` per image: `class_id x_center y_center width height` (normalized 0-1).

- **Table dataset:** class `0` = table
- **Cell dataset:** class `0` = cell (one box per logical cell on a cropped table)

Verify annotations:

```powershell
python scripts\verify_annotations.py --dataset cell --split train --out outputs\verify --limit 50
```

## Data availability

Two datasets were used in the accompanying paper:

- **Table detection:** 1,421 page images (1,080 train / 341 validation)
- **Cell detection:** 2,506 table-crop images (1,920 train / 586 validation), mixing public content-tight boxes from ICDAR-2019 cTDaR, VOC, and Roboflow with in-house full grid cells

Public source collections remain available from their original publishers. The assembled splits and in-house invoice images are **not** publicly released because they contain proprietary document layouts. Metrics in the paper were computed on those private validation splits. Data may be shared by the corresponding author on reasonable request where licensing allows.

This repository provides inference and training code plus dataset YAML stubs. Use the pretrained weights in GitHub Releases to run the pipeline without rebuilding datasets.

## Config (`config.yaml`)

| Key                    | Default | Purpose                               |
| ---------------------- | ------- | ------------------------------------- |
| `inference.max_tables` | 2       | Max tables per page                   |
| `table_detector.conf`  | 0.10    | Table confidence threshold            |
| `cell_detector.conf`   | 0.20    | Cell confidence threshold             |
| `inference.device`     | 0       | GPU 0. Set `cpu` only when CUDA is unavailable |

Low-confidence fallback runs automatically when nothing passes the threshold.

## Troubleshooting

| Problem                               | Fix                                                                             |
| ------------------------------------- | ------------------------------------------------------------------------------- |
| Output `[]`                           | Lower `table_detector.conf`; ensure `models/table_best.pt` exists               |
| Too many tables detected              | Set `inference.max_tables: 2`                                                   |
| Few/no cells                          | Lower `cell_detector.conf`; retrain cell model with consistent labels           |
| Slow training                         | `yolo11m`, `imgsz: 640`, `batch: 1`, `workers: 0`                               |

## Repository layout

| Path | Purpose |
| ---- | ------- |
| `src/detection/` | Table and cell YOLO wrappers |
| `src/ocr/` | Per-cell PaddleOCR |
| `src/structure/` | Grid decoding and relation graph |
| `src/export/` | HTML export |
| `scripts/run_pipeline.py` | End-to-end runner |
| `tools/label_gui.py` | Simple bbox labeling UI |
