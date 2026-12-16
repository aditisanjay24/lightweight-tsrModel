# Lightweight table structure recognition

A two-stage pipeline for table structure recognition (TSR): a **YOLO11m** detector predicts five structural box classes, then a **frozen geometric decoder** turns those boxes into HTML. Every row, column, header, and span remains an inspectable box.

This branch (`phase-b-pubtables-structure`) is the code for the IJDAR manuscript *A Lightweight Detection Pipeline with a Frozen Geometric Decoder for Table Structure Recognition*. Evaluation is **structure-only** (official table crops, official word boxes, no OCR).

Model weights are not stored in this repository.

## Pipeline

1. **Detector (YOLO11m, 20.1M parameters).** Five classes, in index order: table row, table column, table spanning cell, table column header, table projected row header (PRH). Input size 640, confidence 0.15, NMS IoU 0.50.
2. **Frozen decoder.** Duplicate row/column bands are dropped; grid slots are \(R_i \cap C_j\); header rows and spans are assigned by intersection-over-box (\(\tau = 0.5\)), keeping the largest solid rectangle of slots. An optional logistic neighbour-merge classifier (hybrid, threshold 0.90) may add or veto merges. Decoder knobs were fixed on PubTables-1M validation data and are not changed after test lists are unsealed.
3. **Word assignment.** Official word boxes are assigned by \(\arg\max\) IoB \(\ge 0.5\). No optical character recognition is used.

## Datasets

Both datasets use the same five PASCAL VOC structure classes. Images and XML are **not** shipped here; download them from the publishers and set `pubtables.root` in `config.yaml` (or `PUBTABLES_ROOT`) to the local PubTables-1M root.

| Dataset | Domain | What we use | Frozen lists in this repo |
| --- | --- | --- | --- |
| [PubTables-1M](https://huggingface.co/datasets/bsmock/pubtables-1m) v1.0 | scientific articles (PMC) | official structure crops | `data/pubtables/manifests/` |
| [FinTabNet.c](https://huggingface.co/datasets/bsmock/FinTabNet.c) | financial filings (S&P 500) | canonicalised FinTabNet in PubTables format | `data/fintabnet/manifests/` |

**PubTables-1M.** Document-level official splits. Our unique training list is 32,000 tables (`structure_train_32k.txt`; oversampled to 91,197 training entries on spans/PRHs). Validation is 500 tables; test is 1,000 tables (409 simple / 591 complex). A table is complex if the annotation has at least one spanning cell or PRH.

**FinTabNet.c.** Official training / validation / test sizes are 78,536 / 9,650 / 9,289. Our evaluation lists are 500 validation and 1,000 test tables (seed 20261130; 337 simple / 663 complex). The detector was trained on **all** 78,536 training tables. FinTabNet.c training crops have a ~30 pixel margin; validation and test crops are tight, so **our model only** trims empty border and adds a 30-pixel white border at inference. TATR, TableFormer, and UniTable were scored on the official crops as published.

Public source collections stay with their original licenses. This repository stores identifier lists and code, not the images.

## Setup

Python 3.10, NVIDIA GPU (the paper runs used a single RTX 3050 Laptop 6 GB).

```powershell
git clone https://github.com/aditisanjay24/lightweight-tsrModel.git
cd lightweight-tsrModel
git switch phase-b-pubtables-structure
python -m venv .venv
.\.venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt
pip install -r requirements-cuda.txt
```

Place detector weights at `models/structure_best.pt` (or pass `--weights`). Hybrid merge uses `models/merge_logit.joblib`, which is in the repository.

For the TATR bake-off: `pip install -r requirements-tatr.txt`.  
For UniTable-Large: `pip install -r requirements-unitable.txt`.

## Train and evaluate (PubTables-1M)

Convert official VOC crops to YOLO (once), then train. Checkpoints are selected on **validation only**.

```powershell
python scripts\pubtables_to_yolo.py
python scripts\train_structure_detector.py
python scripts\eval_structure_split.py --split val --weights models\structure_best.pt
```

`eval_structure_split.py` refuses the test split unless you pass `--allow-test`. Headline metric is **TEDS-struct**. The scripts also report TEDS, GriTS-Top/Con/Loc, and exact-match span precision/recall.

Same-image baselines on the frozen PubTables test identifiers:

```powershell
python scripts\eval_tatr_split.py --split val
python scripts\eval_unitable_split.py --split val
```

## What the accompanying paper reports

On sealed 1,000-table test sets, with official word boxes:

| System | PubTables-1M TEDS-struct | FinTabNet.c TEDS-struct |
| --- | ---: | ---: |
| This pipeline (YOLO11m + frozen decoder) | 0.9671 | 0.9712 |
| TATR v1.1 | 0.9673 | 0.9709 |
| TableFormer V1 (Docling accurate) | 0.9629 | 0.9288 |
| UniTable-Large | 0.9035 | 0.8009 |

The pipeline performs **on par with TATR** in TEDS-struct (differences of ±0.0003), with fewer parameters (20.1M vs 28.8M) and, on PubTables-1M, about 4% of the unique training tables used for the published TATR checkpoint. Location scores use full grid cells from the annotation, not TATR’s published token-hull boxes.

## Repository layout

| Path | Purpose |
| ---- | ------- |
| `src/pubtables/` | Detector I/O, frozen decoder, hybrid merge |
| `src/eval/` | TEDS, GriTS, span matching, reports |
| `src/tatr/` | TATR v1.1 evaluation |
| `src/unitable_eval/` | UniTable-Large evaluation |
| `scripts/train_structure_detector.py` | YOLO11m training on a frozen list |
| `scripts/eval_structure_split.py` | Score our detector |
| `scripts/eval_tatr_split.py` | Score TATR on the same IDs |
| `scripts/eval_unitable_split.py` | Score UniTable on the same IDs |
| `data/pubtables/manifests/` | Frozen PubTables table IDs |
| `data/fintabnet/manifests/` | Frozen FinTabNet.c table IDs |
| `docs/phase_a/` `docs/phase_b/` | Split and training protocol notes |

## Config (`config.yaml`)

| Key | Role |
| --- | --- |
| `pubtables.root` | Local PubTables-1M v1.0 root (`PUBTABLES_ROOT` overrides) |
| `structure_detector.conf` / `span_conf` | Box / span confidence (frozen at 0.15) |
| `structure_decoder.*` | Decoder rules frozen on validation |
| `paths.structure_weights` | Default checkpoint path |

Do not retune decoder or detector thresholds on either test list.
