# Phase B protocol

Train the five-class structure detector on the frozen PubTables-1M subset.
Pick the run on **validation only**. Do not score `structure_test.txt` until
Phase C.

## What is trained

YOLOv11m, five classes from `data/pubtables/yolo/structure.yaml`:

- `table row`, `table column`, `table spanning cell`,
  `table column header`, `table projected row header`

The page-level table detector is not in this run. Structure-only TEDS uses
the official cropped table images.

## Commands

```powershell
cd D:\sambasadashiv\lightweight-tsrModel
.\.venv\Scripts\activate
python scripts\train_structure_detector.py
python scripts\eval_structure_split.py --split val --weights models\structure_best.pt
```

`eval_structure_split.py` refuses `--split test` unless you pass `--allow-test`.

## Selection rule

Ultralytics writes `best.pt` from validation fitness (mAP). That file is
copied to `models/structure_best.pt`. Report TEDS / GriTS / span P/R on
`structure_val` for that checkpoint, split into simple / complex / all.

Do not choose a checkpoint after looking at test TEDS.

## Hardware (this machine)

NVIDIA GeForce RTX 3050 6GB Laptop GPU, `device: "0"`, batch 2, imgsz 640.
If training OOMs, rerun with `--batch 1`.
