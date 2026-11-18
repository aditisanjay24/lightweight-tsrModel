"""Train YOLOv11 table detector."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultralytics import YOLO
from src.config import load_config


def main():
    cfg = load_config()
    td = cfg["table_detector"]
    tr = cfg["training"]["table"]
    data_yaml = ROOT / "data" / "table_detection" / "data.yaml"

    model = YOLO(td["model"])
    model.train(
        data=str(data_yaml),
        epochs=tr["epochs"],
        imgsz=td["imgsz"],
        batch=tr["batch"],
        project=tr["project"],
        name=tr["name"],
        mosaic=0.5,
        degrees=2.0,
        workers=0,
        perspective=0.0,
        device=cfg["inference"]["device"],
    )


if __name__ == "__main__":
    main()
