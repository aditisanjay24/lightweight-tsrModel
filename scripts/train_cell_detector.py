"""Train YOLOv11 cell detector on cropped tables."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultralytics import YOLO
from src.config import load_config


def main():
    cfg = load_config()
    cd = cfg["cell_detector"]
    tr = cfg["training"]["cell"]
    data_yaml = ROOT / "data" / "cell_full" / "data.yaml"

    model = YOLO(cd["model"])
    model.train(
        data=str(data_yaml),
        epochs=100,
        imgsz=cd["imgsz"],
        batch=tr["batch"],
        project=tr["project"],
        name=tr["name"],
        patience=20,
        mosaic=0.0,
        mixup=0.0,
        fliplr=0.0,
        degrees=1.0,
        workers=0,
        device=cfg["inference"]["device"],
    )


if __name__ == "__main__":
    main()
