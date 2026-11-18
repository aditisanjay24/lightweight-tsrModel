"""Locate PubTables-1M files and the frozen manifests from config.yaml."""
from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Dict, List, Optional

from src.config import ROOT, load_config

SPLITS = ("train", "val", "test")


class PubTablesPaths:
    def __init__(self, cfg: Optional[dict] = None):
        pcfg = (cfg or load_config())["pubtables"]
        self.root = Path(os.environ.get("PUBTABLES_ROOT") or pcfg["root"])
        self.annotations = pcfg["annotations"]
        self.words_dir = self.root / pcfg["words"]
        self.images = {split: self.root / rel for split, rel in pcfg["images"].items()}
        self.manifests = ROOT / pcfg["manifests"]
        self.yolo_dir = ROOT / pcfg["yolo_dir"]

    def xml_path(self, split: str, table_id: str) -> Path:
        return self.root / self.annotations.format(split=split) / f"{table_id}.xml"

    def image_path(self, split: str, table_id: str) -> Path:
        return self.images[split] / f"{table_id}.jpg"

    def words_path(self, table_id: str) -> Path:
        return self.words_dir / f"{table_id}_words.json"

    def manifest_path(self, name: str) -> Path:
        return self.manifests / f"{name}.txt"

    def flags_path(self, split: str) -> Path:
        return self.manifests / f"structure_{split}_flags.csv"

    def read_manifest(self, name: str) -> List[str]:
        lines = self.manifest_path(name).read_text(encoding="utf-8").splitlines()
        return [line.strip() for line in lines if line.strip()]

    def read_flags(self, split: str) -> Dict[str, dict]:
        with open(self.flags_path(split), encoding="utf-8", newline="") as f:
            return {row["id"]: row for row in csv.DictReader(f)}


def label_path_for(image_path: Path) -> Path:
    """Label path as Ultralytics ``img2label_paths`` derives it from an image path.

    Reimplemented so label conversion does not import torch.
    """
    sa, sb = f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}"
    x = str(image_path)
    return Path(sb.join(x.rsplit(sa, 1)).rsplit(".", 1)[0] + ".txt")
