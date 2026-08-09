from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]

from typing import Optional

def load_config(path: Optional[Path] = None) -> dict:
    path = path or ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
