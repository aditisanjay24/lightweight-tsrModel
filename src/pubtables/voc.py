"""Read PubTables-1M structure annotations (PASCAL VOC XML)."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import List, Union

STRUCTURE_CLASSES = (
    "table row",
    "table column",
    "table spanning cell",
    "table column header",
    "table projected row header",
)
CLASS_ID = {name: i for i, name in enumerate(STRUCTURE_CLASSES)}

# A projected row header is never also annotated as a spanning cell, but it
# spans the full row, so it makes a table complex just like a spanning cell.
COMPLEX_CLASSES = ("table spanning cell", "table projected row header")


@dataclass
class TableAnnotation:
    table_id: str
    width: int
    height: int
    objects: List[dict]


def read_structure_xml(path: Union[str, Path]) -> TableAnnotation:
    path = Path(path)
    root = ET.parse(path).getroot()
    size = root.find("size")
    width = int(round(float(size.findtext("width"))))
    height = int(round(float(size.findtext("height"))))
    objects: List[dict] = []
    for obj in root.findall("object"):
        bb = obj.find("bndbox")
        objects.append(
            {
                "label": (obj.findtext("name") or "").strip(),
                "bbox": [float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")],
                "score": 1.0,
            }
        )
    return TableAnnotation(path.stem, width, height, objects)


def has_label(objects: List[dict], label: str) -> bool:
    return any(o["label"] == label for o in objects)


def is_complex(objects: List[dict]) -> bool:
    return any(o["label"] in COMPLEX_CLASSES for o in objects)
