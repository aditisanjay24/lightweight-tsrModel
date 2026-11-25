"""TATR-v1.1-Pub structure recognition on official PubTables crops.

Uses Hugging Face weights and Microsoft's published structure postprocess
(vendored ``src/tatr/postprocess.py`` plus the inference helpers from
https://github.com/microsoft/table-transformer/blob/main/src/inference.py).
Class thresholds stay at the published 0.5. Official word boxes are tokens
for TATR's row/column refinement; cell text for TEDS is assigned with our
``assign_words`` so the bake-off shares one text-slotting rule.
"""
from __future__ import annotations

import copy
from typing import List, Sequence, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF

from src.pubtables.structure import assign_words
from src.tatr import postprocess
from src.tatr.rect import Rect

TATR_STRUCTURE_MODEL = "microsoft/table-transformer-structure-recognition-v1.1-pub"

STRUCTURE_CLASS_THRESHOLDS = {
    "table": 0.5,
    "table column": 0.5,
    "table row": 0.5,
    "table column header": 0.5,
    "table projected row header": 0.5,
    "table spanning cell": 0.5,
    "no object": 10,
}


def resolve_device(device: str) -> str:
    text = str(device).strip()
    if text in ("", "cpu"):
        return "cpu"
    if text.isdigit():
        return f"cuda:{text}"
    return text


def iob(bbox1, bbox2) -> float:
    intersection = Rect(bbox1).intersect(bbox2)
    bbox1_area = Rect(bbox1).get_area()
    if bbox1_area > 0:
        return intersection.get_area() / bbox1_area
    return 0.0


def align_headers(headers, rows):
    """Microsoft inference.py ``align_headers`` (column-header keys)."""
    aligned_headers = []
    for row in rows:
        row["column header"] = False
        row["header"] = False

    header_row_nums = []
    for header in headers:
        for row_num, row in enumerate(rows):
            row_height = row["bbox"][3] - row["bbox"][1]
            if row_height <= 0:
                continue
            min_row_overlap = max(row["bbox"][1], header["bbox"][1])
            max_row_overlap = min(row["bbox"][3], header["bbox"][3])
            overlap_height = max_row_overlap - min_row_overlap
            if overlap_height / row_height >= 0.5:
                header_row_nums.append(row_num)

    if len(header_row_nums) == 0:
        return aligned_headers

    header_rect = Rect()
    if header_row_nums[0] > 0:
        header_row_nums = list(range(header_row_nums[0] + 1)) + header_row_nums

    last_row_num = -1
    for row_num in header_row_nums:
        if row_num == last_row_num + 1:
            row = rows[row_num]
            row["column header"] = True
            row["header"] = True
            header_rect = header_rect.include_rect(row["bbox"])
            last_row_num = row_num
        else:
            break

    aligned_headers.append({"bbox": list(header_rect)})
    return aligned_headers


def refine_table_structure(table_structure, class_thresholds):
    """Microsoft inference.py ``refine_table_structure``."""
    rows = table_structure["rows"]
    columns = table_structure["columns"]

    column_headers = table_structure["column headers"]
    column_headers = postprocess.apply_threshold(
        column_headers, class_thresholds["table column header"]
    )
    column_headers = postprocess.nms(column_headers)
    column_headers = align_headers(column_headers, rows)

    spanning_cells = [
        elem for elem in table_structure["spanning cells"] if not elem["projected row header"]
    ]
    projected_row_headers = [
        elem for elem in table_structure["spanning cells"] if elem["projected row header"]
    ]
    spanning_cells = postprocess.apply_threshold(
        spanning_cells, class_thresholds["table spanning cell"]
    )
    projected_row_headers = postprocess.apply_threshold(
        projected_row_headers, class_thresholds["table projected row header"]
    )
    spanning_cells += projected_row_headers
    spanning_cells = postprocess.align_supercells(spanning_cells, rows, columns)
    spanning_cells = postprocess.nms_supercells(spanning_cells)
    postprocess.header_supercell_tree(spanning_cells)

    table_structure["columns"] = columns
    table_structure["rows"] = rows
    table_structure["spanning cells"] = spanning_cells
    table_structure["column headers"] = column_headers
    return table_structure


def objects_to_structures(objects, tokens, class_thresholds):
    """Microsoft inference.py ``objects_to_structures`` with dual header keys."""
    tables = [obj for obj in objects if obj["label"] == "table"]
    table_structures = []

    for table in tables:
        table_objects = [obj for obj in objects if iob(obj["bbox"], table["bbox"]) >= 0.5]
        table_tokens = [token for token in tokens if iob(token["bbox"], table["bbox"]) >= 0.5]
        columns = [obj for obj in table_objects if obj["label"] == "table column"]
        rows = [obj for obj in table_objects if obj["label"] == "table row"]
        column_headers = [obj for obj in table_objects if obj["label"] == "table column header"]
        spanning_cells = [obj for obj in table_objects if obj["label"] == "table spanning cell"]
        for obj in spanning_cells:
            obj["projected row header"] = False
            obj["subheader"] = False
        projected_row_headers = [
            obj for obj in table_objects if obj["label"] == "table projected row header"
        ]
        for obj in projected_row_headers:
            obj["projected row header"] = True
            obj["subheader"] = True
        spanning_cells += projected_row_headers
        for obj in rows:
            obj["column header"] = False
            obj["header"] = False
            for header_obj in column_headers:
                if iob(obj["bbox"], header_obj["bbox"]) >= 0.5:
                    obj["column header"] = True
                    obj["header"] = True

        rows = postprocess.refine_rows(rows, table_tokens, class_thresholds["table row"])
        columns = postprocess.refine_columns(columns, table_tokens, class_thresholds["table column"])

        row_rect = Rect()
        for obj in rows:
            row_rect.include_rect(obj["bbox"])
        column_rect = Rect()
        for obj in columns:
            column_rect.include_rect(obj["bbox"])
        table["row_column_bbox"] = [column_rect[0], row_rect[1], column_rect[2], row_rect[3]]
        table["bbox"] = table["row_column_bbox"]

        columns = postprocess.align_columns(columns, table["row_column_bbox"])
        rows = postprocess.align_rows(rows, table["row_column_bbox"])

        structure = {
            "rows": rows,
            "columns": columns,
            "column headers": column_headers,
            "spanning cells": spanning_cells,
        }
        if len(rows) > 0 and len(columns) > 1:
            structure = refine_table_structure(structure, class_thresholds)
        table_structures.append(structure)

    return table_structures


def structure_to_cells(table_structure, tokens):
    """Microsoft inference.py ``structure_to_cells`` with a zero-area guard."""
    columns = table_structure["columns"]
    rows = table_structure["rows"]
    spanning_cells = table_structure["spanning cells"]
    cells = []
    subcells = []

    for column_num, column in enumerate(columns):
        for row_num, row in enumerate(rows):
            column_rect = Rect(list(column["bbox"]))
            row_rect = Rect(list(row["bbox"]))
            cell_rect = row_rect.intersect(column_rect)
            header = "column header" in row and row["column header"]
            cell = {
                "bbox": list(cell_rect),
                "column_nums": [column_num],
                "row_nums": [row_num],
                "column header": header,
                "subcell": False,
            }
            cell_area = cell_rect.get_area()
            if cell_area > 0:
                for spanning_cell in spanning_cells:
                    spanning_cell_rect = Rect(list(spanning_cell["bbox"]))
                    if spanning_cell_rect.intersect(cell_rect).get_area() / cell_area > 0.5:
                        cell["subcell"] = True
                        break
            if cell["subcell"]:
                subcells.append(cell)
            else:
                cell["projected row header"] = False
                cells.append(cell)

    for spanning_cell in spanning_cells:
        spanning_cell_rect = Rect(list(spanning_cell["bbox"]))
        cell_columns = set()
        cell_rows = set()
        cell_rect = None
        header = True
        for subcell in subcells:
            subcell_rect = Rect(list(subcell["bbox"]))
            subcell_rect_area = subcell_rect.get_area()
            if subcell_rect_area <= 0:
                continue
            if subcell_rect.intersect(spanning_cell_rect).get_area() / subcell_rect_area > 0.5:
                if cell_rect is None:
                    cell_rect = Rect(list(subcell["bbox"]))
                else:
                    cell_rect.include_rect(Rect(list(subcell["bbox"])))
                cell_rows = cell_rows.union(set(subcell["row_nums"]))
                cell_columns = cell_columns.union(set(subcell["column_nums"]))
                header = header and "column header" in subcell and subcell["column header"]
        if len(cell_rows) > 0 and len(cell_columns) > 0:
            cells.append(
                {
                    "bbox": list(cell_rect),
                    "column_nums": list(cell_columns),
                    "row_nums": list(cell_rows),
                    "column header": header,
                    "projected row header": spanning_cell["projected row header"],
                }
            )

    _, _, cell_match_scores = postprocess.slot_into_containers(cells, tokens)
    try:
        mean_match_score = sum(cell_match_scores) / len(cell_match_scores)
        min_match_score = min(cell_match_scores)
        confidence_score = (mean_match_score + min_match_score) / 2
    except Exception:
        confidence_score = 0

    for cell in cells:
        column_rect = Rect()
        for column_num in cell["column_nums"]:
            column_rect.include_rect(list(columns[column_num]["bbox"]))
        row_rect = Rect()
        for row_num in cell["row_nums"]:
            row_rect.include_rect(list(rows[row_num]["bbox"]))
        cell["bbox"] = list(column_rect.intersect(row_rect))

    span_nums_by_cell, _, _ = postprocess.slot_into_containers(
        cells, tokens, overlap_threshold=0.001, unique_assignment=True, forced_assignment=False
    )
    for cell, cell_span_nums in zip(cells, span_nums_by_cell):
        cell_spans = [tokens[num] for num in cell_span_nums]
        cell["cell text"] = postprocess.extract_text_from_spans(
            cell_spans, remove_integer_superscripts=False
        )
        cell["spans"] = cell_spans

    # Keep row×column intersection boxes. TATR's published inference then
    # shrinks boxes to token hulls; that is a different box convention from
    # our XML ground truth and would tank GriTS-Loc without changing TEDS.

    return cells, confidence_score


def empty_structure() -> dict:
    return {
        "num_rows": 0,
        "num_cols": 0,
        "cells": [],
        "header_rows": [],
        "placed_spans": 0,
        "dropped_spans": 0,
        "confidence": 0.0,
        "n_pred_boxes": 0,
    }


def cells_to_structure(cells: List[dict], rows: Sequence[dict], columns: Sequence[dict]) -> dict:
    out_cells = []
    header_rows = set()
    placed = 0
    for cell in cells:
        row_nums = sorted(cell["row_nums"])
        column_nums = sorted(cell["column_nums"])
        is_header = bool(cell.get("column header") or cell.get("header"))
        is_prh = bool(cell.get("projected row header") or cell.get("subheader"))
        if is_header:
            header_rows.update(row_nums)
        if len(row_nums) * len(column_nums) > 1:
            placed += 1
        out_cells.append(
            {
                "row_nums": row_nums,
                "column_nums": column_nums,
                "bbox": [float(v) for v in cell["bbox"]],
                "is_projected_row_header": is_prh,
                "is_header": is_header,
                "text": "",
            }
        )
    out_cells.sort(key=lambda c: (c["row_nums"][0], c["column_nums"][0]))
    return {
        "num_rows": len(rows),
        "num_cols": len(columns),
        "cells": out_cells,
        "header_rows": sorted(header_rows),
        "placed_spans": placed,
        "dropped_spans": 0,
    }


def _as_tokens(words: Sequence[dict]) -> List[dict]:
    tokens = []
    for word in words:
        bbox = word.get("bbox")
        if bbox is None:
            continue
        tokens.append(
            {
                **word,
                "bbox": [float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])],
                "text": str(word.get("text", "")),
                "flags": int(word.get("flags", 0) or 0),
                "span_num": int(word.get("span_num", 0) or 0),
                "line_num": int(word.get("line_num", 0) or 0),
                "block_num": int(word.get("block_num", 0) or 0),
            }
        )
    return tokens


def max_resize(image: Image.Image, max_size: int = 1000) -> Image.Image:
    """TATR ``MaxResize`` from microsoft/table-transformer ``src/inference.py``."""
    width, height = image.size
    scale = max_size / max(width, height)
    return image.resize((int(round(scale * width)), int(round(scale * height))))


def structure_tensor(image: Image.Image, max_size: int = 1000) -> torch.Tensor:
    resized = max_resize(image, max_size=max_size)
    tensor = TF.to_tensor(resized)
    return TF.normalize(tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


def box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    x_c, y_c, w, h = boxes.unbind(-1)
    return torch.stack([(x_c - 0.5 * w), (y_c - 0.5 * h), (x_c + 0.5 * w), (y_c + 0.5 * h)], dim=1)


def rescale_bboxes(boxes: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
    img_w, img_h = size
    scale = torch.tensor([img_w, img_h, img_w, img_h], dtype=torch.float32, device=boxes.device)
    return box_cxcywh_to_xyxy(boxes) * scale


class TATRStructureRecognizer:
    def __init__(
        self,
        model_id: str = TATR_STRUCTURE_MODEL,
        device: str = "cuda:0",
        threshold: float = 0.5,
    ):
        from transformers import TableTransformerForObjectDetection

        self.model_id = model_id
        self.device = resolve_device(device)
        self.threshold = float(threshold)
        self.model = TableTransformerForObjectDetection.from_pretrained(model_id)
        self.model.to(self.device)
        self.model.eval()
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}

    @torch.no_grad()
    def detect_objects(self, image: Image.Image) -> List[dict]:
        pixel_values = structure_tensor(image).unsqueeze(0).to(self.device)
        outputs = self.model(pixel_values=pixel_values)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs["pred_logits"]
        pred_boxes = outputs.pred_boxes if hasattr(outputs, "pred_boxes") else outputs["pred_boxes"]
        scores, labels = F.softmax(logits, dim=-1).max(-1)
        boxes = rescale_bboxes(pred_boxes[0].detach().cpu(), image.size)
        objects = []
        for score, label, box in zip(scores[0].tolist(), labels[0].tolist(), boxes.tolist()):
            name = self.id2label.get(int(label), "no object")
            if name == "no object":
                continue
            objects.append(
                {
                    "label": name,
                    "score": float(score),
                    "bbox": [float(box[0]), float(box[1]), float(box[2]), float(box[3])],
                }
            )
        return objects

    def recognize(self, image: Image.Image, words: Sequence[dict]) -> dict:
        objects = self.detect_objects(image)
        n_boxes = len(objects)
        width, height = image.size
        tables = [
            obj
            for obj in objects
            if obj["label"] == "table" and obj["score"] >= self.threshold
        ]
        if tables:
            best = max(tables, key=lambda obj: obj["score"])
            objects = [obj for obj in objects if obj["label"] != "table"] + [best]
        else:
            objects.append(
                {"label": "table", "score": 1.0, "bbox": [0.0, 0.0, float(width), float(height)]}
            )

        tokens = _as_tokens(words)
        structures = objects_to_structures(
            copy.deepcopy(objects), copy.deepcopy(tokens), STRUCTURE_CLASS_THRESHOLDS
        )
        if not structures:
            out = empty_structure()
            out["n_pred_boxes"] = n_boxes
            return out

        structure = max(
            structures,
            key=lambda item: len(item.get("rows", [])) * len(item.get("columns", [])),
        )
        rows = structure.get("rows") or []
        columns = structure.get("columns") or []
        if not rows or not columns:
            out = empty_structure()
            out["n_pred_boxes"] = n_boxes
            return out

        cells, confidence = structure_to_cells(structure, copy.deepcopy(tokens))
        out = cells_to_structure(cells, rows, columns)
        assign_words(out["cells"], list(words))
        out["confidence"] = float(confidence)
        out["n_pred_boxes"] = n_boxes
        return out
