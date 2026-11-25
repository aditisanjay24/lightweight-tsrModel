"""Decode row/column/spanning-cell/header boxes into a table grid.

The grid is the intersection of every row box with every column box. A
spanning cell or projected row header absorbs the grid cells whose area lies
mostly inside it; the absorbed cells must form a rectangle that no earlier
span has claimed.

Prediction-only knobs (ground-truth HTML stays at the Phase A defaults):

- ``prh_min_col_frac``: drop a projected row header unless it covers that
  fraction of columns (PubTables PRH is a full-width section row).
- ``fill_holes``: if false, do not expand an L-shaped coverage set to its
  bounding rectangle; keep the largest solid rectangle already covered.
- ``word_veto``: do not merge 1x1 slots that already contain different text.
- ``row_split_gap``: split a row band at an empty horizontal gap of at least
  this many median word heights, when at least ``row_split_col_frac`` of the
  columns with text (and at least two) have words on both sides of the gap.
  0 disables. A wrapped single cell has text on both sides in one column only,
  so it is left alone.
"""
from __future__ import annotations

import html
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

Box = Sequence[float]
Cell = Tuple[int, int]


def area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def intersection(a: Box, b: Box) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0.0


def iob(a: Box, b: Box) -> float:
    """Fraction of box ``a`` that lies inside box ``b``."""
    a_area = area(a)
    return intersection(a, b) / a_area if a_area > 0 else 0.0


def _dedupe_bands(boxes: List[dict], axis: int, overlap_thresh: float) -> List[dict]:
    """Keep the highest-scoring band when two bands overlap along ``axis``."""
    lo, hi = (1, 3) if axis == 1 else (0, 2)
    kept: List[dict] = []
    for box in sorted(boxes, key=lambda o: -o.get("score", 1.0)):
        b = box["bbox"]
        length = b[hi] - b[lo]
        if length <= 0:
            continue
        duplicate = False
        for k in kept:
            kb = k["bbox"]
            overlap = min(b[hi], kb[hi]) - max(b[lo], kb[lo])
            if overlap > 0 and overlap / min(length, kb[hi] - kb[lo]) > overlap_thresh:
                duplicate = True
                break
        if not duplicate:
            kept.append(box)
    return sorted(kept, key=lambda o: o["bbox"][lo] + o["bbox"][hi])


def _bounding_rect(cells: Iterable[Cell]) -> List[Cell]:
    cells = list(cells)
    r0 = min(r for r, _ in cells)
    r1 = max(r for r, _ in cells)
    c0 = min(c for _, c in cells)
    c1 = max(c for _, c in cells)
    return [(r, c) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]


def _is_solid_rect(cells: Sequence[Cell]) -> bool:
    return bool(cells) and set(cells) == set(_bounding_rect(cells))


def _largest_solid_rect(cells: Sequence[Cell]) -> List[Cell]:
    """Largest filled rectangle whose slots are all in ``cells``. Ties keep the first found."""
    cell_set = set(cells)
    if not cell_set:
        return []
    if _is_solid_rect(list(cell_set)):
        return _bounding_rect(cell_set)
    rows = sorted({r for r, _ in cell_set})
    cols = sorted({c for _, c in cell_set})
    best: List[Cell] = []
    for i, r0 in enumerate(rows):
        for r1 in rows[i:]:
            height = r1 - r0 + 1
            max_area = height * (cols[-1] - cols[0] + 1)
            if max_area <= len(best):
                continue
            for j, c0 in enumerate(cols):
                for c1 in cols[j:]:
                    area = height * (c1 - c0 + 1)
                    if area <= len(best):
                        continue
                    rect = [(r, c) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]
                    if all(rc in cell_set for rc in rect):
                        best = rect
    return best


def _grid_slot_text(
    grid: List[List[List[float]]],
    words: Sequence[dict],
    min_iob: float = 0.5,
) -> Dict[Cell, str]:
    n_rows, n_cols = len(grid), len(grid[0])
    members: Dict[Cell, List[dict]] = {
        (r, c): [] for r in range(n_rows) for c in range(n_cols)
    }
    for word in words:
        best: Optional[Cell] = None
        best_score = 0.0
        for r in range(n_rows):
            for c in range(n_cols):
                score = iob(word["bbox"], grid[r][c])
                if score > best_score:
                    best, best_score = (r, c), score
        if best is not None and best_score >= min_iob:
            members[best].append(word)
    texts: Dict[Cell, str] = {}
    for rc, ws in members.items():
        ws.sort(key=lambda w: (w.get("block_num", 0), w.get("line_num", 0), w.get("span_num", 0)))
        texts[rc] = " ".join(w["text"] for w in ws).strip()
    return texts


def _word_conflict(rect: Sequence[Cell], slot_text: Dict[Cell, str]) -> bool:
    texts = {slot_text.get(rc, "") for rc in rect}
    texts.discard("")
    return len(texts) > 1


def pred_decode_kwargs(cfg: dict, *, span_iob: Optional[float] = None) -> dict:
    """Kwargs for predicted boxes. Ground-truth decode must not use these."""
    sd = cfg.get("structure_detector", {})
    dec = cfg.get("structure_decoder", {})
    merge_path = dec.get("learned_merge_weights")
    return {
        "span_iob": float(span_iob if span_iob is not None else sd.get("span_iob", 0.5)),
        "prh_min_col_frac": float(dec.get("prh_min_col_frac", 0.0)),
        "fill_holes": bool(dec.get("fill_holes", True)),
        "word_veto": bool(dec.get("word_veto", False)),
        "row_split_gap": float(dec.get("row_split_gap", 0.0)),
        "row_split_col_frac": float(dec.get("row_split_col_frac", 0.5)),
        "learned_merge": bool(dec.get("learned_merge", False)),
        "learned_merge_weights": str(merge_path) if merge_path else None,
        "learned_merge_threshold": float(dec.get("learned_merge_threshold", 0.5)),
        "learned_merge_mode": str(dec.get("learned_merge_mode", "hybrid")),
        "learned_merge_add_weights": (
            str(dec["learned_merge_add_weights"])
            if dec.get("learned_merge_add_weights")
            else None
        ),
        "learned_merge_add_threshold": float(dec.get("learned_merge_add_threshold", 0.5)),
    }


def _center(b: Box) -> Tuple[float, float]:
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def _split_merged_rows(
    rows: List[dict],
    cols: List[dict],
    words: Sequence[dict],
    *,
    min_gap: float,
    min_col_frac: float,
    min_cols: int = 2,
) -> Tuple[List[dict], int]:
    """Split row bands that hold two text lines across most columns."""
    col_ranges = [(c["bbox"][0], c["bbox"][2]) for c in cols]
    top, bottom = rows[0]["bbox"][1], rows[-1]["bbox"][3]

    def col_of(word: dict) -> Optional[int]:
        cx, _ = _center(word["bbox"])
        for i, (x0, x1) in enumerate(col_ranges):
            if x0 <= cx <= x1:
                return i
        return None

    table_words = []
    for w in words:
        _, cy = _center(w["bbox"])
        ci = col_of(w)
        if ci is not None and top <= cy <= bottom:
            table_words.append((w, ci, cy))
    heights = sorted(w["bbox"][3] - w["bbox"][1] for w, _, _ in table_words)
    heights = [h for h in heights if h > 0]
    if not heights:
        return rows, 0
    unit = heights[len(heights) // 2]

    out: List[dict] = []
    added = 0
    for row in rows:
        ry0, ry1 = row["bbox"][1], row["bbox"][3]
        inside = [(w, ci, cy) for w, ci, cy in table_words if ry0 <= cy <= ry1]
        if len(inside) < 2 * min_cols:
            out.append(row)
            continue
        merged: List[List[float]] = []
        for y0, y1 in sorted((w["bbox"][1], w["bbox"][3]) for w, _, _ in inside):
            if merged and y0 <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], y1)
            else:
                merged.append([y0, y1])
        with_text = {ci for _, ci, _ in inside}
        cuts = []
        for (_, a1), (b0, _) in zip(merged, merged[1:]):
            if b0 - a1 < min_gap * unit:
                continue
            y = (a1 + b0) / 2
            above = {ci for _, ci, cy in inside if cy < y}
            below = {ci for _, ci, cy in inside if cy > y}
            both = above & below
            if len(both) >= min_cols and len(both) >= min_col_frac * len(with_text):
                cuts.append(y)
        if not cuts:
            out.append(row)
            continue
        edges = [ry0] + cuts + [ry1]
        for y0, y1 in zip(edges, edges[1:]):
            b = row["bbox"]
            out.append({**row, "bbox": [b[0], y0, b[2], y1]})
        added += len(cuts)
    return out, added


def decode_structure(
    objects: List[dict],
    *,
    span_iob: float = 0.5,
    header_iob: float = 0.5,
    band_overlap: float = 0.5,
    prh_min_col_frac: float = 0.0,
    fill_holes: bool = True,
    word_veto: bool = False,
    row_split_gap: float = 0.0,
    row_split_col_frac: float = 0.5,
    words: Optional[List[dict]] = None,
    learned_merge: bool = False,
    learned_merge_weights: Optional[str] = None,
    learned_merge_threshold: Optional[float] = None,
    learned_merge_model: Optional[object] = None,
    learned_merge_mode: str = "hybrid",
    learned_merge_add_weights: Optional[str] = None,
    learned_merge_add_threshold: Optional[float] = None,
    learned_merge_add_model: Optional[object] = None,
) -> dict:
    by_label: Dict[str, List[dict]] = {}
    for obj in objects:
        by_label.setdefault(obj["label"], []).append(obj)

    rows = _dedupe_bands(by_label.get("table row", []), axis=1, overlap_thresh=band_overlap)
    cols = _dedupe_bands(by_label.get("table column", []), axis=0, overlap_thresh=band_overlap)
    split_rows = 0
    if row_split_gap > 0 and words and rows and cols:
        rows, split_rows = _split_merged_rows(
            rows, cols, words, min_gap=row_split_gap, min_col_frac=row_split_col_frac
        )
    result = {
        "num_rows": len(rows),
        "num_cols": len(cols),
        "cells": [],
        "header_rows": [],
        "placed_spans": 0,
        "dropped_spans": 0,
        "dropped_prh_narrow": 0,
        "dropped_not_rect": 0,
        "dropped_word_veto": 0,
        "split_rows": split_rows,
        "learned_merge_edges": 0,
        "learned_merge_veto": 0,
    }
    if not rows or not cols:
        return result

    grid = [
        [[c["bbox"][0], r["bbox"][1], c["bbox"][2], r["bbox"][3]] for c in cols]
        for r in rows
    ]

    header_boxes = [h["bbox"] for h in by_label.get("table column header", [])]
    header_hits = [
        i for i, r in enumerate(rows)
        if any(iob(r["bbox"], h) >= header_iob for h in header_boxes)
    ]
    # Column headers sit at the top of the table, so header rows are contiguous from row 0.
    header_rows = list(range(max(header_hits) + 1)) if header_hits else []
    result["header_rows"] = header_rows

    # Only an explicit flag or an in-memory model turns this on. A weights path
    # in config alone must not replace the frozen hard-span decoder.
    use_learned = bool(learned_merge_model) or bool(learned_merge)
    merge_model = None
    if use_learned:
        from src.pubtables.learned_merge import MergeModel

        merge_model = learned_merge_model
        if merge_model is None:
            if not learned_merge_weights:
                raise ValueError("learned_merge=true requires learned_merge_weights or learned_merge_model")
            merge_model = MergeModel.load(Path(learned_merge_weights))
        if learned_merge_threshold is not None:
            merge_model.threshold = float(learned_merge_threshold)

    cells: List[dict] = []
    mode = (learned_merge_mode or "hybrid").lower()
    if use_learned and mode == "replace":
        from src.pubtables.learned_merge import apply_learned_merge

        cells, n_merged = apply_learned_merge(
            grid,
            words or [],
            by_label.get("table spanning cell", []),
            by_label.get("table projected row header", []),
            merge_model,
        )
        result["placed_spans"] = n_merged
        result["learned_merge_edges"] = n_merged
    else:
        def by_score(items: List[dict]) -> List[dict]:
            return sorted(items, key=lambda o: -o.get("score", 1.0))

        candidates: List[Tuple[dict, bool]] = (
            [(o, True) for o in by_score(by_label.get("table projected row header", []))]
            + [(o, False) for o in by_score(by_label.get("table spanning cell", []))]
        )

        slot_text: Dict[Cell, str] = {}
        if word_veto and words:
            slot_text = _grid_slot_text(grid, words)

        claimed: set = set()
        for box, is_prh in candidates:
            covered = [
                (ri, ci)
                for ri in range(len(rows))
                for ci in range(len(cols))
                if iob(grid[ri][ci], box["bbox"]) >= span_iob
            ]
            if not covered:
                result["dropped_spans"] += 1
                continue
            if fill_holes:
                rect = _bounding_rect(covered)
            else:
                free = [rc for rc in covered if rc not in claimed]
                rect = _largest_solid_rect(free)
                if len(rect) <= 1:
                    result["dropped_spans"] += 1
                    result["dropped_not_rect"] += 1
                    continue
            if any(rc in claimed for rc in rect):
                result["dropped_spans"] += 1
                continue
            r0 = min(r for r, _ in rect)
            r1 = max(r for r, _ in rect)
            c0 = min(c for _, c in rect)
            c1 = max(c for _, c in rect)
            n_span_cols = c1 - c0 + 1
            if is_prh and n_span_cols / len(cols) < prh_min_col_frac:
                result["dropped_spans"] += 1
                result["dropped_prh_narrow"] += 1
                continue
            if word_veto and _word_conflict(rect, slot_text):
                result["dropped_spans"] += 1
                result["dropped_word_veto"] += 1
                continue
            claimed.update(rect)
            cells.append(
                {
                    "row_nums": list(range(r0, r1 + 1)),
                    "column_nums": list(range(c0, c1 + 1)),
                    "is_projected_row_header": is_prh,
                }
            )
            result["placed_spans"] += 1

        for ri in range(len(rows)):
            for ci in range(len(cols)):
                if (ri, ci) not in claimed:
                    cells.append(
                        {"row_nums": [ri], "column_nums": [ci], "is_projected_row_header": False}
                    )

        if use_learned and mode in ("hybrid", "add", "stack"):
            from src.pubtables.learned_merge import MergeModel, hybrid_add_merges, veto_hard_span_edges

            if mode in ("hybrid", "stack"):
                cells, n_veto = veto_hard_span_edges(
                    cells,
                    grid,
                    words or [],
                    by_label.get("table spanning cell", []),
                    by_label.get("table projected row header", []),
                    merge_model,
                )
                result["learned_merge_veto"] = n_veto
                result["placed_spans"] = max(0, result["placed_spans"] - n_veto)

            add_model = learned_merge_add_model
            if add_model is None and learned_merge_add_weights:
                add_model = MergeModel.load(Path(learned_merge_add_weights))
                if learned_merge_add_threshold is not None:
                    add_model.threshold = float(learned_merge_add_threshold)
            if add_model is None:
                # Same head for add (legacy hybrid / plain add).
                add_model = merge_model
            elif learned_merge_add_threshold is not None and learned_merge_add_model is not None:
                add_model.threshold = float(learned_merge_add_threshold)

            cells, n_add = hybrid_add_merges(
                cells,
                grid,
                words or [],
                by_label.get("table spanning cell", []),
                by_label.get("table projected row header", []),
                add_model,
            )
            result["learned_merge_edges"] = n_add
            result["placed_spans"] += n_add

    header_set = set(header_rows)
    for cell in cells:
        boxes = [grid[r][c] for r in cell["row_nums"] for c in cell["column_nums"]]
        cell["bbox"] = [
            min(b[0] for b in boxes),
            min(b[1] for b in boxes),
            max(b[2] for b in boxes),
            max(b[3] for b in boxes),
        ]
        cell["is_header"] = cell["row_nums"][0] in header_set
        cell["text"] = ""

    cells.sort(key=lambda c: (c["row_nums"][0], c["column_nums"][0]))
    result["cells"] = cells
    return result


def assign_words(cells: List[dict], words: List[dict], min_iob: float = 0.5) -> None:
    """Fill ``cell["text"]`` with the words whose box lies mostly inside the cell."""
    members: List[List[dict]] = [[] for _ in cells]
    for word in words:
        best, best_score = -1, 0.0
        for i, cell in enumerate(cells):
            score = iob(word["bbox"], cell["bbox"])
            if score > best_score:
                best, best_score = i, score
        if best >= 0 and best_score >= min_iob:
            members[best].append(word)
    for cell, ws in zip(cells, members):
        ws.sort(key=lambda w: (w.get("block_num", 0), w.get("line_num", 0), w.get("span_num", 0)))
        cell["text"] = " ".join(w["text"] for w in ws).strip()


def structure_to_html(structure: dict, *, with_text: bool = True) -> str:
    """HTML wrapped in <html><body> so TEDS can locate the table."""
    starts: Dict[int, List[dict]] = {}
    for cell in structure["cells"]:
        starts.setdefault(cell["row_nums"][0], []).append(cell)

    def row_html(r: int) -> str:
        tds = []
        for cell in sorted(starts.get(r, []), key=lambda c: c["column_nums"][0]):
            attrs = ""
            if len(cell["row_nums"]) > 1:
                attrs += f' rowspan="{len(cell["row_nums"])}"'
            if len(cell["column_nums"]) > 1:
                attrs += f' colspan="{len(cell["column_nums"])}"'
            text = html.escape(cell.get("text", "")) if with_text else ""
            tds.append(f"<td{attrs}>{text}</td>")
        return "<tr>" + "".join(tds) + "</tr>"

    header = set(structure.get("header_rows", []))
    head = "".join(row_html(r) for r in range(structure["num_rows"]) if r in header)
    body = "".join(row_html(r) for r in range(structure["num_rows"]) if r not in header)
    parts = ["<html><body><table>"]
    if head:
        parts.append(f"<thead>{head}</thead>")
    parts.append(f"<tbody>{body}</tbody></table></body></html>")
    return "".join(parts)
