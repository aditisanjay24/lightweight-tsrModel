"""Learned neighbor-merge for spanning cells.

Given a predicted row x column grid, a small classifier scores every pair of
adjacent slots (right / below). High-scoring edges are unioned into solid
rectangles. YOLO spanning-cell and projected-row-header boxes are features,
not hard merges, so missing boxes can still merge and fake boxes can be
ignored when geometry/words disagree.

Train labels: two predicted slots merge iff they map (by IoB) to the same
ground-truth cell from the Phase A GT decode.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import joblib
import numpy as np

from src.pubtables.structure import (
    Cell,
    _bounding_rect,
    _dedupe_bands,
    _grid_slot_text,
    _largest_solid_rect,
    iob,
)

FEATURE_NAMES = (
    "is_horizontal",
    "gap_norm",
    "w1_norm",
    "h1_norm",
    "w2_norm",
    "h2_norm",
    "area_ratio",
    "row_frac",
    "col_frac",
    "both_empty",
    "one_empty",
    "text_len_ratio",
    "text_exact",
    "text_conflict",
    "span_iob1",
    "span_iob2",
    "span_iob_min",
    "span_same_box",
    "span_best_score",
    "prh_iob1",
    "prh_iob2",
    "prh_iob_min",
    "prh_same_box",
    "prh_best_score",
)


@dataclass
class MergeModel:
    """Sklearn pipeline + decision threshold."""

    pipeline: object
    threshold: float
    feature_names: Tuple[str, ...] = FEATURE_NAMES

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.pipeline.predict_proba(X)[:, 1]

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "pipeline": self.pipeline,
                "threshold": float(self.threshold),
                "feature_names": list(self.feature_names),
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "MergeModel":
        blob = joblib.load(Path(path))
        names = tuple(blob.get("feature_names") or FEATURE_NAMES)
        if names != FEATURE_NAMES:
            raise ValueError(f"feature mismatch: {names} != {FEATURE_NAMES}")
        return cls(
            pipeline=blob["pipeline"],
            threshold=float(blob["threshold"]),
            feature_names=names,
        )


def _table_scale(grid: Sequence[Sequence[Sequence[float]]]) -> Tuple[float, float]:
    xs = [b[0] for row in grid for b in row] + [b[2] for row in grid for b in row]
    ys = [b[1] for row in grid for b in row] + [b[3] for row in grid for b in row]
    w = max(xs) - min(xs) if xs else 1.0
    h = max(ys) - min(ys) if ys else 1.0
    return max(w, 1.0), max(h, 1.0)


def _cover_stats(
    box_a: Sequence[float],
    box_b: Sequence[float],
    candidates: Sequence[dict],
    min_iob: float = 0.5,
) -> Tuple[float, float, float, float, float]:
    """IoB of each slot in best covering box, same-box flag, best score."""
    best_iob1 = best_iob2 = 0.0
    best_same = 0.0
    best_score = 0.0
    best_min = 0.0
    for obj in candidates:
        bb = obj["bbox"]
        i1 = iob(box_a, bb)
        i2 = iob(box_b, bb)
        score = float(obj.get("score", 1.0))
        if i1 > best_iob1:
            best_iob1 = i1
        if i2 > best_iob2:
            best_iob2 = i2
        both = min(i1, i2)
        if both >= min_iob and both >= best_same:
            best_same = 1.0
            best_min = both
            best_score = max(best_score, score)
        elif both > best_min:
            best_min = both
            best_score = max(best_score, score * both)
    return best_iob1, best_iob2, best_min, best_same, best_score


def pair_features(
    box_a: Sequence[float],
    box_b: Sequence[float],
    *,
    is_horizontal: bool,
    row_i: int,
    col_i: int,
    n_rows: int,
    n_cols: int,
    table_w: float,
    table_h: float,
    text_a: str,
    text_b: str,
    span_boxes: Sequence[dict],
    prh_boxes: Sequence[dict],
) -> List[float]:
    w1 = max(0.0, box_a[2] - box_a[0])
    h1 = max(0.0, box_a[3] - box_a[1])
    w2 = max(0.0, box_b[2] - box_b[0])
    h2 = max(0.0, box_b[3] - box_b[1])
    area1 = max(w1 * h1, 1e-6)
    area2 = max(w2 * h2, 1e-6)
    if is_horizontal:
        gap = max(0.0, box_b[0] - box_a[2])
        gap_norm = gap / table_w
    else:
        gap = max(0.0, box_b[1] - box_a[3])
        gap_norm = gap / table_h
    ta, tb = (text_a or "").strip(), (text_b or "").strip()
    len_a, len_b = len(ta), len(tb)
    both_empty = 1.0 if not ta and not tb else 0.0
    one_empty = 1.0 if bool(ta) != bool(tb) else 0.0
    text_len_ratio = min(len_a, len_b) / max(len_a, len_b, 1)
    text_exact = 1.0 if ta and ta == tb else 0.0
    text_conflict = 1.0 if ta and tb and ta != tb else 0.0
    s1, s2, smin, ssame, sscore = _cover_stats(box_a, box_b, span_boxes)
    p1, p2, pmin, psame, pscore = _cover_stats(box_a, box_b, prh_boxes)
    return [
        1.0 if is_horizontal else 0.0,
        gap_norm,
        w1 / table_w,
        h1 / table_h,
        w2 / table_w,
        h2 / table_h,
        min(area1, area2) / max(area1, area2),
        row_i / max(n_rows - 1, 1),
        col_i / max(n_cols - 1, 1),
        both_empty,
        one_empty,
        text_len_ratio,
        text_exact,
        text_conflict,
        s1,
        s2,
        smin,
        ssame,
        sscore,
        p1,
        p2,
        pmin,
        psame,
        pscore,
    ]


def assign_slots_to_gt_cells(
    grid: Sequence[Sequence[Sequence[float]]],
    true_cells: Sequence[dict],
    *,
    min_iob: float = 0.5,
) -> Dict[Cell, int]:
    """Map each grid slot to a GT cell index, or omit if no strong match."""
    owners: Dict[Cell, int] = {}
    for ri, row in enumerate(grid):
        for ci, box in enumerate(row):
            best_i, best = -1, 0.0
            for i, cell in enumerate(true_cells):
                score = iob(box, cell["bbox"])
                if score > best:
                    best_i, best = i, score
            if best_i >= 0 and best >= min_iob:
                owners[(ri, ci)] = best_i
    return owners


def iter_neighbor_pairs(
    n_rows: int, n_cols: int
) -> Iterable[Tuple[Cell, Cell, bool, int, int]]:
    """Yield (slot_a, slot_b, is_horizontal, row_i, col_i)."""
    for r in range(n_rows):
        for c in range(n_cols - 1):
            yield (r, c), (r, c + 1), True, r, c
    for r in range(n_rows - 1):
        for c in range(n_cols):
            yield (r, c), (r + 1, c), False, r, c


def build_grid_from_objects(
    objects: Sequence[dict],
    *,
    band_overlap: float = 0.5,
    row_split_gap: float = 0.0,
    row_split_col_frac: float = 0.5,
    words: Optional[List[dict]] = None,
) -> Tuple[List[dict], List[dict], List[List[List[float]]], int]:
    from src.pubtables.structure import _split_merged_rows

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
    grid = [
        [[c["bbox"][0], r["bbox"][1], c["bbox"][2], r["bbox"][3]] for c in cols]
        for r in rows
    ]
    return rows, cols, grid, split_rows


def _hard_claimed_slots(
    grid: Sequence[Sequence[Sequence[float]]],
    filtered: Sequence[dict],
    *,
    span_iob: float = 0.5,
    fill_holes: bool = False,
) -> set:
    """Slots already absorbed by the frozen hard-span decoder."""
    from src.pubtables.structure import decode_structure

    hard = decode_structure(
        list(filtered),
        span_iob=span_iob,
        fill_holes=fill_holes,
        learned_merge=False,
    )
    claimed: set = set()
    for cell in hard["cells"]:
        if len(cell["row_nums"]) * len(cell["column_nums"]) > 1:
            for r in cell["row_nums"]:
                for c in cell["column_nums"]:
                    claimed.add((r, c))
    return claimed


def collect_table_pairs(
    pred_objects: Sequence[dict],
    true_cells: Sequence[dict],
    words: Sequence[dict],
    *,
    conf: float = 0.15,
    span_conf: float = 0.35,
    band_overlap: float = 0.5,
    owner_iob: float = 0.5,
    missed_only: bool = False,
    span_iob: float = 0.5,
    fill_holes: bool = False,
    box_supported_only: bool = False,
) -> Tuple[List[List[float]], List[int]]:
    """Feature rows and merge labels for one table (predicted grid vs GT cells).

    If ``missed_only``, keep only neighbor pairs among 1x1 slots that the hard
    span decoder left unmerged — the recall-push training set.
    If ``box_supported_only``, keep pairs covered by the same YOLO span/PRH box.
    """
    from src.pubtables.predict import filter_objects

    filtered = filter_objects(pred_objects, min_conf=conf, span_conf=span_conf)
    rows, cols, grid, _ = build_grid_from_objects(filtered, band_overlap=band_overlap, words=list(words))
    if not rows or not cols:
        return [], []
    by_label: Dict[str, List[dict]] = {}
    for obj in filtered:
        by_label.setdefault(obj["label"], []).append(obj)
    spans = by_label.get("table spanning cell", [])
    prhs = by_label.get("table projected row header", [])
    slot_text = _grid_slot_text(grid, words)
    owners = assign_slots_to_gt_cells(grid, true_cells, min_iob=owner_iob)
    claimed = _hard_claimed_slots(grid, filtered, span_iob=span_iob, fill_holes=fill_holes) if missed_only else set()
    table_w, table_h = _table_scale(grid)
    n_rows, n_cols = len(rows), len(cols)
    idx_span_same = FEATURE_NAMES.index("span_same_box")
    idx_prh_same = FEATURE_NAMES.index("prh_same_box")
    X: List[List[float]] = []
    y: List[int] = []
    for a, b, is_h, ri, ci in iter_neighbor_pairs(n_rows, n_cols):
        if missed_only and (a in claimed or b in claimed):
            continue
        if a not in owners or b not in owners:
            # Unmatched slots: treat as non-merge so we do not invent spans on junk bands.
            label = 0
        else:
            label = 1 if owners[a] == owners[b] else 0
        feats = pair_features(
            grid[a[0]][a[1]],
            grid[b[0]][b[1]],
            is_horizontal=is_h,
            row_i=ri,
            col_i=ci,
            n_rows=n_rows,
            n_cols=n_cols,
            table_w=table_w,
            table_h=table_h,
            text_a=slot_text.get(a, ""),
            text_b=slot_text.get(b, ""),
            span_boxes=spans,
            prh_boxes=prhs,
        )
        if box_supported_only and feats[idx_span_same] < 0.5 and feats[idx_prh_same] < 0.5:
            continue
        X.append(feats)
        y.append(label)
    return X, y


class _UnionFind:
    def __init__(self, items: Iterable[Cell]):
        self.parent = {x: x for x in items}

    def find(self, x: Cell) -> Cell:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: Cell, b: Cell) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def components_to_cells(
    n_rows: int,
    n_cols: int,
    edges: Sequence[Tuple[Cell, Cell]],
) -> Tuple[List[List[Cell]], int]:
    """Union edges, keep solid rectangles; leftovers stay 1x1. Returns groups + n_merged."""
    slots = [(r, c) for r in range(n_rows) for c in range(n_cols)]
    uf = _UnionFind(slots)
    for a, b in edges:
        uf.union(a, b)
    groups: Dict[Cell, List[Cell]] = {}
    for s in slots:
        groups.setdefault(uf.find(s), []).append(s)
    cells: List[List[Cell]] = []
    claimed: set = set()
    n_merged = 0
    for members in groups.values():
        free = [m for m in members if m not in claimed]
        if len(free) <= 1:
            continue
        rect = _largest_solid_rect(free) if not set(free) == set(_bounding_rect(free)) else list(_bounding_rect(free))
        if len(rect) <= 1:
            continue
        claimed.update(rect)
        cells.append(sorted(rect))
        n_merged += 1
    for r in range(n_rows):
        for c in range(n_cols):
            if (r, c) not in claimed:
                cells.append([(r, c)])
    cells.sort(key=lambda g: (g[0][0], g[0][1]))
    return cells, n_merged


def predict_merge_edges(
    grid: Sequence[Sequence[Sequence[float]]],
    words: Sequence[dict],
    span_boxes: Sequence[dict],
    prh_boxes: Sequence[dict],
    model: MergeModel,
    *,
    require_box_support: bool = False,
) -> List[Tuple[Cell, Cell]]:
    """If ``require_box_support``, only edges where the same span or PRH box
    covers both slots (fills solid-rect leftovers; blocks free-form fakes)."""
    n_rows, n_cols = len(grid), len(grid[0])
    slot_text = _grid_slot_text(grid, words)
    table_w, table_h = _table_scale(grid)
    feats: List[List[float]] = []
    pairs: List[Tuple[Cell, Cell]] = []
    # Indices into FEATURE_NAMES
    idx_span_same = FEATURE_NAMES.index("span_same_box")
    idx_prh_same = FEATURE_NAMES.index("prh_same_box")
    idx_conflict = FEATURE_NAMES.index("text_conflict")
    for a, b, is_h, ri, ci in iter_neighbor_pairs(n_rows, n_cols):
        feat = pair_features(
            grid[a[0]][a[1]],
            grid[b[0]][b[1]],
            is_horizontal=is_h,
            row_i=ri,
            col_i=ci,
            n_rows=n_rows,
            n_cols=n_cols,
            table_w=table_w,
            table_h=table_h,
            text_a=slot_text.get(a, ""),
            text_b=slot_text.get(b, ""),
            span_boxes=span_boxes,
            prh_boxes=prh_boxes,
        )
        if require_box_support and feat[idx_span_same] < 0.5 and feat[idx_prh_same] < 0.5:
            continue
        if require_box_support and feat[idx_conflict] >= 0.5:
            continue
        feats.append(feat)
        pairs.append((a, b))
    if not feats:
        return []
    probs = model.predict_proba(np.asarray(feats, dtype=np.float64))
    return [pair for pair, p in zip(pairs, probs) if p >= model.threshold]


def apply_learned_merge(
    grid: Sequence[Sequence[Sequence[float]]],
    words: Sequence[dict],
    span_boxes: Sequence[dict],
    prh_boxes: Sequence[dict],
    model: MergeModel,
) -> Tuple[List[dict], int]:
    """Return cell dicts (row_nums/column_nums/is_projected_row_header) and merge count."""
    edges = predict_merge_edges(grid, words, span_boxes, prh_boxes, model)
    groups, n_merged = components_to_cells(len(grid), len(grid[0]), edges)
    cells: List[dict] = []
    for group in groups:
        rows = sorted({r for r, _ in group})
        cols = sorted({c for _, c in group})
        # PRH-like: full-width single-row span with strong PRH cover
        is_prh = False
        if len(rows) == 1 and len(cols) == len(grid[0]) and len(cols) > 1:
            slot = grid[rows[0]][cols[0]]
            if any(iob(slot, p["bbox"]) >= 0.5 for p in prh_boxes):
                is_prh = True
        cells.append(
            {
                "row_nums": rows,
                "column_nums": cols,
                "is_projected_row_header": is_prh,
            }
        )
    return cells, n_merged


def hybrid_add_merges(
    cells: List[dict],
    grid: Sequence[Sequence[Sequence[float]]],
    words: Sequence[dict],
    span_boxes: Sequence[dict],
    prh_boxes: Sequence[dict],
    model: MergeModel,
    *,
    require_box_support: bool = False,
) -> Tuple[List[dict], int]:
    """Keep hard-span cells; only merge leftover 1x1 neighbors the classifier accepts.

    This raises recall on missed spans without undoing high-precision YOLO spans.
    Set ``require_box_support`` to only add edges covered by the same YOLO
    span/PRH box (safer; little recall left after hard decode).
    """
    claimed: set = set()
    kept: List[dict] = []
    for cell in cells:
        slots = [(r, c) for r in cell["row_nums"] for c in cell["column_nums"]]
        if len(slots) > 1:
            claimed.update(slots)
            kept.append(cell)

    free = [
        (r, c)
        for r in range(len(grid))
        for c in range(len(grid[0]))
        if (r, c) not in claimed
    ]
    free_set = set(free)
    edges = predict_merge_edges(
        grid,
        words,
        span_boxes,
        prh_boxes,
        model,
        require_box_support=require_box_support,
    )
    edges = [(a, b) for a, b in edges if a in free_set and b in free_set]
    if not free:
        return cells, 0

    # Restrict union-find to free slots only.
    uf = _UnionFind(free)
    for a, b in edges:
        uf.union(a, b)
    groups: Dict[Cell, List[Cell]] = {}
    for s in free:
        groups.setdefault(uf.find(s), []).append(s)

    added = 0
    for members in groups.values():
        if len(members) <= 1:
            kept.append(
                {
                    "row_nums": [members[0][0]],
                    "column_nums": [members[0][1]],
                    "is_projected_row_header": False,
                }
            )
            continue
        rect = (
            list(_bounding_rect(members))
            if set(members) == set(_bounding_rect(members))
            else _largest_solid_rect(members)
        )
        if len(rect) <= 1:
            for r, c in members:
                kept.append(
                    {"row_nums": [r], "column_nums": [c], "is_projected_row_header": False}
                )
            continue
        used = set(rect)
        rows = sorted({r for r, _ in rect})
        cols = sorted({c for _, c in rect})
        is_prh = False
        if len(rows) == 1 and len(cols) == len(grid[0]) and len(cols) > 1:
            slot = grid[rows[0]][cols[0]]
            if any(iob(slot, p["bbox"]) >= 0.5 for p in prh_boxes):
                is_prh = True
        kept.append(
            {
                "row_nums": rows,
                "column_nums": cols,
                "is_projected_row_header": is_prh,
            }
        )
        added += 1
        for r, c in members:
            if (r, c) not in used:
                kept.append(
                    {"row_nums": [r], "column_nums": [c], "is_projected_row_header": False}
                )

    kept.sort(key=lambda c: (c["row_nums"][0], c["column_nums"][0]))
    return kept, added


def veto_hard_span_edges(
    cells: List[dict],
    grid: Sequence[Sequence[Sequence[float]]],
    words: Sequence[dict],
    span_boxes: Sequence[dict],
    prh_boxes: Sequence[dict],
    model: MergeModel,
    *,
    veto_threshold: Optional[float] = None,
) -> Tuple[List[dict], int]:
    """Split a hard span when every internal neighbor edge scores below veto_threshold.

    Cuts fake spans that YOLO proposed but the merge model rejects.
    """
    thr = model.threshold if veto_threshold is None else float(veto_threshold)
    slot_text = _grid_slot_text(grid, words)
    table_w, table_h = _table_scale(grid)
    n_rows, n_cols = len(grid), len(grid[0])
    out: List[dict] = []
    n_veto = 0
    for cell in cells:
        rows = cell["row_nums"]
        cols = cell["column_nums"]
        if len(rows) * len(cols) <= 1:
            out.append(cell)
            continue
        feats: List[List[float]] = []
        for r in rows:
            for c in cols:
                if c + 1 in cols:
                    a, b = (r, c), (r, c + 1)
                    feats.append(
                        pair_features(
                            grid[a[0]][a[1]],
                            grid[b[0]][b[1]],
                            is_horizontal=True,
                            row_i=r,
                            col_i=c,
                            n_rows=n_rows,
                            n_cols=n_cols,
                            table_w=table_w,
                            table_h=table_h,
                            text_a=slot_text.get(a, ""),
                            text_b=slot_text.get(b, ""),
                            span_boxes=span_boxes,
                            prh_boxes=prh_boxes,
                        )
                    )
                if r + 1 in rows:
                    a, b = (r, c), (r + 1, c)
                    feats.append(
                        pair_features(
                            grid[a[0]][a[1]],
                            grid[b[0]][b[1]],
                            is_horizontal=False,
                            row_i=r,
                            col_i=c,
                            n_rows=n_rows,
                            n_cols=n_cols,
                            table_w=table_w,
                            table_h=table_h,
                            text_a=slot_text.get(a, ""),
                            text_b=slot_text.get(b, ""),
                            span_boxes=span_boxes,
                            prh_boxes=prh_boxes,
                        )
                    )
        if not feats:
            out.append(cell)
            continue
        probs = model.predict_proba(np.asarray(feats, dtype=np.float64))
        if float(np.mean(probs)) >= thr:
            out.append(cell)
            continue
        # Reject fake span: explode to 1x1.
        n_veto += 1
        for r in rows:
            for c in cols:
                out.append(
                    {
                        "row_nums": [r],
                        "column_nums": [c],
                        "is_projected_row_header": False,
                    }
                )
    out.sort(key=lambda c: (c["row_nums"][0], c["column_nums"][0]))
    return out, n_veto
