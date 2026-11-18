"""Grid Table Similarity (GriTS): topology, content, and location.

Follows the Table Transformer reference (Smock et al., 2023): each table is a
grid with one entry per (row, column) slot, the two grids are aligned with the
factored 2D most-similar-substructures approximation, and the summed reward
of the aligned slots gives precision, recall, and F-score.

Cells use the decoder format: ``row_nums``, ``column_nums``, ``bbox``, ``text``.
"""
from __future__ import annotations

from difflib import SequenceMatcher
from typing import Dict, List, Sequence, Tuple

import numpy as np


def _fscore(tp: float, num_true: int, num_pos: int) -> Tuple[float, float, float]:
    precision = tp / num_pos if num_pos > 0 else 1.0
    recall = tp / num_true if num_true > 0 else 1.0
    f = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return f, precision, recall


def _grid_shape(cells: List[dict]) -> Tuple[int, int]:
    rows = max((max(c["row_nums"]) for c in cells), default=-1) + 1
    cols = max((max(c["column_nums"]) for c in cells), default=-1) + 1
    return rows, cols


def _grid(cells: List[dict], value) -> list:
    rows, cols = _grid_shape(cells)
    grid = [[None] * cols for _ in range(rows)]
    for cell in cells:
        for r in cell["row_nums"]:
            for c in cell["column_nums"]:
                grid[r][c] = value(cell, r, c)
    return grid


def _relspan(cell: dict, r: int, c: int) -> List[float]:
    r0, r1 = min(cell["row_nums"]), max(cell["row_nums"]) + 1
    c0, c1 = min(cell["column_nums"]), max(cell["column_nums"]) + 1
    return [c0 - c, r0 - r, c1 - c, r1 - r]


def _box_array(grid: list) -> np.ndarray:
    return np.array(
        [[b if b is not None else [0.0, 0.0, 0.0, 0.0] for b in row] for row in grid],
        dtype=float,
    ).reshape(len(grid), len(grid[0]) if grid else 0, 4)


def _iou_rewards(true_boxes: np.ndarray, pred_boxes: np.ndarray) -> np.ndarray:
    t = true_boxes[:, :, None, None, :]
    p = pred_boxes[None, None, :, :, :]
    iw = np.clip(np.minimum(t[..., 2], p[..., 2]) - np.maximum(t[..., 0], p[..., 0]), 0, None)
    ih = np.clip(np.minimum(t[..., 3], p[..., 3]) - np.maximum(t[..., 1], p[..., 1]), 0, None)
    inter = iw * ih
    area_t = np.clip(t[..., 2] - t[..., 0], 0, None) * np.clip(t[..., 3] - t[..., 1], 0, None)
    area_p = np.clip(p[..., 2] - p[..., 0], 0, None) * np.clip(p[..., 3] - p[..., 1], 0, None)
    union = area_t + area_p - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1.0), 0.0)


def lcs_similarity(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    matcher = SequenceMatcher(None, a, b)
    lcs = sum(block.size for block in matcher.get_matching_blocks())
    return 2 * lcs / (len(a) + len(b))


def _text_rewards(true_grid: list, pred_grid: list) -> np.ndarray:
    rt, ct = len(true_grid), len(true_grid[0])
    rp, cp = len(pred_grid), len(pred_grid[0])
    out = np.zeros((rt, ct, rp, cp))
    cache: Dict[Tuple[str, str], float] = {}
    for tr in range(rt):
        for tc in range(ct):
            a = true_grid[tr][tc] or ""
            for pr in range(rp):
                for pc in range(cp):
                    b = pred_grid[pr][pc] or ""
                    key = (a, b)
                    if key not in cache:
                        cache[key] = lcs_similarity(a, b)
                    out[tr, tc, pr, pc] = cache[key]
    return out


def _align_score(rewards: List[List[float]]) -> float:
    n2 = len(rewards[0]) if rewards else 0
    prev = [0.0] * (n2 + 1)
    for row in rewards:
        cur = [0.0] * (n2 + 1)
        for j in range(1, n2 + 1):
            diag = prev[j - 1] + row[j - 1]
            left = cur[j - 1]
            up = prev[j]
            cur[j] = diag if diag >= left and diag >= up else (left if left >= up else up)
        prev = cur
    return prev[n2]


def _align_traceback(rewards: Sequence[Sequence[float]]) -> Tuple[List[int], List[int], float]:
    n1 = len(rewards)
    n2 = len(rewards[0]) if n1 else 0
    scores = [[0.0] * (n2 + 1) for _ in range(n1 + 1)]
    ptr = [[0] * (n2 + 1) for _ in range(n1 + 1)]
    for j in range(1, n2 + 1):
        ptr[0][j] = -1
    for i in range(1, n1 + 1):
        ptr[i][0] = 1
    for i in range(1, n1 + 1):
        for j in range(1, n2 + 1):
            diag = scores[i - 1][j - 1] + rewards[i - 1][j - 1]
            left = scores[i][j - 1]
            up = scores[i - 1][j]
            best = max(diag, left, up)
            scores[i][j] = best
            ptr[i][j] = 0 if diag == best else (-1 if left == best else 1)
    i, j = n1, n2
    aligned1: List[int] = []
    aligned2: List[int] = []
    while i > 0 or j > 0:
        p = ptr[i][j]
        if p == -1:
            j -= 1
        elif p == 1:
            i -= 1
        else:
            i -= 1
            j -= 1
            aligned1.append(i)
            aligned2.append(j)
    return aligned1[::-1], aligned2[::-1], scores[n1][n2]


def factored_2dmss(rewards: np.ndarray) -> Tuple[float, float, float, float]:
    """``rewards[tr, tc, pr, pc]`` -> (fscore, precision, recall, upper bound)."""
    rt, ct, rp, cp = rewards.shape
    row_outer = [[_align_score(rewards[tr, :, pr, :].tolist()) for pr in range(rp)] for tr in range(rt)]
    true_rows, pred_rows, row_score = _align_traceback(row_outer)
    transposed = rewards.transpose(1, 0, 3, 2)
    col_outer = [[_align_score(transposed[tc, :, pc, :].tolist()) for pc in range(cp)] for tc in range(ct)]
    true_cols, pred_cols, col_score = _align_traceback(col_outer)

    num_true, num_pos = rt * ct, rp * cp
    upper, _, _ = _fscore(min(row_score, col_score), num_true, num_pos)
    tp = 0.0
    for tr, pr in zip(true_rows, pred_rows):
        for tc, pc in zip(true_cols, pred_cols):
            tp += float(rewards[tr, tc, pr, pc])
    f, precision, recall = _fscore(tp, num_true, num_pos)
    return f, precision, recall, upper


def grits(true_cells: List[dict], pred_cells: List[dict], *, content: bool = True) -> Dict[str, float]:
    if not true_cells or not pred_cells:
        value = 1.0 if not true_cells and not pred_cells else 0.0
        keys = ["grits_top", "grits_loc"] + (["grits_con"] if content else [])
        return {k: value for k in keys}

    out: Dict[str, float] = {}
    top = _iou_rewards(_box_array(_grid(true_cells, _relspan)), _box_array(_grid(pred_cells, _relspan)))
    out["grits_top"], out["grits_top_precision"], out["grits_top_recall"], _ = factored_2dmss(top)

    loc = _iou_rewards(
        _box_array(_grid(true_cells, lambda cell, r, c: cell["bbox"])),
        _box_array(_grid(pred_cells, lambda cell, r, c: cell["bbox"])),
    )
    out["grits_loc"], out["grits_loc_precision"], out["grits_loc_recall"], _ = factored_2dmss(loc)

    if content:
        con = _text_rewards(
            _grid(true_cells, lambda cell, r, c: cell.get("text", "")),
            _grid(pred_cells, lambda cell, r, c: cell.get("text", "")),
        )
        out["grits_con"], out["grits_con_precision"], out["grits_con_recall"], _ = factored_2dmss(con)
    return out
