"""Spanning-cell precision and recall.

A spanning cell is any decoded cell that covers more than one grid slot. A
predicted span is correct only when it covers exactly the same rows and
columns as a ground-truth span.
"""
from __future__ import annotations

from typing import Dict, List


def _span_keys(cells: List[dict]) -> set:
    return {
        (tuple(c["row_nums"]), tuple(c["column_nums"]))
        for c in cells
        if len(c["row_nums"]) * len(c["column_nums"]) > 1
    }


def span_scores(true_cells: List[dict], pred_cells: List[dict]) -> Dict[str, float]:
    true_spans, pred_spans = _span_keys(true_cells), _span_keys(pred_cells)
    matched = len(true_spans & pred_spans)
    precision = matched / len(pred_spans) if pred_spans else 1.0
    recall = matched / len(true_spans) if true_spans else 1.0
    f = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return {
        "span_precision": precision,
        "span_recall": recall,
        "span_f1": f,
        "spans_true": len(true_spans),
        "spans_pred": len(pred_spans),
        "spans_matched": matched,
    }
