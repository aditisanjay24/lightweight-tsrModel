"""Shared TEDS / GriTS / span scoring and simple/complex/all summaries."""
from __future__ import annotations

import statistics
from typing import Dict, List

from src.eval.grits import grits
from src.eval.spans import span_scores
from src.eval.teds import TEDS
from src.pubtables.structure import assign_words, decode_structure, structure_to_html

METRICS = ("teds", "teds_struct", "grits_top", "grits_con", "grits_loc")
SPAN_COUNTS = ("spans_true", "spans_pred", "spans_matched")


def decode_with_words(objects: List[dict], words: List[dict], **decode_kw) -> dict:
    structure = decode_structure(objects, words=words, **decode_kw)
    assign_words(structure["cells"], words)
    return structure


def score_structures(
    pred: dict,
    true: dict,
    teds_full: TEDS,
    teds_struct: TEDS,
) -> Dict[str, float]:
    out = {
        "teds": teds_full.evaluate(structure_to_html(pred), structure_to_html(true)),
        "teds_struct": teds_struct.evaluate(
            structure_to_html(pred, with_text=False),
            structure_to_html(true, with_text=False),
        ),
    }
    g = grits(true["cells"], pred["cells"])
    out.update({k: g[k] for k in ("grits_top", "grits_con", "grits_loc")})
    out.update(span_scores(true["cells"], pred["cells"]))
    return out


def summarize(rows: List[dict]) -> dict:
    if not rows:
        return {"tables": 0}
    means = {m: round(statistics.mean(r[m] for r in rows), 4) for m in METRICS}
    counts = {k: sum(r[k] for r in rows) for k in SPAN_COUNTS}
    precision = counts["spans_matched"] / counts["spans_pred"] if counts["spans_pred"] else 1.0
    recall = counts["spans_matched"] / counts["spans_true"] if counts["spans_true"] else 1.0
    return {
        "tables": len(rows),
        **means,
        "span_precision": round(precision, 4),
        "span_recall": round(recall, 4),
        **counts,
    }


def group_summary(per_table: List[dict]) -> dict:
    simple = [r for r in per_table if not r["complex"]]
    complex_rows = [r for r in per_table if r["complex"]]
    return {
        "simple": summarize(simple),
        "complex": summarize(complex_rows),
        "all": summarize(per_table),
    }
