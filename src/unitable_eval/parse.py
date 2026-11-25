"""Turn UniTable HTML structure tokens into our decoder cell dict."""
from __future__ import annotations

import re
from typing import List, Sequence, Tuple

_ROWSPAN = re.compile(r'rowspan="(\d+)"')
_COLSPAN = re.compile(r'colspan="(\d+)"')
_CELL_CLOSE = frozenset(("></td>", ">[]</td>", "<td></td>", "<td>[]</td>"))


def tokens_to_html(tokens: Sequence[str]) -> str:
    """Join UniTable structure tokens the way their S-TEDS eval does."""
    inner = "".join(tokens).replace("[]", "")
    return f"<html><body><table>{inner}</table></body></html>"


def empty_structure() -> dict:
    return {
        "num_rows": 0,
        "num_cols": 0,
        "cells": [],
        "header_rows": [],
        "placed_spans": 0,
        "dropped_spans": 0,
    }


def html_tokens_to_structure(
    tokens: Sequence[str], image_size: Tuple[int, int]
) -> dict:
    width, height = image_size
    occupied = set()
    cells: List[dict] = []
    header_rows = set()
    in_thead = False
    row = 0
    col = 0
    pending_rs = 1
    pending_cs = 1

    def place(rs: int, cs: int) -> None:
        nonlocal col
        rs = max(1, rs)
        cs = max(1, cs)
        while (row, col) in occupied:
            col += 1
        for dr in range(rs):
            for dc in range(cs):
                occupied.add((row + dr, col + dc))
        cells.append(
            {
                "row_nums": list(range(row, row + rs)),
                "column_nums": list(range(col, col + cs)),
                "is_projected_row_header": False,
                "is_header": in_thead,
                "text": "",
            }
        )
        if in_thead:
            header_rows.update(range(row, row + rs))
        col += cs

    for tag in tokens:
        if tag == "<thead>":
            in_thead = True
        elif tag == "</thead>":
            in_thead = False
        elif tag in ("<tbody>", "</tbody>"):
            continue
        elif tag == "<tr>":
            col = 0
            pending_rs = 1
            pending_cs = 1
        elif tag == "</tr>":
            row += 1
        elif tag == "<td":
            pending_rs = 1
            pending_cs = 1
        elif "rowspan=" in tag:
            match = _ROWSPAN.search(tag)
            if match:
                pending_rs = int(match.group(1))
        elif "colspan=" in tag:
            match = _COLSPAN.search(tag)
            if match:
                pending_cs = int(match.group(1))
        elif tag in _CELL_CLOSE:
            if tag in ("<td></td>", "<td>[]</td>"):
                pending_rs = 1
                pending_cs = 1
            place(pending_rs, pending_cs)
            pending_rs = 1
            pending_cs = 1

    if not cells:
        return empty_structure()

    n_rows = max(max(cell["row_nums"]) for cell in cells) + 1
    n_cols = max(max(cell["column_nums"]) for cell in cells) + 1
    placed = 0
    for cell in cells:
        r0, r1 = min(cell["row_nums"]), max(cell["row_nums"])
        c0, c1 = min(cell["column_nums"]), max(cell["column_nums"])
        cell["bbox"] = [
            c0 / n_cols * width,
            r0 / n_rows * height,
            (c1 + 1) / n_cols * width,
            (r1 + 1) / n_rows * height,
        ]
        if len(cell["row_nums"]) * len(cell["column_nums"]) > 1:
            placed += 1
    cells.sort(key=lambda c: (c["row_nums"][0], c["column_nums"][0]))
    return {
        "num_rows": n_rows,
        "num_cols": n_cols,
        "cells": cells,
        "header_rows": sorted(header_rows),
        "placed_spans": placed,
        "dropped_spans": 0,
    }
