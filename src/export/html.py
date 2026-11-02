"""Export structured tables to HTML."""
from __future__ import annotations

import html
from typing import List


def _cell_at(cells: List[dict], row: int, col: int):
    for cell in cells:
        if int(cell.get("row", -1)) == row and int(cell.get("col", -1)) == col:
            return cell
    return None


def table_to_html(table: dict, table_index: int = 0) -> str:
    cells = table.get("cells", [])
    if not cells:
        return f"<table id=\"table-{table_index}\"></table>"

    n_rows = int(table.get("grid", {}).get("rows", 0))
    n_cols = int(table.get("grid", {}).get("cols", 0))
    if n_rows <= 0 or n_cols <= 0:
        n_rows = max(int(c.get("row", 0)) + int(c.get("rowspan", 1)) for c in cells)
        n_cols = max(int(c.get("col", 0)) + int(c.get("colspan", 1)) for c in cells)

    covered: set[tuple[int, int]] = set()
    rows_html: List[str] = []

    for row in range(n_rows):
        cells_html: List[str] = []
        for col in range(n_cols):
            if (row, col) in covered:
                continue
            cell = _cell_at(cells, row, col)
            if cell is None:
                # Keep column alignment when a slot has no cell object.
                cells_html.append('      <td data-empty="true"></td>')
                covered.add((row, col))
                continue

            rowspan = int(cell.get("rowspan", 1))
            colspan = int(cell.get("colspan", 1))
            for r in range(row, row + rowspan):
                for c in range(col, col + colspan):
                    covered.add((r, c))

            tag = "th" if cell.get("is_header") else "td"
            text = html.escape(cell.get("text", "") or "")
            attrs = []
            if rowspan > 1:
                attrs.append(f'rowspan="{rowspan}"')
            if colspan > 1:
                attrs.append(f'colspan="{colspan}"')
            if cell.get("is_empty") or not text.strip():
                attrs.append('data-empty="true"')
            attr_str = (" " + " ".join(attrs)) if attrs else ""
            cells_html.append(f"      <{tag}{attr_str}>{text}</{tag}>")

        if cells_html:
            rows_html.append("    <tr>\n" + "\n".join(cells_html) + "\n    </tr>")

    body = "\n".join(rows_html)
    return (
        f"<table id=\"table-{table_index}\" border=\"1\" cellspacing=\"0\" cellpadding=\"4\">\n"
        f"{body}\n"
        f"</table>"
    )


def document_html(tables: List[dict], title: str = "Table Structure Recognition") -> str:
    parts = [
        "<!DOCTYPE html>",
        "<html>",
        "<head>",
        f"  <meta charset=\"utf-8\"><title>{html.escape(title)}</title>",
        "  <style>table{border-collapse:collapse;font-family:sans-serif;font-size:14px}"
        "td,th{border:1px solid #ccc;padding:6px 10px;vertical-align:top}"
        "th{background:#f0f4f8;font-weight:600}"
        "td[data-empty=\"true\"]{background:#fafafa;color:#999}</style>",
        "</head>",
        "<body>",
    ]
    for i, table in enumerate(tables):
        parts.append(f"  <h2>Table {i + 1}</h2>")
        parts.append("  " + table_to_html(table, i).replace("\n", "\n  "))
    parts.extend(["</body>", "</html>"])
    return "\n".join(parts)
