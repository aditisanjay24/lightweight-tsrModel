"""Minimal PyMuPDF ``fitz.Rect`` stand-in for TATR postprocess.

Avoids importing ``fitz`` (blocked on this machine). Geometry matches the
methods ``src/tatr/postprocess.py`` actually calls.
"""
from __future__ import annotations

from typing import Iterable, Sequence, Union

Number = Union[int, float]
BoxLike = Union["Rect", Sequence[Number], Iterable[Number]]


class Rect:
    def __init__(self, *args):
        self._empty = False
        if len(args) == 0:
            self.x0 = self.y0 = self.x1 = self.y1 = 0.0
            self._empty = True
            return
        if len(args) == 1:
            value = args[0]
            if isinstance(value, Rect):
                self.x0, self.y0, self.x1, self.y1 = value.x0, value.y0, value.x1, value.y1
                self._empty = value._empty
                return
            coords = list(value)
            if len(coords) != 4:
                raise TypeError(f"Rect expected 4 coordinates, got {len(coords)}")
            self.x0, self.y0, self.x1, self.y1 = (float(c) for c in coords)
            return
        if len(args) == 4:
            self.x0, self.y0, self.x1, self.y1 = (float(c) for c in args)
            return
        raise TypeError(f"Rect() takes 0, 1, or 4 arguments, got {len(args)}")

    def get_area(self) -> float:
        if self._empty:
            return 0.0
        return max(0.0, self.x1 - self.x0) * max(0.0, self.y1 - self.y0)

    def intersect(self, other: BoxLike) -> "Rect":
        other = other if isinstance(other, Rect) else Rect(other)
        if self._empty or other._empty:
            return Rect()
        x0 = max(self.x0, other.x0)
        y0 = max(self.y0, other.y0)
        x1 = min(self.x1, other.x1)
        y1 = min(self.y1, other.y1)
        if x1 <= x0 or y1 <= y0:
            return Rect()
        return Rect(x0, y0, x1, y1)

    def include_rect(self, other: BoxLike) -> "Rect":
        other = other if isinstance(other, Rect) else Rect(other)
        if other._empty:
            return self
        if self._empty:
            self.x0, self.y0, self.x1, self.y1 = other.x0, other.y0, other.x1, other.y1
            self._empty = False
            return self
        self.x0 = min(self.x0, other.x0)
        self.y0 = min(self.y0, other.y0)
        self.x1 = max(self.x1, other.x1)
        self.y1 = max(self.y1, other.y1)
        return self

    def __getitem__(self, index: int) -> float:
        return (self.x0, self.y0, self.x1, self.y1)[index]

    def __iter__(self):
        yield self.x0
        yield self.y0
        yield self.x1
        yield self.y1

    def __len__(self) -> int:
        return 4
