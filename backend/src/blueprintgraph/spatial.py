"""A grid index for finding nearby walls and points without comparing every pair.

Snapping, junctions and doorways all ask, for each wall or wall end, which
other walls or ends lie close by. Checking every other one costs walls times walls,
which starts to show once a plan has a few hundred walls. A Grid sorts each
item's bounding box into square cells, so a question about one small area only
looks at the items in the cells that area covers.

The grid only narrows the search: callers still run their exact tests on what
it returns. Results come back in the order the items were added, so a loop over
them visits items in the same order as a loop over the whole list, and ties are
broken the same way.

Pure Python, like geometry.py.
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Iterable, Iterator

from blueprintgraph.models import Point, Wall

Box = tuple[float, float, float, float]  # x0, y0, x1, y1


def box_around(points: Iterable[Point], margin: float = 0.0) -> Box:
    """The smallest box holding 'points', grown by 'margin' on every side."""

    xs, ys = zip(*((p.x, p.y) for p in points), strict=True)

    return min(xs) - margin, min(ys) - margin, max(xs) + margin, max(ys) + margin


def wall_box(wall: Wall, margin: float = 0.0) -> Box:
    """The box around a wall's centerline, grown by 'margin'."""

    return box_around((wall.start, wall.end), margin)


def _overlap(a: Box, b: Box) -> bool:
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


class Grid:
    """Boxes bucketed by the square cells they cover."""

    def __init__(self, cell: float) -> None:
        self.cell = max(cell, 1.0)
        self._boxes: list[Box] = []
        self._cells: dict[tuple[int, int], list[int]] = defaultdict(list)

    @classmethod
    def of(cls, boxes: Iterable[Box], reach: float) -> Grid:
        """A grid holding 'boxes', for queries that look up to 'reach' around a point or box.

        Cells are as big as the typical box or 'reach', whichever is larger, so
        an item covers few cells and a query looks at few cells.
        """

        boxes = list(boxes)
        typical = statistics.median(max(b[2] - b[0], b[3] - b[1]) for b in boxes) if boxes else 0.0
        grid = cls(max(typical, reach))

        for box in boxes:
            grid.add(box)

        return grid

    def _keys(self, box: Box) -> Iterator[tuple[int, int]]:
        x0, y0, x1, y1 = (math.floor(v / self.cell) for v in box)

        for i in range(x0, x1 + 1):
            for j in range(y0, y1 + 1):
                yield i, j

    def add(self, box: Box) -> int:
        """Add a box; returns its index, counting from 0 in the order added."""

        index = len(self._boxes)
        self._boxes.append(box)

        for key in self._keys(box):
            self._cells[key].append(index)

        return index

    def near(self, box: Box) -> list[int]:
        """The indices of the boxes that overlap 'box', in the order they were added."""

        found: set[int] = set()

        for key in self._keys(box):
            found.update(self._cells.get(key, ()))

        return sorted(i for i in found if _overlap(self._boxes[i], box))
