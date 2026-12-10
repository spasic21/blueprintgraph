"""Plane geometry for points, segments and walls, shared by every stage.

Pure Python: no OpenCV or NumPy, so the models, export and evaluation code can
use it without the detection dependencies.

Two kinds of direction are used, and they are not interchangeable:
- Axes.of() gives a line's orientation, normalized to [0, 180) degrees, so a
  segment and its reverse share the same axes. Use it to compare lines.
- direction() gives the unit vector from a segment's start to its end. Use it
  when which end is which matters (an opening along its wall, a free end).
"""

from __future__ import annotations

import math
from typing import NamedTuple

from blueprintgraph.models import Opening, Point, Wall

Segment = tuple[Point, Point]


def angle_degrees(start: Point, end: Point) -> float:
    """Orientation of a segment, normalized to [0, 180) degrees."""

    dx = end.x - start.x
    dy = end.y - start.y
    angle = math.degrees(math.atan2(dy, dx)) % 180

    return 0.0 if angle >= 180 else angle


def length(start: Point, end: Point) -> float:
    """Euclidean length of a segment."""

    return math.hypot(end.x - start.x, end.y - start.y)


def angle_difference(a: float, b: float) -> float:
    """Smallest angle between two orientations in [0, 180), result in [0, 90]."""

    diff = abs(a - b) % 180

    return min(diff, 180 - diff)


def distance(a: Point, b: Point) -> float:
    """Euclidean distance between two points."""

    return math.hypot(a.x - b.x, a.y - b.y)


def direction(start: Point, end: Point) -> tuple[float, float]:
    """Unit vector pointing from 'start' to 'end'."""

    span = math.hypot(end.x - start.x, end.y - start.y)

    return (end.x - start.x) / span, (end.y - start.y) / span


class Axes(NamedTuple):
    """Unit vectors along a line (dx, dy) and across it (nx, ny).

    Positions are measured as 'along' (t) and 'across' (s) coordinates, so a
    line parallel to the axes has one 'across' value however it is tilted.
    """

    dx: float
    dy: float
    nx: float
    ny: float

    @classmethod
    def of(cls, start: Point, end: Point) -> Axes:
        """Axes for the line through two points, oriented by angle_degrees()."""

        theta = math.radians(angle_degrees(start, end))
        dx, dy = math.cos(theta), math.sin(theta)

        return cls(dx, dy, -dy, dx)

    @classmethod
    def of_wall(cls, wall: Wall) -> Axes:
        return cls.of(wall.start, wall.end)

    def along(self, p: Point) -> float:
        """Coordinate of 'p' along the line: the dot product with (dx, dy)."""

        return p.x * self.dx + p.y * self.dy

    def across(self, p: Point) -> float:
        """Coordinate of 'p' across the line: the dot product with (nx, ny)."""

        return p.x * self.nx + p.y * self.ny

    def point(self, t: float, s: float) -> Point:
        """The point 't' along and 's' across."""

        return Point(x=t * self.dx + s * self.nx, y=t * self.dy + s * self.ny)


def span(wall: Wall, axes: Axes) -> tuple[float, float, float]:
    """A wall's extent along 'axes' (low, high) and its centerline's offset across them."""

    a = axes.along(wall.start)
    b = axes.along(wall.end)
    across = ((wall.start.x + wall.end.x) * axes.nx + (wall.start.y + wall.end.y) * axes.ny) / 2

    return min(a, b), max(a, b), across


def crossing(a: Wall, b: Wall, min_angle: float = 20.0) -> Point | None:
    """Where the centerlines of two walls cross, extended as far as needed.

    Returns None when the walls are within 'min_angle' degrees of parallel:
    their lines meet far away or not at all, and joining pieces of the same
    line is bridge_windows()'s job.
    """

    ax, ay = a.end.x - a.start.x, a.end.y - a.start.y
    bx, by = b.end.x - b.start.x, b.end.y - b.start.y
    cross = ax * by - ay * bx

    if abs(cross) < math.sin(math.radians(min_angle)) * math.hypot(ax, ay) * math.hypot(bx, by):
        return None

    t = ((b.start.x - a.start.x) * by - (b.start.y - a.start.y) * bx) / cross

    return Point(x=a.start.x + t * ax, y=a.start.y + t * ay)


def beyond(wall: Wall, p: Point) -> float:
    """How far 'p' lies past either end of a wall, measured along it (0 if alongside it)."""

    dx, dy = wall.end.x - wall.start.x, wall.end.y - wall.start.y
    span = math.hypot(dx, dy)
    along = ((p.x - wall.start.x) * dx + (p.y - wall.start.y) * dy) / span

    return max(-along, 0.0, along - span)


def distance_to_wall(p: Point, wall: Wall) -> float:
    """Distance from a point to a wall's centerline segment."""

    dx, dy = wall.end.x - wall.start.x, wall.end.y - wall.start.y
    span2 = dx * dx + dy * dy
    t = ((p.x - wall.start.x) * dx + (p.y - wall.start.y) * dy) / span2
    t = min(max(t, 0.0), 1.0)

    return math.hypot(p.x - (wall.start.x + t * dx), p.y - (wall.start.y + t * dy))


def opening_direction(opening: Opening, wall: Wall) -> tuple[float, float]:
    """The unit direction a door or window runs in: along 'wall', or square to it if `across_wall`."""

    ux, uy = direction(wall.start, wall.end)

    return (-uy, ux) if opening.across_wall else (ux, uy)


def opening_ends(opening: Opening, wall: Wall) -> tuple[Point, Point]:
    """The two ends of a door or window: 'width_px' long, centered on its position, in opening_direction()."""

    ux, uy = opening_direction(opening, wall)
    half = opening.width_px / 2

    return (
        Point(x=opening.position.x - half * ux, y=opening.position.y - half * uy),
        Point(x=opening.position.x + half * ux, y=opening.position.y + half * uy),
    )


def contains(polygon: list[Point], p: Point) -> bool:
    """Whether 'p' lies inside 'polygon' (even-odd rule; points exactly on an edge may go either way)."""

    inside = False
    j = len(polygon) - 1

    for i in range(len(polygon)):
        a, b = polygon[i], polygon[j]

        if (a.y > p.y) != (b.y > p.y):
            x = a.x + (p.y - a.y) * (b.x - a.x) / (b.y - a.y)

            if p.x < x:
                inside = not inside

        j = i

    return inside
