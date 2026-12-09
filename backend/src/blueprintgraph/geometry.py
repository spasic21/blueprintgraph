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


def perpendicular_offset(start: Point, end: Point) -> float:
    """Signed distance from the origin to the segment's infinite line."""

    theta = math.radians(angle_degrees(start, end))
    mid_x = (start.x + end.x) / 2
    mid_y = (start.y + end.y) / 2

    return -mid_x * math.sin(theta) + mid_y * math.cos(theta)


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


def opening_ends(opening: Opening, wall: Wall) -> tuple[Point, Point]:
    """The two ends of a door or window: 'width_px' long, centered on its position, along 'wall'."""

    ux, uy = direction(wall.start, wall.end)
    half = opening.width_px / 2

    return (
        Point(x=opening.position.x - half * ux, y=opening.position.y - half * uy),
        Point(x=opening.position.x + half * ux, y=opening.position.y + half * uy),
    )


def _same_line(
    angle_a: float,
    offset_a: float,
    angle_b: float,
    offset_b: float,
    angle_tolerance: float,
    offset_tolerance: float,
) -> bool:
    """Whether two lines, given as (angle, offset), are the same line within tolerance."""

    if angle_difference(angle_a, angle_b) > angle_tolerance:
        return False

    # Lines near 0 and near 180 degrees are nearly parallel, but their normals
    # point in opposite directions, so their offsets have opposite signs.
    if abs(angle_a - angle_b) > 90:
        offset_b = -offset_b

    return abs(offset_a - offset_b) <= offset_tolerance


def group_collinear(
    segments: list[Segment],
    angle_tolerance: float = 2.0,
    offset_tolerance: float = 1.5,
) -> list[list[Segment]]:
    """Group segments that lie on the same infinite line.
    Each group is anchored by its longest segment, since long segments give the
    most reliable angle and offset. Segments are visited longest first, and each
    joins the first group whose anchor it matches, or starts a new group.
    """

    ordered = sorted(segments, key=lambda s: length(*s), reverse=True)

    anchors: list[tuple[float, float]] = []
    groups: list[list[Segment]] = []

    for segment in ordered:
        angle = angle_degrees(*segment)
        offset = perpendicular_offset(*segment)

        for (anchor_angle, anchor_offset), group in zip(anchors, groups, strict=True):
            if _same_line(
                anchor_angle,
                anchor_offset,
                angle,
                offset,
                angle_tolerance,
                offset_tolerance,
            ):
                group.append(segment)
                break
        else:
            anchors.append((angle, offset))
            groups.append([segment])

    return groups


def merge_collinear(group: list[Segment], max_gap: float) -> list[Segment]:
    """Merge a group of collinear segments into as few segments as possible"""

    if not group:
        return []

    anchor = max(group, key=lambda s: length(*s))
    axes = Axes.of(*anchor)
    nx, ny = axes.nx, axes.ny

    intervals: list[tuple[float, float]] = []
    weighted_s = 0.0
    total_length = 0.0

    for start, end in group:
        t1 = axes.along(start)
        t2 = axes.along(end)
        intervals.append((min(t1, t2), max(t1, t2)))

        mid_s = ((start.x + end.x) * nx + (start.y + end.y) * ny) / 2
        seg_length = length(start, end)
        weighted_s += mid_s * seg_length
        total_length += seg_length

    s = weighted_s / total_length if total_length else 0.0

    intervals.sort()
    merged: list[tuple[float, float]] = [intervals[0]]

    for low, high in intervals[1:]:
        last_low, last_high = merged[-1]

        if low - last_high <= max_gap:
            merged[-1] = (last_low, max(last_high, high))
        else:
            merged.append((low, high))

    return [(axes.point(low, s), axes.point(high, s)) for low, high in merged]


def pair_walls(
    segments: list[Segment],
    min_thickness: float,
    max_thickness: float,
    angle_tolerance: float = 2.0,
    min_overlap: float = 0.5,
) -> list[Wall]:
    """Pair parallel segments into walls, one segment per wall face."""

    candidates: list[tuple[float, int, int, Wall]] = []

    for i, face_a in enumerate(segments):
        angle_a = angle_degrees(*face_a)
        axes = Axes.of(*face_a)
        a_low, a_high = sorted((axes.along(face_a[0]), axes.along(face_a[1])))
        s_a = (axes.across(face_a[0]) + axes.across(face_a[1])) / 2

        for j in range(i + 1, len(segments)):
            face_b = segments[j]

            if angle_difference(angle_a, angle_degrees(*face_b)) > angle_tolerance:
                continue

            s_b = (axes.across(face_b[0]) + axes.across(face_b[1])) / 2
            thickness = abs(s_b - s_a)

            if not min_thickness <= thickness <= max_thickness:
                continue

            b_low, b_high = sorted((axes.along(face_b[0]), axes.along(face_b[1])))
            low, high = max(a_low, b_low), min(a_high, b_high)
            overlap = high - low
            shorter = min(a_high - a_low, b_high - b_low)

            if overlap <= 0 or shorter <= 0 or overlap / shorter < min_overlap:
                continue

            s_mid = (s_a + s_b) / 2
            wall = Wall(
                start=axes.point(low, s_mid),
                end=axes.point(high, s_mid),
                thickness_px=thickness,
                confidence=min(overlap / shorter, 1.0),
            )

            candidates.append((overlap, i, j, wall))

    candidates.sort(key=lambda c: c[0], reverse=True)
    used: set[int] = set()
    walls: list[Wall] = []

    for _, i, j, wall in candidates:
        if i in used or j in used:
            continue

        used.update((i, j))
        walls.append(wall)

    return walls


# Remove walls that duplicate a longer wall nearby (non-maximum suppression)
def suppress_overlapping(
    walls: list[Wall],
    max_distance: float,
    angle_tolerance: float = 2.0,
    min_overlap: float = 0.5,
) -> list[Wall]:
    kept: list[Wall] = []

    for wall in sorted(walls, key=lambda w: length(w.start, w.end), reverse=True):
        angle = angle_degrees(wall.start, wall.end)
        axes = Axes.of_wall(wall)
        low, high = sorted((axes.along(wall.start), axes.along(wall.end)))
        s = (axes.across(wall.start) + axes.across(wall.end)) / 2

        duplicate = False

        for other in kept:
            if angle_difference(angle, angle_degrees(other.start, other.end)) > angle_tolerance:
                continue

            s_other = (axes.across(other.start) + axes.across(other.end)) / 2

            if abs(s_other - s) > max_distance:
                continue

            o_low, o_high = sorted((axes.along(other.start), axes.along(other.end)))
            overlap = min(high, o_high) - max(low, o_low)
            shorter = min(high - low, o_high - o_low)

            if shorter > 0 and overlap / shorter >= min_overlap:
                duplicate = True
                break

        if not duplicate:
            kept.append(wall)

    return kept
