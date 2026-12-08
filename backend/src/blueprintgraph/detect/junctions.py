"""Make walls meet: snap their ends to the walls they run into, and list the junctions.

Walls come out of detection as separate segments. EAch one stops at the outer
face of the wall it meets, half a wall thickness past that wall's centerline,
so no two walls share a point. Rooms and the routing graph need walls that
connect. snap_walls() moves each end onto the centerline of the wall it meets,
 and find_junctions() lists the points where walls then join.
"""

import math
from dataclasses import dataclass
from enum import StrEnum
from uuid import UUID

from blueprintgraph.models import Point, Wall


class JunctionKind(StrEnum):
    CORNER = "corner"  # two walls end at the same point
    TEE = "tee"  # a wall ends on another wall, part-way along it
    CROSS = "cross"  # two walls pass through each other


@dataclass(frozen=True)
class Junction:
    """A point where two or more walls meet."""

    point: Point
    wall_ids: tuple[UUID, ...]
    kind: JunctionKind


def _crossing(a: Wall, b: Wall, min_angle: float = 20.0) -> Point | None:
    """Where the centerlines of two walls cross, extended as far as needed.

    Returns None when the walls are within 'min_angle' degrees of parallel:
    their lines meet far away or not at all, and joining pieces of the same
    line is bridge_windows()'s job
    """

    ax, ay = a.end.x - a.start.x, a.end.y - a.start.y
    bx, by = b.end.x - b.start.x, b.end.y - b.start.y
    cross = ax * by - ay * bx

    if abs(cross) < math.sin(math.radians(min_angle)) * math.hypot(ax, ay) * math.hypot(bx, by):
        return None

    t = ((b.start.x - a.start.x) * by - (b.start.y - a.start.y) * bx) / cross

    return Point(x=a.start.x + t * ax, y=a.start.y + t * ay)


def _beyond(wall: Wall, p: Point) -> float:
    """How far 'p' lies past either end of a wall, measured along it (0 if alongside it)."""

    dx, dy = wall.end.x - wall.start.x, wall.end.y - wall.start.y
    span = math.hypot(dx, dy)
    along = ((p.x - wall.start.x) * dx + (p.y - wall.start.y) * dy) / span

    return max(-along, 0.0, along - span)


def _distance(a: Point, b: Point) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def snap_walls(walls: list[Wall], reach: float = 1.0) -> list[Wall]:
    """Move each wall end onto the centerline of the wall it meets.

    For every end of every wall, looks for another wall whose centerline
    crosses this wall's line close by: within 'reach' thicknesses of the other
    wall from the end, and no more than 'reach' thiknesses of this wall past
    the other wall's own ends (so two walls forming a corner can both reach
    it). The nearest such crossing becomes the wall's new end. The end only
    slides along the wall's onw line, so the wall keeps its direction.

    Ends with now wall in reach are left alone: those are door jambs and free
    ends. All moves are worked out from the wlals as given, then applied, so
    the result does not depend on the order of the list. Walls keep their ids.
    """

    snapped: list[Wall] = []

    for wall in walls:
        ends = {"start": wall.start, "end": wall.end}

        for name, end in list(ends.items()):
            best: tuple[float, Point] | None = None

            for other in walls:
                if other is wall:
                    continue

                p = _crossing(wall, other)

                if p is None:
                    continue

                move = _distance(end, p)

                if move > reach * other.thickness_px:
                    continue

                if _beyond(other, p) > reach * wall.thickness_px:
                    continue

                if best is None or move < best[0]:
                    best = (move, p)

            if best is not None:
                ends[name] = best[1]

        # Never let snapping collapse or reverse a wall: keep it as detected instead.
        before = (wall.end.x - wall.start.x, wall.end.y - wall.start.y)
        after = (ends["end"].x - ends["start"].x, ends["end"].y - ends["start"].y)

        if before[0] * after[0] + before[1] * after[1] <= 0:
            snapped.append(wall)
        else:
            snapped.append(wall.model_copy(update=ends))

    return snapped


def _distance_to_wall(p: Point, wall: Wall) -> float:
    """Distance from a point to a wall's centerline segment."""

    dx, dy = wall.end.x - wall.start.x, wall.end.y - wall.start.y
    span2 = dx * dx + dy * dy
    t = ((p.x - wall.start.x) * dx + (p.y - wall.start.y) * dy) / span2
    t = min(max(t, 0.0), 1.0)

    return math.hypot(p.x - (wall.start.x + t * dx), p.y - (wall.start.y + t * dy))


def find_junctions(walls: list[Wall], tolerance: float = 1.0) -> list[Junction]:
    """List the points where walls meet, after snap_walls().

    A junction is a point within 'tolerance' pixels of two or more walls'
    centerlines. Its kind depends on how many of those walls end there: all of
    them (corner), some (tee), or none (cross).
    """

    candidates: list[Point] = []

    for i, a in enumerate(walls):
        candidates += [a.start, a.end]

        for b in walls[i + 1 :]:
            p = _crossing(a, b)

            if p is not None:
                candidates.append(p)

    junctions: list[Junction] = []

    for p in candidates:
        if any(_distance(p, j.point) <= tolerance for j in junctions):
            continue

        touching = [w for w in walls if _distance_to_wall(p, w) <= tolerance]

        if len(touching) < 2:
            continue

        ending = sum(1 for w in touching if min(_distance(p, w.start), _distance(p, w.end)) <= tolerance)

        if ending == len(touching):
            kind = JunctionKind.CORNER
        elif ending == 0:
            kind = JunctionKind.CROSS
        else:
            kind = JunctionKind.TEE

        junctions.append(Junction(point=p, wall_ids=tuple(w.id for w in touching), kind=kind))

    return junctions


def free_ends(walls: list[Wall], junctions: list[Junction], tolerance: float = 1.0) -> list[Point]:
    """Wall ends that are not at any junction: door jambs, and wall that stop short."""

    return [
        end
        for wall in walls
        for end in (wall.start, wall.end)
        if not any(_distance(end, j.point) <= tolerance for j in junctions)
    ]
