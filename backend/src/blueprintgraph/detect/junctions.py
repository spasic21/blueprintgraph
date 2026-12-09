"""Make walls meet: snap their ends to the walls they run into, and list the junctions.

Walls come out of detection as separate segments. Each one stops at the outer
face of the wall it meets, half a wall thickness past that wall's centerline,
so no two walls share a point. Rooms and the routing graph need walls that
connect. snap_walls() moves each end onto the centerline of the wall it meets,
 and find_junctions() lists the points where walls then join.
"""

from dataclasses import dataclass
from enum import StrEnum
from uuid import UUID

from blueprintgraph.geometry import beyond, crossing, distance, distance_to_wall
from blueprintgraph.models import Point, Wall
from blueprintgraph.settings import JunctionSettings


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


def snap_walls(walls: list[Wall], settings: JunctionSettings = JunctionSettings()) -> list[Wall]:
    """Move each wall end onto the centerline of the wall it meets.

    For every end of every wall, looks for another wall whose centerline
    crosses this wall's line close by: within 'reach' thicknesses of the other
    wall from the end, and no more than 'reach' thicknesses of this wall past
    the other wall's own ends (so two walls forming a corner can both reach
    it). The nearest such crossing becomes the wall's new end. The end only
    slides along the wall's own line, so the wall keeps its direction.

    Ends with no wall in reach are left alone: those are door jambs and free
    ends. All moves are worked out from the walls as given, then applied, so
    the result does not depend on the order of the list. Walls keep their ids.
    """

    reach = settings.reach
    snapped: list[Wall] = []

    for wall in walls:
        ends = {"start": wall.start, "end": wall.end}

        for name, end in list(ends.items()):
            best: tuple[float, Point] | None = None

            for other in walls:
                if other is wall:
                    continue

                p = crossing(wall, other)

                if p is None:
                    continue

                move = distance(end, p)

                if move > reach * other.thickness_px:
                    continue

                if beyond(other, p) > reach * wall.thickness_px:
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
            p = crossing(a, b)

            if p is not None:
                candidates.append(p)

    junctions: list[Junction] = []

    for p in candidates:
        if any(distance(p, j.point) <= tolerance for j in junctions):
            continue

        touching = [w for w in walls if distance_to_wall(p, w) <= tolerance]

        if len(touching) < 2:
            continue

        ending = sum(1 for w in touching if min(distance(p, w.start), distance(p, w.end)) <= tolerance)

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
        if not any(distance(end, j.point) <= tolerance for j in junctions)
    ]
