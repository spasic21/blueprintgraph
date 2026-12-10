"""Make walls meet: snap their ends to the walls they run into, and list the junctions.

Walls come out of detection as separate segments. Each one stops at the outer
face of the wall it meets, half a wall thickness past that wall's centerline,
so no two walls share a point. Rooms and the routing graph need walls that
connect. snap_walls() moves each end onto the centerline of the wall it meets,
 and find_junctions() lists the points where walls then join.
"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from uuid import UUID

from blueprintgraph.geometry import beyond, crossing, distance, distance_to_wall
from blueprintgraph.models import Point, Wall
from blueprintgraph.settings import JunctionSettings
from blueprintgraph.spatial import Grid, box_around, wall_box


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
    thickest = max((w.thickness_px for w in walls), default=0.0)
    grid = Grid.of((wall_box(w) for w in walls), 2 * reach * thickest)
    snapped: list[Wall] = []

    for wall in walls:
        ends = {"start": wall.start, "end": wall.end}

        for name, end in list(ends.items()):
            best: tuple[float, Point] | None = None

            # A crossing within reach of both walls lies within reach * (both thicknesses) of 'end'.
            for k in grid.near(box_around([end], reach * (thickest + wall.thickness_px))):
                other = walls[k]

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

    grid = Grid.of((wall_box(w) for w in walls), tolerance)
    candidates: list[Point] = []

    for i, a in enumerate(walls):
        candidates += [a.start, a.end]

        # Only walls that come within 'tolerance' of each other can meet.
        for j in grid.near(wall_box(a, 2 * tolerance)):
            if j <= i:
                continue

            p = crossing(a, walls[j])

            if p is not None:
                candidates.append(p)

    junctions: list[Junction] = []
    found = Grid(tolerance)  # the junctions so far, in the same order

    for p in candidates:
        around = box_around([p], tolerance)

        if any(distance(p, junctions[k].point) <= tolerance for k in found.near(around)):
            continue

        touching = [walls[k] for k in grid.near(around) if distance_to_wall(p, walls[k]) <= tolerance]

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
        found.add(box_around([p]))

    return junctions


def at_junction(junctions: list[Junction], tolerance: float = 1.0) -> Callable[[Point], bool]:
    """A test for whether a point lies within 'tolerance' of any of 'junctions'."""

    grid = Grid.of((box_around([j.point]) for j in junctions), tolerance)

    def test(p: Point) -> bool:
        return any(distance(p, junctions[k].point) <= tolerance for k in grid.near(box_around([p], tolerance)))

    return test


def free_ends(walls: list[Wall], junctions: list[Junction], tolerance: float = 1.0) -> list[Point]:
    """Wall ends that are not at any junction: door jambs, and wall that stop short."""

    joined = at_junction(junctions, tolerance)

    return [end for wall in walls for end in (wall.start, wall.end) if not joined(end)]
