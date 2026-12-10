"""Find doorways: the gaps that walls leave open.

After bridge_windows() and snap_walls(), a wall end that touches nothing is
usually one side of a doorway. A doorway is the open stretch from such an end
to whatever lies straight ahead of it: the facing end of the next piece of the
same wall, or the side of another wall.

Before that, find_doorway_stubs() recovers short wall pieces on the far side of
a doorway that were too short for the wall detector, so the doorway stops at
them instead of running on to the next wall.
"""

import math

import numpy as np

from blueprintgraph.detect.junctions import Junction
from blueprintgraph.detect.strip import sample_strip
from blueprintgraph.geometry import Axes, angle_degrees, angle_difference, beyond, crossing, direction, distance, span
from blueprintgraph.models import Opening, OpeningKind, Point, Wall
from blueprintgraph.settings import DoorSettings
from blueprintgraph.units import mm_to_px


def _free_wall_ends(
    walls: list[Wall], junctions: list[Junction], tolerance: float = 1.0
) -> list[tuple[Wall, Point, float, float]]:
    """Each wall end at no junction, as (wall, end, ux, uy): (ux, uy) points away from the wall."""

    found = []

    for wall in walls:
        ux, uy = direction(wall.start, wall.end)

        for end, sign in ((wall.start, -1.0), (wall.end, 1.0)):
            if not any(distance(end, j.point) <= tolerance for j in junctions):
                found.append((wall, end, sign * ux, sign * uy))

    return found


def _blocked_share(end: Point, far: Point, walls: list[Wall], skip: tuple[Wall, ...], angle_tolerance: float) -> float:
    """The share of the stretch from 'end' to 'far' that runs inside another wall's body.

    Only walls parallel to the stretch (within 'angle_tolerance' degrees) can
    block it; walls in 'skip' (the ones the doorway runs between) are ignored.
    """

    axes = Axes.of(end, far)
    low, high = sorted((axes.along(end), axes.along(far)))
    across = (axes.across(end) + axes.across(far)) / 2
    angle = angle_degrees(end, far)
    covered = 0.0

    for wall in walls:
        if any(wall is s for s in skip) or angle_difference(angle, angle_degrees(wall.start, wall.end)) > angle_tolerance:
            continue

        wall_low, wall_high, wall_across = span(wall, axes)

        if abs(wall_across - across) <= wall.thickness_px / 2:
            covered += max(0.0, min(high, wall_high) - max(low, wall_low))

    return min(covered / (high - low), 1.0) if high > low else 0.0


def _wall_ahead(wall: Wall, end: Point, ux: float, uy: float, walls: list[Wall]) -> tuple[float, Point, Wall] | None:
    """The nearest wall whose centerline crosses the line straight ahead of 'end'.

    Returns (distance ahead, crossing point, that wall), or None if no wall
    crosses ahead within reach of its own ends.
    """

    nearest: tuple[float, Point, Wall] | None = None

    for other in walls:
        if other is wall:
            continue

        p = crossing(wall, other)

        if p is None or beyond(other, p) > wall.thickness_px:
            continue

        ahead = (p.x - end.x) * ux + (p.y - end.y) * uy

        if ahead > 0 and (nearest is None or ahead < nearest[0]):
            nearest = (ahead, p, other)

    return nearest


def find_doorway_stubs(
    walls: list[Wall], junctions: list[Junction], thick: np.ndarray, dpi: float, settings: DoorSettings = DoorSettings()
) -> list[Wall]:
    """Short wall pieces across a doorway that the wall detector missed.

    The wall detector's line kernels are longer than the shortest walls, so a
    short piece of wall between a doorway and the wall it runs into is lost (a
    closet wall below its door, say). The doorway then runs on over it to that
    wall. From each free wall end this looks straight ahead to the wall it runs
    into, along the line of its own wall, in 'thick' (the thick-ink mask). If
    the stretch just before that wall is solid wall ink (filling at least
    `stub_min_fill` of the wall's thickness all along), at least
    `stub_min_length_mm` long, with an open gap before it, that stretch is
    returned as a wall: on the same line and as thick as the wall it continues.
    Doorways found afterwards then stop at it.
    """

    max_width = mm_to_px(settings.max_width_mm, dpi)
    min_length = mm_to_px(settings.stub_min_length_mm, dpi)
    stubs: list[Wall] = []

    for wall, end, ux, uy in _free_wall_ends(walls, junctions):
        ahead = _wall_ahead(wall, end, ux, uy, walls)

        if ahead is None or ahead[0] > max_width + min_length:
            continue

        reach, far, other = ahead
        axes = Axes.of(end, far)
        start_t = axes.along(end)
        step = 1.0 if axes.along(far) > start_t else -1.0
        t = start_t + step * np.arange(0, round(reach) + 1)
        fill = sample_strip(thick, t, axes.across(end), wall.thickness_px / 2, axes).mean(axis=0)

        # Walk back from the far wall's face while the ink is as thick as a wall.
        face = len(t) - 1 - round(other.thickness_px / 2)
        first = face

        while first > 0 and fill[first - 1] >= settings.stub_min_fill:
            first -= 1

        if face - first < min_length or first < wall.thickness_px:
            continue  # too short to be a wall, or no open gap before it

        start = Point(x=end.x + first * ux, y=end.y + first * uy)
        known = [*walls, *stubs]

        if _blocked_share(start, far, known, (other,), settings.angle_tolerance_degrees) > 0.5:
            continue  # already a wall there

        stubs.append(Wall(start=start, end=far, thickness_px=wall.thickness_px))

    return stubs


def find_doorways(
    walls: list[Wall], junctions: list[Junction], dpi: float, settings: DoorSettings = DoorSettings()
) -> list[Opening]:
    """Find the doorways between walls, as Openings of kind DOOR.

    From every free wall end, looks straight ahead along the wall's line for
    the nearest of:
    - the free end of another wall on the same line, facing this one (a
      doorway part-way along a wall), or
    - the centerline of a wall crossing the line (a doorway at the end of a
      wall, beside another wall).
    If that lies within `max_width_mm` on paper, the stretch between is a
    doorway. An end with nothing ahead in range is left alone: a wall that
    simply stops, or one broken by something that was not detected.

    A doorway must be open: one that runs inside another wall's body for more
    than `max_blocked_share` of its width is not recorded. That happens when
    an end looks past the wall that really faces it, e.g. one strip of a wall
    drawn as two lines.

    Each doorway is recorded once, with `wall_id` set to the wall it was found
    from, which gives its direction. Whether a doorway holds a door or is an
    open archway is not decided here; all are recorded as DOOR.
    """

    max_width = mm_to_px(settings.max_width_mm, dpi)
    parallel = math.cos(math.radians(settings.angle_tolerance_degrees))
    ends = _free_wall_ends(walls, junctions)
    used: set[int] = set()
    doors: list[Opening] = []

    for i, (wall, end, ux, uy) in enumerate(ends):
        if i in used:
            continue

        # Nearest facing free end on the same line.
        partner: tuple[float, int] | None = None

        for j, (other, other_end, vx, vy) in enumerate(ends):
            if j == i or j in used or other is wall:
                continue

            if ux * vx + uy * vy > -parallel:  # not facing back along the same direction
                continue

            dx, dy = other_end.x - end.x, other_end.y - end.y
            ahead = dx * ux + dy * uy
            aside = abs(dx * uy - dy * ux)

            if ahead <= 0 or aside > max(wall.thickness_px, other.thickness_px) / 2:
                continue

            if partner is None or ahead < partner[0]:
                partner = (ahead, j)

        # Nearest wall whose side lies across the line ahead.
        side = _wall_ahead(wall, end, ux, uy, walls)

        # Whichever is nearer is what this end faces.
        if partner is not None and (side is None or partner[0] <= side[0]):
            width, far, partner_index = partner[0], ends[partner[1]][1], partner[1]
        elif side is not None:
            width, far, partner_index = side[0], side[1], None
        else:
            continue

        if width > max_width:
            continue

        between = (wall,) if partner_index is None else (wall, ends[partner_index][0])

        if _blocked_share(end, far, walls, between, settings.angle_tolerance_degrees) > settings.max_blocked_share:
            continue

        used.add(i)

        if partner_index is not None:
            used.add(partner_index)

        doors.append(
            Opening(
                kind=OpeningKind.DOOR,
                position=Point(x=(end.x + far.x) / 2, y=(end.y + far.y) / 2),
                width_px=width,
                wall_id=wall.id,
            )
        )

    return doors + _staggered_doorways(ends, walls, max_width, parallel)


def _segments_cross(a: Point, b: Point, wall: Wall) -> bool:
    """Whether the segment a-b crosses the centerline of 'wall' (touching an end does not count)."""

    def side(p: Point, q: Point, r: Point) -> float:
        return (q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x)

    return (
        side(a, b, wall.start) * side(a, b, wall.end) < 0 and side(wall.start, wall.end, a) * side(wall.start, wall.end, b) < 0
    )


def _staggered_doorways(
    ends: list[tuple[Wall, Point, float, float]], walls: list[Wall], max_width: float, parallel: float
) -> list[Opening]:
    """Doorways that run square to their walls, between the free ends of two staggered walls.

    Two parallel walls, offset sideways, that stop side by side and run on in
    opposite directions leave a doorway across the gap between their ends: a
    door at a turn of a passage, say, between the end of a hall wall and a
    closet wall beside it. Such a doorway lies along no wall, so find_doorways'
    look straight ahead never meets it.

    The ends must lie side by side (no further apart along the walls than the
    thicker wall), more than both walls' thicknesses apart across them but no
    more than 'max_width', and nothing may cross the gap. An end may bound
    such a doorway as well as one found straight ahead of it.
    """

    doors: list[Opening] = []

    for i, (wall, end, ux, uy) in enumerate(ends):
        for other, other_end, vx, vy in ends[i + 1 :]:
            if other is wall or ux * vx + uy * vy > -parallel:  # must run on in opposite directions
                continue

            dx, dy = other_end.x - end.x, other_end.y - end.y
            along = abs(dx * ux + dy * uy)
            across = abs(dx * uy - dy * ux)

            if along > max(wall.thickness_px, other.thickness_px):
                continue

            if not wall.thickness_px + other.thickness_px < across <= max_width:
                continue

            if any(_segments_cross(end, other_end, w) for w in walls if w is not wall and w is not other):
                continue

            doors.append(
                Opening(
                    kind=OpeningKind.DOOR,
                    position=Point(x=(end.x + other_end.x) / 2, y=(end.y + other_end.y) / 2),
                    width_px=across,
                    wall_id=wall.id,
                    across_wall=True,
                )
            )

    return doors
