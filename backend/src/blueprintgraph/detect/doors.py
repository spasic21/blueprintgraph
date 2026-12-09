"""Find doorways: the gaps that walls leave open.

After bridge_windows() and snap_walls(), a wall end that touches nothing is
usually one side of a doorway. A doorway is the open stretch from such an end
to whatever lies straight ahead of it: the facing end of the next piece of the
same wall, or the side of another wall.
"""

import math

from blueprintgraph.detect.junctions import Junction
from blueprintgraph.geometry import beyond, crossing, direction, distance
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
        side: tuple[float, Point] | None = None

        for other in walls:
            if other is wall:
                continue

            p = crossing(wall, other)

            if p is None or beyond(other, p) > wall.thickness_px:
                continue

            ahead = (p.x - end.x) * ux + (p.y - end.y) * uy

            if ahead > 0 and (side is None or ahead < side[0]):
                side = (ahead, p)

        # Whichever is nearer is what this end faces.
        if partner is not None and (side is None or partner[0] <= side[0]):
            width, far, partner_index = partner[0], ends[partner[1]][1], partner[1]
        elif side is not None:
            width, far, partner_index = side[0], side[1], None
        else:
            continue

        if width > max_width:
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

    return doors
