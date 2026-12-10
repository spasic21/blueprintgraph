"""Find doorways: the gaps that walls leave open.

After bridge_windows() and snap_walls(), a wall end that touches nothing is
usually one side of a doorway. A doorway is the open stretch from such an end
to whatever lies straight ahead of it: the facing end of the next piece of the
same wall, or the side of another wall.

Before that, extend_wall_ends() moves free wall ends out to where the drawing
really ends them, and find_doorway_stubs() recovers short wall pieces on the far side of
a doorway that were too short for the wall detector, so the doorway stops at
them instead of running on to the next wall.
"""

import itertools
import math

import numpy as np

from blueprintgraph.detect.junctions import Junction, at_junction
from blueprintgraph.detect.strip import sample_strip
from blueprintgraph.geometry import (
    Axes,
    angle_degrees,
    angle_difference,
    beyond,
    crossing,
    direction,
    length,
    span,
)
from blueprintgraph.models import Opening, OpeningKind, Point, Wall
from blueprintgraph.settings import DoorSettings
from blueprintgraph.spatial import Grid, box_around, wall_box
from blueprintgraph.units import mm_to_px


def _free_wall_ends(
    walls: list[Wall], junctions: list[Junction], tolerance: float = 1.0
) -> list[tuple[Wall, Point, float, float]]:
    """Each wall end at no junction, as (wall, end, ux, uy): (ux, uy) points away from the wall."""

    joined = at_junction(junctions, tolerance)
    found = []

    for wall in walls:
        ux, uy = direction(wall.start, wall.end)

        for end, sign in ((wall.start, -1.0), (wall.end, 1.0)):
            if not joined(end):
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


def _walls_near(walls: list[Wall], grid: Grid, box: tuple[float, float, float, float]) -> list[Wall]:
    """The walls whose boxes overlap 'box', in list order. 'grid' holds the walls' boxes."""

    return [walls[k] for k in grid.near(box)]


def _wall_ahead(
    wall: Wall, end: Point, ux: float, uy: float, walls: list[Wall], grid: Grid, max_ahead: float
) -> tuple[float, Point, Wall] | None:
    """The nearest wall whose centerline crosses the line straight ahead of 'end', at most 'max_ahead' away.

    Returns (distance ahead, crossing point, that wall), or None if no wall
    crosses ahead in range, within reach of its own ends. 'grid' holds the
    walls' boxes.
    """

    nearest: tuple[float, Point, Wall] | None = None

    # The crossing is at most 'max_ahead' from 'end' and one thickness past the other wall's ends.
    for other in _walls_near(walls, grid, box_around([end], max_ahead + wall.thickness_px)):
        if other is wall:
            continue

        p = crossing(wall, other)

        if p is None or beyond(other, p) > wall.thickness_px:
            continue

        ahead = (p.x - end.x) * ux + (p.y - end.y) * uy

        if 0 < ahead <= max_ahead and (nearest is None or ahead < nearest[0]):
            nearest = (ahead, p, other)

    return nearest


def extend_wall_ends(
    walls: list[Wall], junctions: list[Junction], binary: np.ndarray, pen: float, settings: DoorSettings = DoorSettings()
) -> list[Wall]:
    """Move free wall ends out to where the wall really ends in the drawing.

    The wall detector works on a cleaned thick-ink mask, which can lose the
    last stretch of a wall where its hatching is sparse, and with it a short
    jamb at its end. The doorway beside it then starts too early. From each
    free end this follows the wall's two face lines (the outermost lines that
    run all along the wall's body) outward in 'binary' (the raw ink), each
    within a pen width of where it ran, for at most `end_max_thicknesses` wall thicknesses, and moves the
    end to where they stop, if all of these hold:
    - the faces stop at a line drawn across the wall (ink over at least
      `end_min_closing` of its width): a wall's end is drawn closed, while
      leader and dimension lines just stop;
    - the faces stop before that limit;
    - no stretch of one wall thickness along the way is hollow: each holds at
      least `end_min_fill` of the ink found inside the wall's own body, so two
      thin lines with paper between them do not count.
    Walls keep their ids; ends at junctions are not moved.
    """

    tol = max(1, round(pen))  # a stroke's own width
    moved: list[Wall] = []
    free = {id(end): (ux, uy) for _, end, ux, uy in _free_wall_ends(walls, junctions)}  # ends are the walls' own points

    for wall in walls:
        ends = {"start": wall.start, "end": wall.end}

        for name, end in list(ends.items()):
            outward = free.get(id(end))

            if outward is not None:
                ends[name] = _wall_end(wall, end, outward, binary, tol, settings)

        moved.append(wall.model_copy(update=ends) if ends["start"] is not wall.start or ends["end"] is not wall.end else wall)

    return moved


def _wall_end(
    wall: Wall, end: Point, outward: tuple[float, float], binary: np.ndarray, tol: int, settings: DoorSettings
) -> Point:
    """Where the wall that stops at the free end 'end' really ends (see extend_wall_ends)."""

    thickness = wall.thickness_px
    half = thickness / 2
    axes = Axes.of_wall(wall)
    sign = 1.0 if outward[0] * axes.dx + outward[1] * axes.dy > 0 else -1.0
    reach = round(settings.end_max_thicknesses * thickness)
    body_steps = round(min(3 * thickness, length(wall.start, wall.end) / 2))

    if reach < 1 or body_steps < 1:
        return end

    # One strip from inside the wall's body out past its end: rows across, columns along.
    steps = np.arange(-body_steps, reach + 1)
    across = axes.across(end)
    margin = half + 2 * tol
    strip = sample_strip(binary, axes.along(end) + sign * steps, across, margin, axes)
    offsets = np.arange(math.floor(across - margin), math.ceil(across + margin) + 1) - across
    outside = steps > 0

    # The faces: the outermost lines on either side that run (nearly) all along the body.
    solid = strip[:, :body_steps].mean(axis=1) >= 0.8
    low = offsets[solid & (offsets < 0)]
    high = offsets[solid & (offsets > 0)]

    if low.size == 0 or high.size == 0:
        return end

    face_low, face_high = low.min(), high.max()
    between = (offsets > face_low + tol) & (offsets < face_high - tol)

    if not between.any():
        return end  # too thin to tell a filled wall from two lines
    faces = strip[np.abs(offsets - face_low) <= tol].any(axis=0) & strip[np.abs(offsets - face_high) <= tol].any(axis=0)
    inside = strip[between].mean(axis=0)
    width = strip[(offsets >= face_low) & (offsets <= face_high)].mean(axis=0)

    # How far both faces run on unbroken past the end. Faces still running at the
    # limit are not a wall's end within reach (lines carrying on past the wall).
    run = int(np.argmin(np.append(faces[outside], False)))

    if run < 1 or run >= reach:
        return end

    # Closed: a line across the wall within a pen width of where the faces stop.
    last = body_steps + run  # index of the last step in 'steps'
    if width[max(body_steps + 1, last - 2 * tol) : last + 1].max() < settings.end_min_closing:
        return end

    # Not hollow: every stretch of one thickness holds some of the body's ink.
    body_fill = inside[:body_steps].mean()
    chunks = math.ceil(run / thickness)
    bounds = np.linspace(body_steps + 1, last + 1, chunks + 1).round().astype(int)

    if any(inside[a:b].mean() < settings.end_min_fill * body_fill for a, b in itertools.pairwise(bounds) if b > a):
        return end

    return Point(x=end.x + run * outward[0], y=end.y + run * outward[1])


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
    grid = Grid.of((wall_box(w) for w in walls), max_width + min_length)
    stubs: list[Wall] = []

    for wall, end, ux, uy in _free_wall_ends(walls, junctions):
        ahead = _wall_ahead(wall, end, ux, uy, walls, grid, max_width + min_length)

        if ahead is None:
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

    Doorways between staggered walls (see _staggered_doorways) are found
    first. A wall end that frames one of those is that door's jamb, so it
    starts no doorway straight ahead as well: the gap ahead of it is open floor,
    not a second door.

    Each doorway is recorded once, with `wall_id` set to the wall it was found
    from, which gives its direction. Whether a doorway holds a door or is an
    open archway is not decided here; all are recorded as DOOR.
    """

    max_width = mm_to_px(settings.max_width_mm, dpi)
    parallel = math.cos(math.radians(settings.angle_tolerance_degrees))
    ends = _free_wall_ends(walls, junctions)
    thickest = max((w.thickness_px for w in walls), default=0.0)
    wall_grid = Grid.of((wall_box(w) for w in walls), max_width)
    end_grid = Grid.of((box_around([e[1]]) for e in ends), max_width)
    doors, used = _staggered_doorways(ends, walls, wall_grid, end_grid, max_width, parallel)

    # Anything further ahead than 'max_width' could only give a doorway too wide to
    # record, so the searches below stop there.
    for i, (wall, end, ux, uy) in enumerate(ends):
        if i in used:
            continue

        # Nearest facing free end on the same line.
        partner: tuple[float, int] | None = None

        for j in end_grid.near(box_around([end], max_width + thickest)):
            other, other_end, vx, vy = ends[j]

            if j == i or j in used or other is wall:
                continue

            if ux * vx + uy * vy > -parallel:  # not facing back along the same direction
                continue

            dx, dy = other_end.x - end.x, other_end.y - end.y
            ahead = dx * ux + dy * uy
            aside = abs(dx * uy - dy * ux)

            if not 0 < ahead <= max_width or aside > max(wall.thickness_px, other.thickness_px) / 2:
                continue

            if partner is None or ahead < partner[0]:
                partner = (ahead, j)

        # Nearest wall whose side lies across the line ahead.
        side = _wall_ahead(wall, end, ux, uy, walls, wall_grid, max_width)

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

    return doors


def _segments_cross(a: Point, b: Point, wall: Wall) -> bool:
    """Whether the segment a-b crosses the centerline of 'wall' (touching an end does not count)."""

    def side(p: Point, q: Point, r: Point) -> float:
        return (q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x)

    return (
        side(a, b, wall.start) * side(a, b, wall.end) < 0 and side(wall.start, wall.end, a) * side(wall.start, wall.end, b) < 0
    )


def _staggered_doorways(
    ends: list[tuple[Wall, Point, float, float]],
    walls: list[Wall],
    wall_grid: Grid,
    end_grid: Grid,
    max_width: float,
    parallel: float,
) -> tuple[list[Opening], set[int]]:
    """Doorways that run square to their walls, between the free ends of two staggered walls.

    Two parallel walls, offset sideways, that stop side by side and run on in
    opposite directions leave a doorway across the gap between their ends: a
    door at a turn of a passage, say, between the end of a hall wall and a
    closet wall beside it. Such a doorway lies along no wall, so find_doorways'
    look straight ahead never meets it.

    The ends must lie side by side (no further apart along the walls than the
    thicker wall), more than both walls' thicknesses apart across them but no
    more than 'max_width', and nothing may cross the gap.

    'wall_grid' and 'end_grid' hold the boxes of 'walls' and of the ends' points.
    Returns the doorways, and the indices in 'ends' of the ends that frame them.
    """

    thickest = max((w.thickness_px for w in walls), default=0.0)
    doors: list[Opening] = []
    used: set[int] = set()

    for i, (wall, end, ux, uy) in enumerate(ends):
        # The two ends are at most one thickness apart along the walls and 'max_width' across.
        for j in end_grid.near(box_around([end], max_width + thickest)):
            other, other_end, vx, vy = ends[j]

            if j <= i or other is wall or ux * vx + uy * vy > -parallel:  # must run on in opposite directions
                continue

            dx, dy = other_end.x - end.x, other_end.y - end.y
            along = abs(dx * ux + dy * uy)
            across = abs(dx * uy - dy * ux)

            if along > max(wall.thickness_px, other.thickness_px):
                continue

            if not wall.thickness_px + other.thickness_px < across <= max_width:
                continue

            crossed = _walls_near(walls, wall_grid, box_around([end, other_end]))

            if any(_segments_cross(end, other_end, w) for w in crossed if w is not wall and w is not other):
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
            used.update((i, j))

    return doors, used
