"""Find stairs, and remove the walls that are really a stair's outline.

A stair is drawn as a stack of treads: thin parallel lines of similar length,
evenly spaced. Its outline (stringers, the end of the flight) is often drawn as
two or three thin lines close together, which the band detector reads as a
wall. Real walls next to a stair are hatched or solid; a stair's outline is
hollow, with clear paper between its lines. remove_stair_walls() drops walls
that lie on a stair's outline and are hollow.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from blueprintgraph.detect.masks import thick_ink
from blueprintgraph.detect.strip import sample_strip
from blueprintgraph.geometry import Axes, span
from blueprintgraph.models import Wall
from blueprintgraph.settings import StairSettings
from blueprintgraph.units import mm_to_px


@dataclass(frozen=True)
class Stair:
    """The box a stack of treads covers, in image pixels, and the tread spacing."""

    x0: float
    y0: float
    x1: float
    y1: float
    treads: float
    step_px: float


# A thin line segment: (low, high) extent along it, and its position across it.
Segment1D = tuple[float, float, float]


def _thin_lines(thin: np.ndarray, kernel: np.ndarray, horizontal: bool) -> list[Segment1D]:
    """Straight thin lines in one direction, at least as long as 'kernel'."""

    lines = cv2.morphologyEx(thin, cv2.MORPH_OPEN, kernel)
    count, _, stats, _ = cv2.connectedComponentsWithStats(lines, connectivity=8)
    segments: list[Segment1D] = []

    for i in range(1, count):
        x, y, w, h = stats[i, :4]

        if horizontal:
            segments.append((float(x), float(x + w), y + h / 2))
        else:
            segments.append((float(y), float(y + h), x + w / 2))

    return segments


def _overlap(a: Segment1D, b: Segment1D) -> float:
    """How much two segments overlap along their length, as a share of the shorter."""

    shared = min(a[1], b[1]) - max(a[0], b[0])
    shorter = min(a[1] - a[0], b[1] - b[0])

    return shared / shorter if shorter > 0 else 0.0


def _stacks(
    segments: list[Segment1D], min_step: float, max_step: float, settings: StairSettings
) -> list[list[Segment1D]]:
    """Groups of segments stacked like treads: overlapping, evenly spaced, at least `min_treads`.

    Walks the segments in order across their direction. From each unused
    segment it collects the next ones that overlap the last one collected by
    `min_tread_overlap`, sit `min_step` to `max_step` pixels beyond it, and
    keep the first step's spacing to within `step_tolerance`.
    """

    tolerance = settings.step_tolerance

    ordered = sorted(segments, key=lambda s: s[2])
    used: set[int] = set()
    stacks: list[list[Segment1D]] = []

    for i in range(len(ordered)):
        if i in used:
            continue

        stack = [i]
        step: float | None = None

        for j in range(i + 1, len(ordered)):
            if j in used:
                continue

            last = ordered[stack[-1]]
            gap = ordered[j][2] - last[2]

            if gap > max_step * (1 + tolerance):
                break

            if gap < min_step or _overlap(last, ordered[j]) < settings.min_tread_overlap:
                continue

            if step is not None and abs(gap - step) > tolerance * step:
                continue

            step = gap if step is None else step
            stack.append(j)

        if len(stack) >= settings.min_treads:
            used.update(stack)
            stacks.append([ordered[k] for k in stack])

    return stacks


def find_stairs(
    binary: np.ndarray,
    dpi: float,
    settings: StairSettings = StairSettings(),
    thick: np.ndarray | None = None,
) -> list[Stair]:
    """Find stairs as stacks of thin, evenly spaced, parallel treads.

    Treads are thin ink (thick_ink removed, so wall bands and hatching drop
    out), straight for at least `min_tread_mm`, horizontal or vertical. A
    stack of at least `min_treads` of them, spaced `min_step_mm` to
    `max_step_mm` apart on paper, is a stair, as long as the flight is at
    least `min_depth` times as deep as its treads are long. A few lines packed
    close together (the end of a bed, a kitchen counter) is shallow; a flight
    of stairs is not.

    Pass 'thick' (thick_ink(binary)) if it is already computed.
    """

    if thick is None:
        thick = thick_ink(binary)

    thin = cv2.bitwise_and(binary, cv2.bitwise_not(thick))
    length = mm_to_px(settings.min_tread_mm, dpi)
    min_step = mm_to_px(settings.min_step_mm, dpi)
    max_step = mm_to_px(settings.max_step_mm, dpi)
    stairs: list[Stair] = []

    for horizontal in (True, False):
        kernel = np.ones((1, length) if horizontal else (length, 1), dtype=np.uint8)
        segments = _thin_lines(thin, kernel, horizontal)

        for stack in _stacks(segments, min_step, max_step, settings):
            low = min(s[0] for s in stack)
            high = max(s[1] for s in stack)
            first, last = stack[0][2], stack[-1][2]

            if last - first < settings.min_depth * (high - low):
                continue

            step = (last - first) / (len(stack) - 1)

            if horizontal:
                stairs.append(Stair(x0=low, y0=first, x1=high, y1=last, treads=len(stack), step_px=step))
            else:
                stairs.append(Stair(x0=first, y0=low, x1=last, y1=high, treads=len(stack), step_px=step))

    return stairs


def clear_channel(binary: np.ndarray, wall: Wall, settings: StairSettings = StairSettings()) -> float:
    """How much ink the emptiest row between a wall's outer lines holds, from 0 to 1.

    Samples a strip along the wall (`outline_strip_thicknesses` of its
    thickness either side), takes the first and last rows that are drawn
    lines (ink along at least `outline_line` of the wall), and returns the
    lowest ink share of any row between them. A stair outline is thin lines
    with clear paper between, so a row there is near 0. Hatching fills every row between a real wall's faces partly, so
    its emptiest row stays well above 0. A solid wall, or a strip without two
    lines, returns 1.
    """

    axes = Axes.of_wall(wall)
    low, high, across = span(wall, axes)
    t = np.arange(low, high, 1.0)

    if t.size == 0:
        return 1.0

    half_width = settings.outline_strip_thicknesses * wall.thickness_px
    rows = sample_strip(binary, t, across, half_width, axes).mean(axis=1)
    lines = np.flatnonzero(rows >= settings.outline_line)

    if lines.size < 2 or lines[-1] - lines[0] < 2:
        return 1.0

    return float(rows[lines[0] + 1 : lines[-1]].min())


def _share_inside(wall: Wall, stair: Stair, margin: float) -> float:
    """The share of a wall's length that lies inside a stair's box grown by 'margin'.

    Clips the wall's centerline to the box (Liang-Barsky): along each axis,
    the part of the wall between the box's two sides is worked out exactly.
    """

    low, high = 0.0, 1.0
    axes = (
        (wall.start.x, wall.end.x - wall.start.x, stair.x0 - margin, stair.x1 + margin),
        (wall.start.y, wall.end.y - wall.start.y, stair.y0 - margin, stair.y1 + margin),
    )

    for start, delta, side_low, side_high in axes:
        if delta == 0:
            if not side_low <= start <= side_high:
                return 0.0
            continue

        a, b = sorted(((side_low - start) / delta, (side_high - start) / delta))
        low, high = max(low, a), min(high, b)

    return max(0.0, high - low)


def remove_stair_walls(
    walls: list[Wall], stairs: list[Stair], binary: np.ndarray, settings: StairSettings = StairSettings()
) -> list[Wall]:
    """Drop walls that are really a stair's outline.

    A wall is a stair outline when at least `outline_min_share` of it lies
    within a stair's box (grown by `outline_margin_steps` steps, to reach the
    outline beyond the first and last treads) and it is hollow: drawn lines with a clear channel
    of paper between them (clear_channel at most `outline_max_channel`). Hatched or solid
    walls beside a stair have no clear channel, so they stay.
    """

    kept: list[Wall] = []

    for wall in walls:
        on_stair = any(
            _share_inside(wall, stair, settings.outline_margin_steps * stair.step_px) >= settings.outline_min_share
            for stair in stairs
        )

        if on_stair and clear_channel(binary, wall, settings) <= settings.outline_max_channel:
            continue

        kept.append(wall)

    return kept
