"""Find windows in walls and bridge them, so a wall runs continuously past its windows.

Walls from detect_walls_from_bands() break wherever the drawing's wall band is
interrupted. Some breaks are doors and must stay open; others are windows, which
a wall should run through. A window's glass and sill lines run along the wall
across the whole gap, while a doorway is empty apart from the door leaf and the
end of its swing arc. That difference is what bridge_windows() meausres.
"""

import math

import cv2
import numpy as np

from blueprintgraph.detect.geometry import angle_degrees, angle_difference, length
from blueprintgraph.models import Opening, OpeningKind, Point, Wall
from blueprintgraph.units import mm_to_px


def _axes(wall: Wall) -> tuple[float, float, float, float]:
    """Unit vectors along and across a wall: (dx, dy, nx, ny)"""

    theta = math.radians(angle_degrees(wall.start, wall.end))
    dx, dy = math.cos(theta), math.sin(theta)

    return dx, dy, -dy, dx


def _span(wall: Wall, dx: float, dy: float, nx: float, ny: float) -> tuple[float, float, float]:
    """A wall's extent along the axis (low, high) and its centerline's offset across it."""

    a = wall.start.x * dx + wall.start.y * dy
    b = wall.end.x * dx + wall.end.y * dy
    across = ((wall.start.x + wall.end.x) * nx + (wall.start.y + wall.end.y) * ny) / 2

    return min(a, b), max(a, b), across


def _sample_strip(
    binary: np.ndarray, t: np.ndarray, across: float, half_width: float, axes: tuple[float, float, float, float]
) -> np.ndarray:
    """The ink in a strip along a wall, straightened out: rows across, columns along.

    t holds the positions along the wall to sample; the strip covers
    'half_width' either side of the center line 'across'. Lines parallel to the
    wall come out as horizontal rows, however the wall is tilted. Pixels
    outside the image count as paper.
    """
    dx, dy, nx, ny = axes

    # Whole-pixel offsets: half-pixel ones would round to every other row and skip lines.
    rows = np.arange(math.floor(across - half_width), math.ceil(across + half_width) + 1)
    tt, oo = np.meshgrid(t, rows)  # rows: positions across, columns: positions along

    xs = np.rint(tt * dx + oo * nx).astype(int)
    ys = np.rint(tt * dy + oo * ny).astype(int)
    height, width = binary.shape
    inside = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)

    ink = np.zeros(xs.shape, dtype=bool)
    ink[inside] = binary[ys[inside], xs[inside]] > 0

    return ink


def gap_coverage(
    binary: np.ndarray,
    along_from: float,
    along_to: float,
    across: float,
    half_width: float,
    axes: tuple[float, float, float, float],
    end_margin: float = 0.1,
) -> float:
    """How completely the best single line along the gap spans it, from 0 to 1.

    Samples the strip 'half_width' either side of the wall's centerline, from
    'along_from' to 'along_to' along the wall, ignoring 'end_margin' of the gap at
    each end where jamb lines sit. For each row of the strip (a line parallel to
    the wall), measures the fraction of the gap that row's ink covers, and
    returns the best row. A window's sill or glass line spans the gap, so it
    scores near 1; a doorway holds only crossing lines (leaf, arc), so it does not.
    Each row also counts ink one pixel to either side, to tolerate slight tilt.
    """

    dx, dy, nx, ny = axes
    span = along_to - along_from

    if span <= 0:
        return 0.0

    t = np.arange(along_from + end_margin * span, along_to - end_margin * span, 1.0)

    if t.size == 0:
        return 0.0

    # Whole-pixel offsets: half-pixel ones would round to every other row and skip lines.
    rows = np.arange(math.floor(across - half_width), math.ceil(across + half_width) + 1)
    tt, oo = np.meshgrid(t, rows)  # rows: positions across, columns: positions along

    xs = np.rint(tt * dx + oo * nx).astype(int)
    ys = np.rint(tt * dy + oo * ny).astype(int)
    height, width = binary.shape
    inside = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)

    ink = np.zeros(xs.shape, dtype=bool)
    ink[inside] = binary[ys[inside], xs[inside]] > 0
    near = ink.copy()
    near[1:] |= ink[:-1]
    near[:-1] |= ink[1:]

    return float(near.mean(axis=1).max())


def _bands_per_column(mask: np.ndarray) -> np.ndarray:
    """For each column of a 2D boolean mask, how many separate runs of True it holds."""

    starts = mask.copy()
    starts[1:] &= ~mask[:-1]

    return starts.sum(axis=0)


def _stretches(mask: np.ndarray) -> list[tuple[int, int]]:
    """Start and end (exclusive) indices of each run of True in a 1D mask."""
    padded = np.concatenate(([False], mask, [False])).astype(np.int8)
    edges = np.flatnonzero(np.diff(padded))

    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def parallel_lines(ink: np.ndarray, line: float = 0.8, gap: float = 0.3) -> int:
    """How many separate straight lines run the length of a straighted strip.

    Works on each row's coverage (the fraction of the strip's length it inks).
    A line is a row reaching 'line'; the next line only counts after coverage
    has dropped to 'gap' or below, i.e. after clear paper between them. Ruled
    glass and face lines reach near 1 with white between them. Hatching fills
    the wall's interior partly in every row, so it never reaches 'line' and
    never leaves a clear gap: a hatched wall reads only its faces.
    """

    count = 0
    ready = True

    for coverage in ink.mean(axis=1):
        if ready and coverage >= line:
            count += 1
            ready = False
        elif coverage <= gap:
            ready = True

    return count


def find_inline_windows(
    walls: list[Wall],
    binary: np.ndarray,
    dpi: float,
    known: list[Opening] | None = None,
    min_lines: int = 3,
    min_run_mm: float = 3.0,
    min_width_mm: float = 5.0,
) -> list[Opening]:
    """Find windows drawn inside an unbroken wall, as glass lines between its faces.

    Some drawings show a window as glass lines running inside the wall band,
    with no break in the wall, so bridge_windows() never sees a gap. Each wall
    is checked on a strip sampled along it (0.75 of its thickness either side,
    so both face lines are inside):

    1. Candidates. Keep only ink that runs along the wall for `min_run_mm`
       (an opening with a 1 x run kernel): hatching, ticks, jambs and crossing
       walls mostly drop out. Count the separate lines left in each column.
       Stretches of at least `min_width_mm` reading `min_lines` or more, and
       differing from the wall (below), are candidates.
    2. Clear lines. `min_lines` separate lines must run the candidate's full
       length with clear paper between them (parallel_lines). Hatching drawn
       as wavy lines along the wall leaves the interior part-filled, not clear.

    A window is also where the wall's drawing changes, so candidates are
    limited to columns that differ from the rest of their wall (_differs):
    two more lines than the wall usually has (glass lines added), or no
    hatching on a hatched wall (hatch stops). A stair outline, or a wall drawn
    with an extra outer line, reads the same all along, so it never qualifies.

    Windows that overlap one in `known` (e.g. from bridge_windows, whose gaps
    also contain glass lines) are skipped, so nothing is found twice.
    """

    min_run = mm_to_px(min_run_mm, dpi)
    min_width = mm_to_px(min_width_mm, dpi)
    known = known or []
    found: list[Opening] = []

    for wall in walls:
        dx, dy, nx, ny = axes = _axes(wall)
        low, high, across = _span(wall, *axes)
        t = np.arange(low, high, 1.0)

        if t.size < min_width:
            continue

        ink = _sample_strip(binary, t, across, 0.75 * wall.thickness_px, axes)
        runs = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, min_run), np.uint8)) > 0

        counts = _bands_per_column(runs)

        # Share of each column inked by short marks (hatching), averaged over a run's
        # length: hatch lines are spaced out, so single columns flicker.
        loose = (ink & ~runs).mean(axis=0)
        loose = np.convolve(loose, np.ones(min_run) / min_run, mode="same")

        # Close dips narrower than a window (a tick mark of jamb breaking a glass line).
        mask = (counts >= min_lines) & _differs(counts, loose)
        mask = cv2.morphologyEx(mask.astype(np.uint8)[np.newaxis, :], cv2.MORPH_CLOSE, np.ones((1, min_width), np.uint8))[0] > 0

        for a, b in _stretches(mask):
            if b - a < min_width or parallel_lines(ink[:, a:b]) < min_lines:
                continue

            low, high = float(t[a]), float(t[b - 1]) + 1.0

            if any(_overlaps(window, wall, low, high) for window in known):
                continue

            center = (low + high) / 2.0

            found.append(
                Opening(
                    kind=OpeningKind.WINDOW,
                    position=Point(x=center * dx + across * nx, y=center * dy + across * ny),
                    width_px=high - low,
                    wall_id=wall.id,
                )
            )

    return found


def _differs(
    counts: np.ndarray, loose: np.ndarray, extra_lines: int = 2, min_hatch: float = 0.05, hatch_drop: float = 0.5
) -> np.ndarray:
    """Which columns of a wall look different from the wall as a whole.

    'counts' is the number of lines per column along the wall, 'loose' the
    share of each column inked by short marks (hatchling). A column differs
    when it has 'extra_lines' more lines than the wall's median (glass lines
    added), or when the wall is hatched (median loose share at least
    'min_hatch') and the column holds at most 'hatch_drop' of that (hatch stops).
    """

    added = counts >= np.median(counts) + extra_lines
    wall_hatch = float(np.median(loose))
    unhatched = (loose <= hatch_drop * wall_hatch) if wall_hatch >= min_hatch else False

    return added | unhatched


def _overlaps(window: Opening, wall: Wall, low: float, high: float) -> bool:
    """Whether 'window' lies on 'wall' and overlaps the stretch low high along it."""

    dx, dy, nx, ny = axes = _axes(wall)
    _, _, across = _span(wall, *axes)
    t = window.position.x * dx + window.position.y * dy
    s = window.position.x * nx + window.position.y * ny

    if abs(s - across) > wall.thickness_px:
        return False

    half = window.width_px / 2

    return t - half < high and t + half > low


def bridge_windows(
    walls: list[Wall],
    binary: np.ndarray,
    dpi: float,
    max_gap_mm: float = 30.0,
    min_coverage: float = 0.8,
    angle_tolerance: float = 2.0,
) -> tuple[list[Wall], list[Opening]]:
    """Join wall pieces separated by windows, and record each window as an Opening.

    Two pieces are candidates when they are parallel within `angle_tolerance`
    degrees, their centrelines are within half a wall thickness of each other,
    and the gap between them is at most `max_gap_mm` on paper. A candidate gap
    is a window when a single line along the wall spans at least `min_coverage`
    of it (see gap_coverage). Gaps that fail are left open: they are doors or
    plain openings.

    Returns the walls, with bridged pieces merged, and the windows found.
    """

    max_gap = mm_to_px(max_gap_mm, dpi)
    remaining = sorted(walls, key=lambda w: length(w.start, w.end), reverse=True)
    merged: list[Wall] = []
    windows: list[Opening] = []

    while remaining:
        seed = remaining.pop(0)
        axes = _axes(seed)
        dx, dy, nx, ny = axes
        seed_angle = angle_degrees(seed.start, seed.end)
        _, _, seed_across = _span(seed, *axes)

        # Every remaining piece on the same line as the seed, in order along it.
        line = [seed]

        for wall in list(remaining):
            if angle_difference(seed_angle, angle_degrees(wall.start, wall.end)) > angle_tolerance:
                continue

            _, _, across = _span(wall, *axes)

            if abs(across - seed_across) <= max(seed.thickness_px, wall.thickness_px) / 2:
                line.append(wall)
                remaining.remove(wall)

        line.sort(key=lambda w: _span(w, *axes)[0])

        # Walk along the line, joining neighbors across window gaps.
        current = [line[0]]

        _, reach, _ = _span(line[0], *axes)  # how far along the line 'current' extends

        for wall in line[1:]:
            low, high, _ = _span(wall, *axes)

            # Measure from the furthest end so far, not the last piece's end: a short
            # piece lying within a longer one would otherwise move the gap back inside it.
            gap = low - reach

            # Sample a little beyond the faces: sills often sit on teh outer face line.
            half = 0.75 * max(w.thickness_px for w in (*current, wall))

            is_window = 0 < gap <= max_gap and (gap_coverage(binary, reach, low, seed_across, half, axes) >= min_coverage)

            if is_window or gap <= 0:
                if is_window:
                    center = (reach + low) / 2
                    windows.append(
                        Opening(
                            kind=OpeningKind.WINDOW,
                            position=Point(x=center * dx + seed_across * nx, y=center * dy + seed_across * ny),
                            width_px=gap,
                        )
                    )

                current.append(wall)
                reach = max(reach, high)
            else:
                merged.append(_join(current, axes))
                current = [wall]
                reach = high

        merged.append(_join(current, axes))

    return merged, _assign_windows(windows, merged)


def _join(pieces: list[Wall], axes: tuple[float, float, float, float]) -> Wall:
    """One wall spanning all pieces, with a length-weighted centerline and thickness."""

    if len(pieces) == 1:
        return pieces[0]

    dx, dy, nx, ny = axes
    spans = [_span(w, *axes) for w in pieces]
    weights = [high - low for low, high, _ in spans]
    total = sum(weights) or 1.0
    across = sum(a * w for (_, _, a), w in zip(spans, weights, strict=True)) / total
    thickness = sum(p.thickness_px * w for p, w in zip(pieces, weights, strict=True)) / total
    low = min(s[0] for s in spans)
    high = max(s[1] for s in spans)

    return Wall(
        start=Point(x=low * dx + across * nx, y=low * dy + across * ny),
        end=Point(x=high * dx + across * nx, y=high * dy + across * ny),
        thickness_px=thickness,
    )


def _assign_windows(windows: list[Opening], walls: list[Wall]) -> list[Opening]:
    """Attach each window to the wall it lies on (nearest centerline)."""

    def distance(window: Opening, wall: Wall) -> float:
        dx, dy, nx, ny = _axes(wall)
        low, high, across = _span(wall, dx, dy, nx, ny)
        t = window.position.x * dx + window.position.y * dy
        s = window.position.x * nx + window.position.y * ny
        outside = max(low - t, 0.0, t - high)

        return math.hypot(outside, s - across)

    return [w.model_copy(update={"wall_id": min(walls, key=lambda x: distance(w, x)).id}) for w in windows]
