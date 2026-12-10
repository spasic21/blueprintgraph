"""Find windows in walls and bridge them, so a wall runs continuously past its windows.

Walls from detect_walls_from_bands() break wherever the drawing's wall band is
interrupted. Some breaks are doors and must stay open; others are windows, which
a wall should run through. A window's glass and sill lines run along the wall
across the whole gap, while a doorway is empty apart from the door leaf and the
end of its swing arc. That difference is what bridge_windows() measures.
"""

import math

import cv2
import numpy as np

from blueprintgraph.detect.strip import sample_strip
from blueprintgraph.geometry import Axes, angle_degrees, angle_difference, length, span
from blueprintgraph.models import Opening, OpeningKind, Wall
from blueprintgraph.settings import WindowSettings
from blueprintgraph.units import mm_to_px


def gap_coverage(
    binary: np.ndarray,
    along_from: float,
    along_to: float,
    across: float,
    half_width: float,
    axes: Axes,
    settings: WindowSettings = WindowSettings(),
) -> float:
    """How completely the best single line along the gap spans it, from 0 to 1.

    Samples the strip 'half_width' either side of the wall's centerline, from
    'along_from' to 'along_to' along the wall, ignoring 'settings.end_margin' of the gap at
    each end where jamb lines sit. For each row of the strip (a line parallel to
    the wall), measures the fraction of the gap that row's ink covers, and
    returns the best row. A window's sill or glass line spans the gap, so it
    scores near 1; a doorway holds only crossing lines (leaf, arc), so it does not.
    Each row also counts ink one pixel to either side, to tolerate slight tilt.
    """

    gap = along_to - along_from

    if gap <= 0:
        return 0.0

    margin = settings.end_margin * gap
    t = np.arange(along_from + margin, along_to - margin, 1.0)

    if t.size == 0:
        return 0.0

    ink = sample_strip(binary, t, across, half_width, axes)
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


def parallel_lines(ink: np.ndarray, settings: WindowSettings = WindowSettings()) -> int:
    """How many separate straight lines run the length of a straightened strip.

    Works on each row's coverage (the fraction of the strip's length it inks).
    A line is a row reaching 'line_coverage'; the next line only counts after
    coverage has dropped to 'clear_gap' or below, i.e. after clear paper between them. Ruled
    glass and face lines reach near 1 with white between them. Hatching fills
    the wall's interior partly in every row, so it never reaches a line and
    never leaves a clear gap: a hatched wall reads only its faces.
    """

    count = 0
    ready = True

    for coverage in ink.mean(axis=1):
        if ready and coverage >= settings.line_coverage:
            count += 1
            ready = False
        elif coverage <= settings.clear_gap:
            ready = True

    return count


def find_inline_windows(
    walls: list[Wall],
    binary: np.ndarray,
    dpi: float,
    known: list[Opening] | None = None,
    settings: WindowSettings = WindowSettings(),
) -> list[Opening]:
    """Find windows drawn inside an unbroken wall, as glass lines between its faces.

    Some drawings show a window as glass lines running inside the wall band,
    with no break in the wall, so bridge_windows() never sees a gap. Each wall
    is checked on a strip sampled along it (`strip_thicknesses` of its
    thickness either side, so both face lines are inside):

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

    min_lines = settings.min_lines
    min_run = mm_to_px(settings.min_run_mm, dpi)
    min_width = mm_to_px(settings.min_width_mm, dpi)
    known = known or []
    found: list[Opening] = []

    for wall in walls:
        axes = Axes.of_wall(wall)
        low, high, across = span(wall, axes)
        t = np.arange(low, high, 1.0)

        if t.size < min_width:
            continue

        ink = sample_strip(binary, t, across, settings.strip_thicknesses * wall.thickness_px, axes)
        runs = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, min_run), np.uint8)) > 0

        counts = _bands_per_column(runs)

        # Share of each column inked by short marks (hatching), averaged over a run's
        # length: hatch lines are spaced out, so single columns flicker.
        loose = (ink & ~runs).mean(axis=0)
        loose = np.convolve(loose, np.ones(min_run) / min_run, mode="same")

        # Close dips narrower than a window (a tick mark of jamb breaking a glass line).
        mask = (counts >= min_lines) & _differs(counts, loose, settings)
        mask = cv2.morphologyEx(mask.astype(np.uint8)[np.newaxis, :], cv2.MORPH_CLOSE, np.ones((1, min_width), np.uint8))[0] > 0

        for a, b in _stretches(mask):
            if b - a < min_width or parallel_lines(ink[:, a:b], settings) < min_lines:
                continue

            low, high = float(t[a]), float(t[b - 1]) + 1.0

            if any(_overlaps(window, wall, low, high) for window in known):
                continue

            center = (low + high) / 2.0

            found.append(
                Opening(
                    kind=OpeningKind.WINDOW,
                    position=axes.point(center, across),
                    width_px=high - low,
                    wall_id=wall.id,
                )
            )

    return found


def _differs(counts: np.ndarray, loose: np.ndarray, settings: WindowSettings) -> np.ndarray:
    """Which columns of a wall look different from the wall as a whole.

    'counts' is the number of lines per column along the wall, 'loose' the
    share of each column inked by short marks (hatching). A column differs
    when it has 'extra_lines' more lines than the wall's median (glass lines
    added), or when the wall is hatched (median loose share at least
    'min_hatch') and the column holds at most 'hatch_drop' of that (hatch stops).
    """

    added = counts >= np.median(counts) + settings.extra_lines
    wall_hatch = float(np.median(loose))
    unhatched = (loose <= settings.hatch_drop * wall_hatch) if wall_hatch >= settings.min_hatch else False

    return added | unhatched


def _overlaps(window: Opening, wall: Wall, low: float, high: float) -> bool:
    """Whether 'window' lies on 'wall' and overlaps the stretch low high along it."""

    axes = Axes.of_wall(wall)
    _, _, across = span(wall, axes)
    t = axes.along(window.position)
    s = axes.across(window.position)

    if abs(s - across) > wall.thickness_px:
        return False

    half = window.width_px / 2

    return t - half < high and t + half > low


def bridge_windows(
    walls: list[Wall],
    binary: np.ndarray,
    dpi: float,
    settings: WindowSettings = WindowSettings(),
) -> tuple[list[Wall], list[Opening]]:
    """Join wall pieces separated by windows, and record each window as an Opening.

    Two pieces are candidates when they are parallel within `angle_tolerance_degrees`
    degrees, their centrelines are within half a wall thickness of each other,
    and the gap between them is at most `max_gap_mm` on paper. A candidate gap
    is a window when a single line along the wall spans at least `min_coverage`
    of it (see gap_coverage). Gaps that fail are left open: they are doors or
    plain openings.

    Returns the walls, with bridged pieces merged, and the windows found.
    """

    max_gap = mm_to_px(settings.max_gap_mm, dpi)
    ordered = sorted(walls, key=lambda w: length(w.start, w.end), reverse=True)
    taken = [False] * len(ordered)  # already part of a line
    merged: list[Wall] = []
    windows: list[Opening] = []

    for i, seed in enumerate(ordered):
        if taken[i]:
            continue

        axes = Axes.of_wall(seed)
        seed_angle = angle_degrees(seed.start, seed.end)
        _, _, seed_across = span(seed, axes)

        # Every remaining piece on the same line as the seed, in order along it.
        line = [seed]

        for j in range(i + 1, len(ordered)):
            wall = ordered[j]

            if taken[j] or angle_difference(seed_angle, angle_degrees(wall.start, wall.end)) > settings.angle_tolerance_degrees:
                continue

            _, _, across = span(wall, axes)

            if abs(across - seed_across) <= max(seed.thickness_px, wall.thickness_px) / 2:
                line.append(wall)
                taken[j] = True

        line.sort(key=lambda w: span(w, axes)[0])

        # Walk along the line, joining neighbors across window gaps.
        current = [line[0]]

        _, reach, _ = span(line[0], axes)  # how far along the line 'current' extends

        for wall in line[1:]:
            low, high, _ = span(wall, axes)

            # Measure from the furthest end so far, not the last piece's end: a short
            # piece lying within a longer one would otherwise move the gap back inside it.
            gap = low - reach

            # Sample a little beyond the faces: sills often sit on the outer face line.
            half = settings.strip_thicknesses * max(w.thickness_px for w in (*current, wall))

            is_window = 0 < gap <= max_gap and (
                gap_coverage(binary, reach, low, seed_across, half, axes, settings) >= settings.min_coverage
            )

            if is_window or gap <= 0:
                if is_window:
                    center = (reach + low) / 2
                    windows.append(
                        Opening(
                            kind=OpeningKind.WINDOW,
                            position=axes.point(center, seed_across),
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


def _join(pieces: list[Wall], axes: Axes) -> Wall:
    """One wall spanning all pieces, with a length-weighted centerline and thickness."""

    if len(pieces) == 1:
        return pieces[0]

    spans = [span(w, axes) for w in pieces]
    weights = [high - low for low, high, _ in spans]
    total = sum(weights) or 1.0
    across = sum(a * w for (_, _, a), w in zip(spans, weights, strict=True)) / total
    thickness = sum(p.thickness_px * w for p, w in zip(pieces, weights, strict=True)) / total
    low = min(s[0] for s in spans)
    high = max(s[1] for s in spans)

    return Wall(
        start=axes.point(low, across),
        end=axes.point(high, across),
        thickness_px=thickness,
    )


def _assign_windows(windows: list[Opening], walls: list[Wall]) -> list[Opening]:
    """Attach each window to the wall it lies on (nearest centerline)."""

    def distance(window: Opening, wall: Wall) -> float:
        axes = Axes.of_wall(wall)
        low, high, across = span(wall, axes)
        t = axes.along(window.position)
        s = axes.across(window.position)
        outside = max(low - t, 0.0, t - high)

        return math.hypot(outside, s - across)

    return [w.model_copy(update={"wall_id": min(walls, key=lambda x: distance(w, x)).id}) for w in windows]
