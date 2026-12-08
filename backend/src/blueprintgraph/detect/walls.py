import math
from dataclasses import dataclass

import numpy as np

from blueprintgraph.detect.geometry import (
    Segment,
    group_collinear,
    merge_collinear,
    pair_walls,
    suppress_overlapping,
)
from blueprintgraph.detect.lines import detect_segments
from blueprintgraph.models import Wall
from blueprintgraph.units import MM_PER_INCH, mm_to_px

"""Fraction of pixels between a wall's two faces that are ink.

Samples a grid of points along the wall and across its interior, staying
'margin_px' away from each face so the face lines themselves are not
counted. A hatched wall scores well above zero; a hollow outline, such as
a bathtub edge or a railing drawn as two lines, scores close to zero.
"""


def ink_between_faces(binary: np.ndarray, wall: Wall, margin_px: float) -> float:
    dx, dy = wall.end.x - wall.start.x, wall.end.y - wall.start.y
    wall_length = math.hypot(dx, dy)

    if wall_length == 0:
        return 0.0

    ux, uy = dx / wall_length, dy / wall_length  # along the wall
    nx, ny = -uy, ux  # across the wall

    half = max(wall.thickness_px / 2 - margin_px, 0.0)
    along = np.arange(0.0, wall_length + 1.0)
    across = np.arange(-half, half + 1e-9, 1.0) if half >= 1 else np.array([0.0])
    t, o = np.meshgrid(along, across)

    xs = np.rint(wall.start.x + t * ux + o * nx).astype(int)
    ys = np.rint(wall.start.y + t * uy + o * ny).astype(int)
    height, width = binary.shape
    inside = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)

    if not inside.any():
        return 0.0

    return float((binary[ys[inside], xs[inside]] > 0).mean())


# Walls plus the intermediate results, kept for debugging and evaluation
@dataclass(frozen=True)
class WallDetection:
    segments: list[Segment]
    merged: list[Segment]
    walls: list[Wall]


"""Find walls in a cleaned, ink-as-white binary image.

    All lengths are paper millimetres, converted to pixels using `dpi`.

    Args:
        binary: cleaned binary image, as produced by clean().
        dpi: resolution of the source image.
        min_segment_mm: shortest line segment worth considering.
        min_ink_mm: minimum length of ink supporting a line before Hough
            reports it.
        merge_gap_mm: largest break along a wall face that gets bridged.
            Keep it below a doorway's width on paper.
        min_thickness_mm: thinnest wall, as the distance between its faces.
        max_thickness_mm: thickest wall.
        min_ink_fraction: walls with less ink than this between their faces
            are dropped as hollow outlines (bathtubs, railings, furniture).
        face_margin_mm: how far inside each face the ink sampling starts, so
            the face lines themselves are not counted.
"""


def detect_walls(
    binary: np.ndarray,
    dpi: float,
    min_segment_mm: float = 15.0,
    min_ink_mm: float = 16.0,
    merge_gap_mm: float = 2.0,
    min_thickness_mm: float = 1.0,
    max_thickness_mm: float = 6.5,
    min_ink_fraction: float = 0.1,
    face_margin_mm: float = 0.8,
) -> WallDetection:
    segments = detect_segments(
        binary,
        dpi=dpi,
        min_length_mm=min_segment_mm,
        min_ink_mm=min_ink_mm,
    )
    merge_gap = mm_to_px(merge_gap_mm, dpi)
    merged = [piece for group in group_collinear(segments) for piece in merge_collinear(group, merge_gap)]
    max_thickness = mm_to_px(max_thickness_mm, dpi)
    paired = pair_walls(
        merged,
        min_thickness=mm_to_px(min_thickness_mm, dpi),
        max_thickness=max_thickness,
    )

    # Two parallel walls closer together than a wall is thick cannot both be real
    unique = suppress_overlapping(paired, max_distance=max_thickness)

    # Real walls are hatched or filled; two parallel lines with nothing between
    # them are a fixture or furniture outline.
    margin_px = face_margin_mm / MM_PER_INCH * dpi
    walls = [w for w in unique if ink_between_faces(binary, w, margin_px) >= min_ink_fraction]

    return WallDetection(segments=segments, merged=merged, walls=walls)
