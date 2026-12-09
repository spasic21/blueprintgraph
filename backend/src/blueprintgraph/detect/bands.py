"""Band-based wall detection: walls as thick, straight runs of ink.

The alternative to detect_walls() in walls.py, which pairs thin facelines.
Here a wall is a band of ink thicker than a pen line, so hatching, solid fill
and wood grain all count, while dimension lines, text and outlines do not.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from blueprintgraph.detect.masks import orientation_masks, thick_ink
from blueprintgraph.models import Point, Wall
from blueprintgraph.units import mm_to_px


@dataclass(frozen=True)
class BandDetection:
    """Walls plus the masks they came from, kept for debugging."""

    thick: np.ndarray
    horizontal: np.ndarray
    vertical: np.ndarray
    walls: list[Wall]


def _band_to_wall(labels: np.ndarray, index: int, stats: np.ndarray, horizontal: bool) -> tuple[Wall, float]:
    """Fit a centerline to one band. Returns the wall and its length/thickness ratio."""

    x, y, width, height, area = stats[index]
    ys, xs = np.nonzero(labels[y : y + height, x : x + width] == index)
    xs, ys = xs + x, ys + y

    if horizontal:
        length = float(width)
        slope, intercept = np.polyfit(xs, ys, 1)
        start = Point(x=x, y=intercept + slope * x)
        end = Point(x=x + width - 1, y=intercept + slope * (x + width - 1))
    else:
        length = float(height)
        slope, intercept = np.polyfit(ys, xs, 1)
        start = Point(x=intercept + slope * y, y=y)
        end = Point(x=intercept + slope * (y + height - 1), y=y + height - 1)

    thickness = float(area) / length

    return Wall(start=start, end=end, thickness_px=thickness), length / thickness


def detect_walls_from_bands(
    binary: np.ndarray,
    dpi: float,
    min_length_mm: float = 5.0,
    max_thickness_mm: float = 6.5,
    min_aspect: float = 2.5,
    thick: np.ndarray | None = None,
) -> BandDetection:
    """Find walls as thick horizontal and vertical bands of ink.

    Args:
        binary: ink-as-white binary image, as produced by binarize(). Do not
            run clean() first: thick_ink() does its own, pen-relative cleaning.
        dpi: resolution of the source image.
        min_length_mm: shortest wall, on paper. The kernels used are at least
            1.5 times max_thickness_mm, so short walls may be lost: see the
            comment in the body.
        max_thickness_mm: thickest wall, on paper. Bands thicker than this are
            dropped, and it sets the minimum kernel length.
        min_aspect: minimum length divided by thickness. Walls are long and
            thin; chimneys, columns and filled symbols are boxy.
        thick: thick_ink(binary), if already computed. Computed here if not given.
    """

    if thick is None:
        thick = thick_ink(binary)

    max_thickness = mm_to_px(max_thickness_mm, dpi)

    # The line kernels must be longer than the thickest wall. Otherwise a thick
    # vertical wall survives the horizontalopening (and vice versa), and joins
    # the horizontal walls into one frame-shaped band with no meaningful centerline.
    kernel_mm = max(min_length_mm, 1.5 * max_thickness_mm)
    horizontal, vertical = orientation_masks(thick, dpi, kernel_mm)

    walls: list[Wall] = []

    for mask, is_horizontal in ((horizontal, True), (vertical, False)):
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)

        for index in range(1, count):  # label 0 is the background
            wall, aspect = _band_to_wall(labels, index, stats, is_horizontal)

            if wall.thickness_px <= max_thickness and aspect >= min_aspect:
                walls.append(wall)

    return BandDetection(thick=thick, horizontal=horizontal, vertical=vertical, walls=walls)
