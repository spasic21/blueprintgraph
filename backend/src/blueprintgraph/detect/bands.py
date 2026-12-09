"""Band-based wall detection: walls as thick, straight runs of ink.

A wall is a band of ink thicker than a pen line, so hatching, solid fill and
wood grain all count, while dimension lines, text and outlines do not.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from blueprintgraph.detect.masks import orientation_masks, thick_ink
from blueprintgraph.models import Point, Wall
from blueprintgraph.settings import WallSettings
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
    settings: WallSettings = WallSettings(),
    thick: np.ndarray | None = None,
) -> BandDetection:
    """Find walls as thick horizontal and vertical bands of ink.

    Args:
        binary: ink-as-white binary image, as produced by binarize(). No other
            cleaning is needed: thick_ink() does its own, pen-relative cleaning.
        dpi: resolution of the source image.
        settings: the shortest wall, the thickest wall and the minimum
            length / thickness. The kernels used are at least
            kernel_thicknesses x max_thickness_mm long, so walls shorter than
            that may be lost: see the comment in the body.
        thick: thick_ink(binary), if already computed. Computed here if not given.
    """

    if thick is None:
        thick = thick_ink(binary)

    max_thickness = mm_to_px(settings.max_thickness_mm, dpi)

    # The line kernels must be longer than the thickest wall. Otherwise a thick
    # vertical wall survives the horizontal opening (and vice versa), and joins
    # the horizontal walls into one frame-shaped band with no meaningful centerline.
    kernel_mm = max(settings.min_length_mm, settings.kernel_thicknesses * settings.max_thickness_mm)
    horizontal, vertical = orientation_masks(thick, dpi, kernel_mm)

    walls: list[Wall] = []

    for mask, is_horizontal in ((horizontal, True), (vertical, False)):
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)

        for index in range(1, count):  # label 0 is the background
            wall, aspect = _band_to_wall(labels, index, stats, is_horizontal)

            if wall.thickness_px <= max_thickness and aspect >= settings.min_aspect:
                walls.append(wall)

    return BandDetection(thick=thick, horizontal=horizontal, vertical=vertical, walls=walls)
