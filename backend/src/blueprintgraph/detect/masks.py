"""Wall masks: keep only thick, long, horizontal or vertical ink.

Input is a binary image with ink as white (255), as produced by binarize().
"""

import cv2
import numpy as np

from blueprintgraph.preprocess.pen import pen_width_px
from blueprintgraph.settings import InkSettings
from blueprintgraph.units import mm_to_px


def _odd(size: float) -> int:
    """Round a kernel size to an odd integer of at least 3, so it has a center pixel."""

    return max(round(size) | 1, 3)


def thick_ink(binary: np.ndarray, settings: InkSettings = InkSettings(), pen: float | None = None) -> np.ndarray:
    """Keep only ink that is thicker than a single pen line.

    A closing first joins hatching or grain strokes into solid bands. An
    opening then removes anything narrower than 'settings.min_wall_pens' pen widths:
    dimension lines, lettering, door swings, outlines. Both kernels scale with
    the measured pen width, so the same settings work across resolutions.
    Pass 'pen' if it is already known, to skip measuring it again.
    """

    if pen is None:
        pen = pen_width_px(binary)

    fill = cv2.getStructuringElement(cv2.MORPH_RECT, (_odd(settings.fill_pens * pen),) * 2)
    thin = cv2.getStructuringElement(cv2.MORPH_RECT, (_odd(settings.min_wall_pens * pen),) * 2)
    filled = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, fill)

    return cv2.morphologyEx(filled, cv2.MORPH_OPEN, thin)


def line_kernels(dpi: float, min_length_mm: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    """Horizontal and vertical structuring elements 'min_length_mm' long on paper."""

    length = max(mm_to_px(min_length_mm, dpi), 3)
    horizontal = cv2.getStructuringElement(cv2.MORPH_RECT, (length, 1))
    vertical = cv2.getStructuringElement(cv2.MORPH_RECT, (1, length))

    return horizontal, vertical


def orientation_masks(binary: np.ndarray, dpi: float, min_length_mm: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    """Split ink into horizontal and vertical runs at least 'min_length_mm' long.

    Opening with a one-pixel-thick kernel keeps only ink that can contain the
    kernel. Text, arcs and diagonals are removed; long straight lines survive
    whatever their thickness, which is why thick_ink() must run first.
    """

    horizontal_kernel, vertical_kernel = line_kernels(dpi, min_length_mm)
    horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel)
    vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel)

    return horizontal, vertical


def wall_mask(binary: np.ndarray, dpi: float, min_length_mm: float = 5.0) -> np.ndarray:
    """Thick horizontal or vertical ink: a mask of the drawing's walls.

    Limitation: walls at other angles are removed by the orientation step.
    """

    horizontal, vertical = orientation_masks(thick_ink(binary), dpi, min_length_mm)

    return cv2.bitwise_or(horizontal, vertical)
