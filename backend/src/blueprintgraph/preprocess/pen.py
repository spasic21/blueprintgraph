"""Measure the drawing's pen width, so thresholds can scale with the drawing."""

import cv2
import numpy as np


def pen_width_px(binary: np.ndarray) -> float:
    """Typical stroke width in pixels, for an ink-as-white binary image.

    The distance transform gives each ink pixel its distance to the nearest
    paper pixel. Along the center of a stroke that distance peaks at half the
    stroke's width, so twice the median of those peaks is the typical width.
    Using the median keeps the result stable when thick walls and solid fills
    are mixed in with thin lines.
    """

    ink = (binary > 0).astype(np.uint8)

    if not ink.any():
        raise ValueError("Image contains no ink")

    distance = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
    ridge = (distance > 0) & (distance >= cv2.dilate(distance, np.ones((3, 3), np.uint8)))

    return float(np.median(2 * distance[ridge]))
