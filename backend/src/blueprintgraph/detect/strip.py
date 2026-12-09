"""Sample the ink in a strip along a wall, straightened out.

Window and stair checks both look at the lines that run along a wall. Sampling
the image on the wall's own axes turns those lines into rows of a small array,
however the wall is tilted.
"""

import math

import numpy as np

from blueprintgraph.geometry import Axes


def sample_strip(binary: np.ndarray, t: np.ndarray, across: float, half_width: float, axes: Axes) -> np.ndarray:
    """The ink in a strip along a wall, straightened out: rows across, columns along.

    't' holds the positions along the wall to sample; the strip covers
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
