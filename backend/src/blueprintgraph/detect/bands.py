"""Band-based wall detection: walls as thick, straight runs of ink.

A wall is a band of ink thicker than a pen line, so hatching, solid fill and
wood grain all count, while dimension lines, text and outlines do not.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from blueprintgraph.detect.masks import orientation_masks, thick_ink
from blueprintgraph.detect.strip import strip_values
from blueprintgraph.geometry import Axes, angle_degrees, angle_difference, length, span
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


@dataclass(frozen=True)
class _Band:
    """One band of ink, measured along its own axis (x for horizontal bands, y for vertical ones)."""

    along: np.ndarray  # each position along the band, e.g. each column of a horizontal band
    centers: np.ndarray  # the middle of the band's ink at each of those positions
    low: float  # where the band starts along its axis
    high: float  # where it ends
    thickness: float  # mean thickness: area / length

    @property
    def length(self) -> float:
        return self.high - self.low + 1

    def slope(self, samples: int = 200) -> float:
        """How far the band's middle drifts across its axis per pixel along it.

        The median of the slopes between every pair of (up to 'samples') points
        along the band (a Theil-Sen fit). Unlike a least-squares fit, a short
        stretch of stray ink cannot tilt it, and on a square drawing, where
        most pairs lie level, it comes out exactly 0.
        """

        if len(self.along) < 2:
            return 0.0

        pick = np.linspace(0, len(self.along) - 1, min(len(self.along), samples)).astype(int)
        along, centers = self.along[pick], self.centers[pick]
        i, j = np.triu_indices(len(along), 1)

        return float(np.median((centers[j] - centers[i]) / (along[j] - along[i])))


def _measure_band(labels: np.ndarray, index: int, stats: np.ndarray, horizontal: bool) -> _Band:
    """Measure one band: the middle of its ink at each position along it."""

    x, y, width, height, area = stats[index]
    ys, xs = np.nonzero(labels[y : y + height, x : x + width] == index)
    along, across = (xs, ys) if horizontal else (ys, xs)

    # The middle of the ink at each position along the band.
    positions, inverse, counts = np.unique(along, return_inverse=True, return_counts=True)
    centers = np.bincount(inverse, weights=across) / counts
    offset = (x, y) if horizontal else (y, x)
    low = float(offset[0])
    length = float(width if horizontal else height)

    return _Band(
        along=positions + offset[0],
        centers=centers + offset[1],
        low=low,
        high=low + length - 1,
        thickness=float(area) / length,
    )


def _shared_slope(bands: list[_Band], extent: int) -> float:
    """The slope all walls of one direction share: the length-weighted median of the bands' own slopes.

    A drawing's walls are square to each other, so one direction has one slope:
    0 for a clean drawing, a little more for a slightly rotated scan. Each
    band's own fit is pulled by whatever ink touches it (fixtures, jambs,
    hatching); the median over all bands is not. A slope that would move a
    line by less than a pixel across the whole image ('extent') is noise, and
    is taken as exactly 0.
    """

    if not bands:
        return 0.0

    slopes = np.array([band.slope() for band in bands])
    weights = np.array([band.length for band in bands])
    order = np.argsort(slopes)
    cumulative = np.cumsum(weights[order])
    slope = float(slopes[order][np.searchsorted(cumulative, cumulative[-1] / 2)])

    return 0.0 if abs(slope) * extent < 1.0 else slope


def _band_to_wall(band: _Band, slope: float, horizontal: bool) -> Wall:
    """The band's centerline at the shared slope, through the median of its middles.

    The median, not the mean, so ink touching the wall along less than half its
    length (a fixture against it, say) does not shift the line.
    """

    offset = float(np.median(band.centers - slope * band.along))
    a = (band.low, offset + slope * band.low)
    b = (band.high, offset + slope * band.high)

    if not horizontal:
        a, b = a[::-1], b[::-1]

    return Wall(start=Point(x=a[0], y=a[1]), end=Point(x=b[0], y=b[1]), thickness_px=band.thickness)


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
        bands = [_measure_band(labels, index, stats, is_horizontal) for index in range(1, count)]  # 0 is background
        bands = [b for b in bands if b.thickness <= max_thickness and b.length / b.thickness >= settings.min_aspect]

        # Every wall of one direction gets the same slope (see _shared_slope).
        slope = _shared_slope(bands, mask.shape[1] if is_horizontal else mask.shape[0])
        walls.extend(_band_to_wall(band, slope, is_horizontal) for band in bands)

    return BandDetection(thick=thick, horizontal=horizontal, vertical=vertical, walls=walls)


def _merged_double(a: Wall, b: Wall, max_gap: float, max_thickness: float, settings: WallSettings) -> Wall | None:
    """'a' and 'b' as one wall, if they are two strips of the same wall; otherwise None."""

    if angle_difference(angle_degrees(a.start, a.end), angle_degrees(b.start, b.end)) > settings.double_angle_tolerance_degrees:
        return None

    axes = Axes.of_wall(a if length(a.start, a.end) >= length(b.start, b.end) else b)
    a_low, a_high, a_across = span(a, axes)
    b_low, b_high, b_across = span(b, axes)

    overlap = min(a_high, b_high) - max(a_low, b_low)
    shorter = min(a_high - a_low, b_high - b_low)

    if shorter <= 0 or overlap < settings.double_min_overlap * shorter:
        return None

    # Faces across the wall: each strip covers its centerline +/- half its thickness.
    near = min(a_across - a.thickness_px / 2, b_across - b.thickness_px / 2)
    far = max(a_across + a.thickness_px / 2, b_across + b.thickness_px / 2)
    gap = abs(a_across - b_across) - (a.thickness_px + b.thickness_px) / 2

    if gap > max_gap or far - near > max_thickness:
        return None

    low, high, middle = min(a_low, b_low), max(a_high, b_high), (near + far) / 2

    return Wall(start=axes.point(low, middle), end=axes.point(high, middle), thickness_px=far - near)


def merge_double_walls(walls: list[Wall], dpi: float, settings: WallSettings = WallSettings()) -> list[Wall]:
    """Merge walls drawn as two thin parallel strips into one wall.

    Some walls are drawn as two thin strips with a narrow gap between them:
    a sliding door's pocket, for one. Whether the band detector reads them as
    one wall or two depends on how narrow the gap is, so the same kind of wall
    can come out either way. Two pieces are merged when they are parallel,
    run alongside each other for most of the shorter one's length
    (`double_min_overlap`), the gap between their faces is at most
    `double_max_gap_mm` on paper, and together they are no thicker than
    `max_thickness_mm`. The merged wall spans both, from the outer face of one
    to the outer face of the other. Merging repeats until nothing more merges.
    """

    max_gap = mm_to_px(settings.double_max_gap_mm, dpi)
    max_thickness = mm_to_px(settings.max_thickness_mm, dpi)
    merged = list(walls)
    changed = True

    while changed:
        changed = False

        for i in range(len(merged)):
            for j in range(i + 1, len(merged)):
                joined = _merged_double(merged[i], merged[j], max_gap, max_thickness, settings)

                if joined is not None:
                    merged[i] = joined
                    del merged[j]
                    changed = True
                    break

            if changed:
                break

    return merged


def drop_text_walls(walls: list[Wall], binary: np.ndarray, settings: WallSettings = WallSettings()) -> list[Wall]:
    """Drop "walls" that are really bold lettering.

    Thick strokes of large or bold text (room names, dimensions) can pass for
    short walls. A real wall is drawn as one continuous piece of ink, joined to
    the walls around it, so the longest connected piece of ink under it is at
    least as long as the wall itself, usually far longer. Text is separate
    letters, each much shorter than the stroke running through them. A wall is
    kept when its longest piece of ink is at least `min_ink_ratio` times its length.
    """

    if not walls:
        return walls

    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    extent = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    extent[0] = 0  # label 0 is paper
    kept: list[Wall] = []

    for wall in walls:
        axes = Axes.of_wall(wall)
        low, high, across = span(wall, axes)
        under = strip_values(labels, np.arange(low, high + 1, 1.0), across, wall.thickness_px / 2, axes)
        longest = int(extent[np.unique(under)].max())

        if longest >= settings.min_ink_ratio * (high - low):
            kept.append(wall)

    return kept
