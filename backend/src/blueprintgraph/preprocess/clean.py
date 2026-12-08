import cv2
import numpy as np

from blueprintgraph.units import mm_to_px

# TODO The guard stops at 100mm on paper gap, which is a 10 meter opening at 1:100, so it protects almost nothing.
# It should be much cmaller, a few millimeters of paper., and the proper fix comes at Level 10 when you have the scale.

MAX_SAFE_GAP_MM = 100.0


def _kernel(millimeters: float, dpi: float) -> np.ndarray | None:
    """Elliptical structuring element sized in real-world units"""

    size = mm_to_px(millimeters, dpi)

    if size < 2:
        return None

    if size % 2 == 0:
        size += 1

    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def clean(
    binary: np.ndarray,
    dpi: float = 300.0,
    speckle_mm: float = 0.4,
    gap_mm: float = 0.8,
) -> np.ndarray:
    """Remove speckle and repair broken lines in a binary image"""

    if binary.ndim != 2:
        raise ValueError(f"Expected a 2D image, got {binary.ndim}D")

    if binary.dtype != np.uint8:
        raise ValueError(f"Expected a uint8 image, got {binary.dtype}")

    if not set(np.unique(binary)) <= {0, 255}:
        raise ValueError("Expected a binary image containing only 0 and 255")

    if gap_mm >= MAX_SAFE_GAP_MM:
        raise ValueError(
            f"gap_mm={gap_mm} would bridge openings as wide as a doorway; Keep it below {MAX_SAFE_GAP_MM}MM",
        )

    result = binary
    speckle_kernel = _kernel(speckle_mm, dpi)

    if speckle_kernel is not None:
        result = cv2.morphologyEx(result, cv2.MORPH_OPEN, speckle_kernel)

    gap_kernel = _kernel(gap_mm, dpi)

    if gap_kernel is not None:
        result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, gap_kernel)

    return result if result is not binary else binary.copy()
