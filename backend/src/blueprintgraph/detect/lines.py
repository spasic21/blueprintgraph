import cv2
import numpy as np

from blueprintgraph.models import Point
from blueprintgraph.units import mm_to_px


# Find candidate line segments in a cleaned binary image
def detect_segments(
    binary: np.ndarray,
    dpi: float = 300.0,
    min_length_mm: float = 200.0,
    max_gap_mm: float = 3.0,
    min_ink_mm: float = 16.0,
) -> list[tuple[Point, Point]]:
    lines = cv2.HoughLinesP(
        binary,
        rho=1,
        theta=np.pi / 180,
        threshold=mm_to_px(min_ink_mm, dpi),
        minLineLength=mm_to_px(min_length_mm, dpi),
        maxLineGap=mm_to_px(max_gap_mm, dpi),
    )

    if lines is None:
        return []

    return [(Point(x=x1, y=y1), Point(x=x2, y=y2)) for x1, y1, x2, y2 in lines.reshape(-1, 4)]
