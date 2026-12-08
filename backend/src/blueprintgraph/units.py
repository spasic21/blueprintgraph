MM_PER_INCH = 25.4


def mm_to_px(millimeters: float, dpi: float) -> int:
    """Convert a real-world length to pixels at a given resolution"""

    if millimeters <= 0:
        raise ValueError(f"Length must be positive, got {millimeters}mm")

    if dpi <= 0:
        raise ValueError(f"Dpi must be positive, got {dpi}")

    return round(millimeters / MM_PER_INCH * dpi)

def mm2_to_px(square_millimeters: float, dpi: float) -> int:
    """Convert a real-world area to a number of pixels at a given resolution."""

    if square_millimeters <= 0:
        raise ValueError(f"Area must be positive, got {square_millimeters}mm2")

    if dpi <= 0:
        raise ValueError(f"Dpi must be positive, got {dpi}")

    return round(square_millimeters * (dpi / MM_PER_INCH) ** 2)