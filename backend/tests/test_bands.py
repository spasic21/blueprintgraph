import numpy as np
import pytest

from blueprintgraph.detect.bands import detect_walls_from_bands


def blank() -> np.ndarray:
    return np.zeros((300, 400), dtype=np.uint8)


def add_thin_lines(image: np.ndarray) -> None:
    """Thin 2px lines, so the measured pen width is that of a normal pen."""

    image[280:282, 20:380] = 255
    image[290:292, 20:380] = 255


def test_solid_wall_becomes_one_wall_on_its_centerline() -> None:
    image = blank()
    add_thin_lines(image)
    image[100:110, 40:360] = 255  # 10px solid wall

    walls = detect_walls_from_bands(image, dpi=48).walls

    assert len(walls) == 1
    assert walls[0].start.y == pytest.approx(104.5, abs=1)
    assert walls[0].thickness_px == pytest.approx(10, abs=1)


def test_thin_dimension_line_is_not_a_wall() -> None:
    image = blank()
    add_thin_lines(image)
    image[60:62, 40:360] = 255  # a long 2px dimension line

    assert detect_walls_from_bands(image, dpi=48).walls == []


def test_boxy_solid_block_is_not_a_wall() -> None:
    image = blank()
    add_thin_lines(image)
    image[100:130, 100:130] = 255  # 30 x 30 solid block, like a chimney

    assert detect_walls_from_bands(image, dpi=48).walls == []


def test_room_of_thick_walls_gives_four_walls_not_one_frame() -> None:
    """Regression: kernels shorter than the wall thickness merged a rom into one band."""

    image = blank()
    add_thin_lines(image)

    # 11px thick: under the 12px maximum at 48 DPI, but over the old 9px kernel
    image[40:51, 40:360] = 255  # top
    image[200:211, 40:360] = 255  # bottom
    image[40:211, 40:51] = 255  # left
    image[40:211, 349:360] = 255  # right

    walls = detect_walls_from_bands(image, dpi=48).walls

    assert len(walls) == 4
