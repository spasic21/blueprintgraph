import numpy as np
import pytest

from blueprintgraph.detect.masks import orientation_masks, wall_mask
from blueprintgraph.preprocess.pen import pen_width_px


def blank() -> np.ndarray:
    return np.zeros((300, 400), dtype=np.uint8)


def test_pen_width_of_a_three_pixel_line() -> None:
    image = blank()
    image[100:103, 50:350] = 255

    assert pen_width_px(image) == pytest.approx(3, abs=1)


def test_pen_width_rejects_blank_image() -> None:
    with pytest.raises(ValueError, match="no ink"):
        pen_width_px(blank())


def test_orientation_masks_separate_directions() -> None:
    image = blank()
    image[100:103, 50:350] = 255  # horizontal line
    image[20:280, 200:203] = 255  # vertical line

    horizontal, vertical = orientation_masks(image, dpi=48)

    assert horizontal[101, 100] == 255 and horizontal[200, 201] == 0
    assert vertical[200, 201] == 255 and vertical[101, 100] == 0


def test_wall_mask_keeps_a_thick_wall_and_drops_a_dimension_line() -> None:
    image = blank()
    image[20:22, 50:350] = 255  # thin dimension line, 2px
    image[100:112, 50:350] = 255  # solid wall, 12px
    image[200:202, 50:350] = 255  # another thin line, so the pen width reads as thin

    mask = wall_mask(image, dpi=48)

    assert mask[106, 200] == 255
    assert mask[21, 200] == 0


def test_wall_mask_drops_solid_marks_shorter_than_the_kernel() -> None:
    image = blank()
    image[50:52, 20:380] = 255  # a long thin line sets the pen width
    image[150:156, 100:106] = 255  # 6px solid square; the kernels are 9px long at 48 dpi

    assert wall_mask(image, dpi=48)[153, 103] == 0
