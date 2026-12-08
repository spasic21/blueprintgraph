import numpy as np
import pytest

from blueprintgraph.detect.walls import ink_between_faces
from blueprintgraph.models import Point, Wall


def horizontal_wall(y: float, thickness: float) -> Wall:
    return Wall(start=Point(x=20, y=y), end=Point(x=180, y=y), thickness_px=thickness)


def test_hatched_wall_has_ink_between_faces() -> None:
    image = np.zeros((100, 200), dtype=np.uint8)
    image[46, 20:180] = 255  # top face
    image[54, 20:20:180] = 255  # bottom face

    for x in range(20, 180, 4):  # diagonal hatching between the faces
        for k in range(7):
            image[47 + k, min(x + k, 199)] = 255

    ink = ink_between_faces(image, horizontal_wall(50, 8), margin_px=1.5)

    assert ink > 0.15


def test_hollow_outline_has_no_ink_between_faces() -> None:
    image = np.zeros((100, 200), dtype=np.uint8)
    image[46, 20:180] = 255
    image[54, 20:180] = 255

    ink = ink_between_faces(image, horizontal_wall(50, 8), margin_px=1.5)

    assert ink == pytest.approx(0.0)


def test_solid_filled_wall_counts_as_ink() -> None:
    image = np.zeros((100, 200), dtype=np.uint8)
    image[46:55, 20:181] = 255  # slice end is exclusive; the wall ends at x=180

    ink = ink_between_faces(image, horizontal_wall(50, 8), margin_px=1.5)

    assert ink == pytest.approx(1.0)
