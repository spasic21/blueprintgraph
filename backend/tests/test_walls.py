import numpy as np
import pytest

from blueprintgraph.detect.walls import detect_walls


# Ink-as-white image: one wall drawn as two faces 6px apart, plus one lone line
def make_plan() -> np.ndarray:
    image = np.zeros((300, 400), dtype=np.uint8)
    image[100:102, 40:360] = 255
    image[106:108, 40:360] = 255

    for x in range(40, 356, 4):
        for k in range(4):
            image[102 + k, x + k] = 255

    image[200:202, 40:360] = 255  # a lone line: stair thread, furniture edge, etc

    return image


def test_two_faces_become_one_wall_and_lone_line_is_dropped() -> None:
    result = detect_walls(make_plan(), dpi=48)

    assert len(result.walls) == 1

    wall = result.walls[0]

    assert wall.start.y == pytest.approx(104, abs=1)
    assert wall.end.y == pytest.approx(104, abs=1)
    assert wall.thickness_px == pytest.approx(6, abs=1)


def test_intermediate_results_are_kept() -> None:
    result = detect_walls(make_plan(), dpi=48)

    assert len(result.segments) >= len(result.merged) >= 3


def test_blank_image_gives_no_walls() -> None:
    result = detect_walls(np.zeros((300, 400), dtype=np.uint8), dpi=48)

    assert result.walls == []


# Two parallel lines with nothing between them: a bathtub edge, not a wall.
def test_hollow_outline_is_not_a_wall() -> None:
    image = np.zeros((300, 400), dtype=np.uint8)
    image[100:102, 40:360] = 255
    image[106:108, 40:360] = 255

    result = detect_walls(image, dpi=48)

    assert result.walls == []
