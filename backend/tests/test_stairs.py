import numpy as np
import pytest

from blueprintgraph.detect.stairs import Stair, _share_inside, clear_channel, find_stairs, remove_stair_walls
from blueprintgraph.models import Point, Wall


def treads(image: np.ndarray, count: int = 8, step: int = 20) -> np.ndarray:
    """Draw 'count' horizontal treads., x=100..199, starting at y=100, 'step' px apart."""

    for k in range(count):
        image[100 + k * step : 102 + k * step, 100:200] = 255

    return image


def blank() -> np.ndarray:
    return np.zeros((300, 300), dtype=np.uint8)


def hollow_outline(image: np.ndarray) -> Wall:
    """A stair's side drawn as two thin lines with paper between, at x=90 and x=96"""

    image[90:250, 90:92] = 255
    image[90:250, 96:98] = 255

    return Wall(start=Point(x=94, y=90), end=Point(x=94, y=250), thickness_px=14)


def hatched_wall(image: np.ndarray) -> Wall:
    """A real wall beside the stair: faces at x=80 and x=95, diagonal thinking between."""

    image[90:250, 80:82] = 255
    image[90:250, 95:97] = 255

    for x in range(90, 250, 4):
        for y in range(13):
            if x + y < 250:
                image[x + y, 82 + y] = 255

    return Wall(start=Point(x=88, y=90), end=Point(x=88, y=250), thickness_px=16)


def test_stack_of_evenly_spaced_treads_is_a_stair() -> None:
    stairs = find_stairs(treads(blank()), dpi=200)

    assert len(stairs) == 1
    assert stairs[0].treads == 8
    assert stairs[0].step_px == pytest.approx(20, abs=4)
    assert stairs[0].x0 == pytest.approx(100, abs=2) and stairs[0].x1 == pytest.approx(200, abs=2)


def test_three_lines_are_not_a_stair() -> None:
    assert find_stairs(treads(blank(), count=3), dpi=200) == []


def test_unevenly_spaced_lines_are_not_a_stair() -> None:
    image = blank()

    for x in (100, 112, 150, 158, 210, 240):
        image[x : x + 2, 100:200] = 255

    assert find_stairs(image, dpi=200) == []


def test_hollow_outline_beside_treads_is_removed() -> None:
    image = treads(blank())
    outline = hollow_outline(image)
    walls = remove_stair_walls([outline], find_stairs(image, dpi=200), image)

    assert walls == []


def test_hatched_wall_beside_treads_stays() -> None:
    image = treads(blank())
    wall = hatched_wall(image)
    walls = remove_stair_walls([wall], find_stairs(image, dpi=200), image)

    assert walls == [wall]


def test_hollow_wall_away_from_stair_stays() -> None:
    image = blank()
    wall = hollow_outline(image)

    assert remove_stair_walls([wall], find_stairs(image, dpi=200), image) == [wall]


def test_clear_channel_tells_hollow_from_hatched_and_solid() -> None:
    hollow = blank()
    hatched = blank()
    solid = blank()
    solid[90:250, 80:97] = 255
    solid_wall = Wall(start=Point(x=88, y=90), end=Point(x=88, y=250), thickness_px=16)

    assert clear_channel(hollow, hollow_outline(hollow)) < 0.05
    assert clear_channel(hatched, hatched_wall(hatched)) > 0.2
    assert clear_channel(solid, solid_wall) == 1.0


def test_evenly_spaced_walls_are_not_treads() -> None:
    """Treads are thin lines. Parallel wall bands can be evenly spaced too (a row of
    closets), but they are thick ink, which find_stairs() removes before looking."""

    image = np.zeros((400, 400), dtype=np.uint8)

    for x in (60, 100, 140, 180):
        image[x : x + 10, 40:200] = 255

    for inset in (0, 20, 40):
        image[200 + inset : 222 + inset, 220 - inset : 390 - inset] = 255
        image[380 - inset : 382 - inset, 220 - inset : 390 - inset] = 255
        image[220 + inset : 382 - inset, 220 - inset : 222 - inset] = 255
        image[220 + inset : 382 - inset, 388 - inset : 390 - inset] = 255

    assert find_stairs(image, dpi=200) == []


def test_shallow_stack_of_lines_is_not_a_stair() -> None:
    """Furniture lie the end of a bed draws a few long lines close together:
    evenly spaced, but the stack is far shallower than the lines are long."""

    image = blank()

    for x in (100, 113, 126, 139):
        image[x : x + 2, 40:260] = 255

    assert find_stairs(image, dpi=200) == []


@pytest.mark.parametrize(
    ("x1", "y1", "x2", "y2", "share"),
    [
        (0, 50, 200, 50, 0.5),  # enters the box half-way along
        (120, 50, 180, 50, 1.0),  # wholly inside
        (300, 50, 400, 50, 0.0),  # wholly outside
        (50, 0, 150, 100, 0.5),  # diagonal, half inside
        (100, 50, 100, 50, 1.0),  # a single point inside
    ],
)
def test_share_inside_is_exact(x1: float, y1: float, x2: float, y2: float, share: float) -> None:
    stair = Stair(x0=110, y0=10, x1=190, y1=90, treads=5, step_px=10)  # grown by 10: x 100..200, y 0..100
    wall = Wall(start=Point(x=x1, y=y1), end=Point(x=x2, y=y2), thickness_px=5)

    assert _share_inside(wall, stair, margin=10) == pytest.approx(share)
