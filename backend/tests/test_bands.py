import numpy as np
import pytest

from blueprintgraph.detect.bands import detect_walls_from_bands, drop_text_walls, merge_double_walls
from blueprintgraph.models import Point, Wall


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


def strip(x1: float, y1: float, x2: float, y2: float, thickness: float) -> Wall:
    return Wall(start=Point(x=x1, y=y1), end=Point(x=x2, y=y2), thickness_px=thickness)


def test_two_thin_strips_close_together_merge_into_one_wall_between_their_outer_faces() -> None:
    top, bottom = strip(100, 100, 400, 100, 16), strip(100, 129, 400, 129, 18)  # faces 11px apart

    merged = merge_double_walls([top, bottom], dpi=402)

    assert len(merged) == 1
    assert merged[0].thickness_px == pytest.approx(138 - 92)  # outer faces at y=92 and y=138
    assert merged[0].start.y == pytest.approx(115) and merged[0].end.x == pytest.approx(400)


@pytest.mark.parametrize(
    "second",
    [
        strip(100, 200, 400, 200, 16),  # far apart: two walls with a space between them
        strip(330, 129, 600, 129, 18),  # close, but alongside for only a short stretch
        strip(100, 100, 100, 400, 16),  # not parallel
    ],
    ids=["far-apart", "little-overlap", "perpendicular"],
)
def test_strips_that_are_not_one_wall_stay_separate(second: Wall) -> None:
    first = strip(100, 100, 400, 100, 16)

    assert merge_double_walls([first, second], dpi=402) == [first, second]


def test_merged_wall_may_not_be_thicker_than_the_thickest_wall() -> None:
    walls = [strip(100, 100, 400, 100, 60), strip(100, 175, 400, 175, 60)]  # 150px together

    assert merge_double_walls(walls, dpi=402) == walls


def test_wall_of_continuous_ink_is_kept_but_lettering_is_dropped() -> None:
    """A solid bar is one piece of ink. Six 6px-wide letters with 2px gaps make a
    'stroke' 46px long, but each piece of ink in it is only 6px wide."""

    image = np.zeros((200, 300), dtype=np.uint8)
    image[40:50, 20:120] = 255  # a wall: one bar
    for x in range(150, 196, 8):  # lettering: separate blocks along one line
        image[40:50, x : x + 6] = 255

    wall = strip(20, 45, 119, 45, 10)
    text = strip(150, 45, 195, 45, 10)

    assert drop_text_walls([wall, text], image) == [wall]


def test_ink_touching_part_of_a_wall_does_not_tilt_or_shift_it() -> None:
    image = blank()
    add_thin_lines(image)
    image[100:110, 40:360] = 255  # 10px wall
    image[110:118, 280:340] = 255  # a fixture against its lower face, near one end

    walls = detect_walls_from_bands(image, dpi=48).walls
    wall = max(walls, key=lambda w: abs(w.end.x - w.start.x))

    assert wall.start.y == wall.end.y  # exactly horizontal
    assert wall.start.y == pytest.approx(104.5, abs=0.5)  # on the wall, not pulled towards the fixture


def test_walls_of_a_slightly_rotated_drawing_share_its_slope() -> None:
    image = blank()
    add_thin_lines(image)
    slope = 0.01  # about 0.6 degrees, as in a scan

    for x in range(40, 360):
        for top in (60, 160):  # two horizontal walls
            y = round(top + slope * x)
            image[y : y + 10, x] = 255

    walls = [w for w in detect_walls_from_bands(image, dpi=48).walls if abs(w.end.x - w.start.x) > 100]

    assert len(walls) == 2

    for wall in walls:
        assert (wall.end.y - wall.start.y) / (wall.end.x - wall.start.x) == pytest.approx(slope, abs=0.002)
