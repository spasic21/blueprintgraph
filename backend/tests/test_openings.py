import numpy as np
import pytest

from blueprintgraph.detect.openings import bridge_windows
from blueprintgraph.models import OpeningKind, Point, Wall


def wall(x1: float, x2: float, y: float = 100, thickness: float = 10) -> Wall:
    return Wall(start=Point(x=x1, y=y), end=Point(x=x2, y=y), thickness_px=thickness)


def plan_with_gap() -> np.ndarray:
    """A 10px wall from x=20 to x=380 with a gap from 150 to 250."""

    image = np.zeros((200, 400), dtype=np.uint8)
    image[95:105, 20:150] = 255
    image[95:105, 250:380] = 255

    return image


PIECES = [wall(20, 149), wall(250, 379)]


def test_window_gap_is_bridged_and_recorded() -> None:
    image = plan_with_gap()
    image[97, 150:250] = 255  # glass lines running along the wall, across the gap
    image[102, 150:250] = 255

    walls, windows = bridge_windows(PIECES, image, dpi=200)

    assert len(walls) == 1
    assert walls[0].start.x == pytest.approx(20) and walls[0].end.x == pytest.approx(379)
    assert len(windows) == 1
    assert windows[0].kind is OpeningKind.WINDOW
    assert windows[0].position.x == pytest.approx(199.5, abs=1)
    assert windows[0].wall_id == walls[0].id


def test_empty_door_gap_stays_open() -> None:
    walls, windows = bridge_windows(PIECES, plan_with_gap(), dpi=200)

    assert len(walls) == 2
    assert windows == []


def test_door_leaf_and_arc_do_not_make_a_window() -> None:
    image = plan_with_gap()
    image[100:200, 150:152] = 255  # door leaf, perpendicular to the wall at the hinge

    for x in range(150, 250):  # swing arc, crossing the wall line only near the far jamb
        y = 100 + int(np.sqrt(max(100**2 - (x - 150) ** 2, 0)))
        image[min(y, 199), x] = 255

    walls, windows = bridge_windows(PIECES, image, dpi=200)

    assert len(walls) == 2
    assert windows == []


def test_gap_longer_than_a_window_stays_open() -> None:
    image = np.zeros((200, 1400), dtype=np.uint8)
    image[97, 0:1400] = 255  # one long line, as if a window spanned the whole gap
    pieces = [wall(20, 149), wall(1250, 1379)]  # a gap of 1100px: 140mm at 200 DPI, far over 30mm
    walls, windows = bridge_windows(pieces, image, dpi=200)

    assert len(walls) == 2
    assert windows == []


def test_parallel_walls_on_different_lines_are_not_joined() -> None:
    image = plan_with_gap()
    pieces = [wall(20, 149, y=100), wall(250, 379, y=160)]

    walls, _ = bridge_windows(pieces, image, dpi=200)

    assert len(walls) == 2


def test_crossing_strokes_without_a_spanning_line_are_not_a_window() -> None:
    """Regression: clutter in a doorway put some ink nin every cross-section."""
    image = plan_with_gap()

    for x in range(15, 250, 8):  # short diagonal strokes crossing the wall's strip
        for y in range(16):
            image[92 + y, min(x + y, 399)] = 255

    walls, windows = bridge_windows(PIECES, image, dpi=200)

    assert len(walls) == 2
    assert windows == []


def test_one_pixel_window_line_on_any_row_is_found() -> None:
    """Regression: half-pixel sampling offsets rounded to every other row."""

    for row in (97, 98):
        image = plan_with_gap()
        image[row, 150:250] = 255  # a single 1px glass line

        _, windows = bridge_windows(PIECES, image, dpi=200)

        assert len(windows) == 1, f"Line on row {row} missed"


def test_piece_inside_a_longer_one_does_not_bridge_an_empty_gap() -> None:
    """Regression: the gap was measured from the last piece's end. A short piece lying
    within a longer wall's extent moved that end back inside the wall, so the strip
    sampled the wall's own ink and an empty doorway was bridged as a wide window."""

    image = np.zeros((200, 400), dtype=np.uint8)
    image[95:105, 20:200] = 255
    image[95:105, 215:380] = 255  # an empty 15px gap at x=200..214
    nested = Wall(start=Point(x=60, y=102), end=Point(x=90, y=102), thickness_px=10)

    walls, windows = bridge_windows([wall(20, 199), nested, wall(215, 379)], image, dpi=200)

    assert windows == []
    assert len(walls) == 2
