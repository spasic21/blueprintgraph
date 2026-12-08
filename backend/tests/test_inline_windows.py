import numpy as np
import pytest

from blueprintgraph.detect.openings import find_inline_windows, parallel_lines
from blueprintgraph.models import Opening, OpeningKind, Point, Wall

# A 16px wall along y=100 from x=20 to x=380, drawn at 200 DPI.
WALL = Wall(start=Point(x=20, y=100), end=Point(x=380, y=100), thickness_px=16)


def drawn_wall(hatched: bool = True, window: bool = False) -> np.ndarray:
    """Two face lines, optional diagonal hatching, and an optional window at x=150..250.

    The window is drawn as most hand plans draw one inside an unbroken wall:
    the faces carry on, the hatching stops, and two glass lines run between.
    """

    image = np.zeros((200, 400), dtype=np.uint8)
    image[91:93, 20:380] = 255  # wall faces
    image[107:109, 20:380] = 255

    if hatched:
        for x in range(20, 380, 5):
            for y in range(14):
                if not (window and 150 <= x + y < 250):
                    image[93 + y, min(x + y, 379)] = 255

    if window:
        image[97, 150:250] = 255  # glass lines
        image[103, 150:250] = 255

    return image


def test_window_inside_a_hatched_wall_is_found() -> None:
    windows = find_inline_windows([WALL], drawn_wall(window=True), dpi=200)

    assert len(windows) == 1
    assert windows[0].kind is OpeningKind.WINDOW
    assert windows[0].wall_id == WALL.id
    assert windows[0].position.x == pytest.approx(200, abs=5)
    assert windows[0].width_px == pytest.approx(100, abs=10)


def test_hatched_wall_without_a_window_has_none() -> None:
    assert find_inline_windows([WALL], drawn_wall(), dpi=200) == []


def test_window_in_a_plain_double_line_wall_is_found() -> None:
    """No hatching to stop, so the glass lines themselves must give it away."""

    windows = find_inline_windows([WALL], drawn_wall(hatched=False, window=True), dpi=200)

    assert len(windows) == 1


def test_extra_line_running_the_whole_wall_is_not_a_window() -> None:
    """A wall drawn with a third line along reads the same everywhere: no change, no window."""

    image = drawn_wall()
    image[111, 20:380] = 255

    assert find_inline_windows([WALL], image, dpi=200) == []


def test_window_already_found_by_bridging_is_not_found_twice() -> None:
    known = Opening(kind=OpeningKind.WINDOW, position=Point(x=200, y=100), width_px=100)
    windows = find_inline_windows([WALL], drawn_wall(window=True), dpi=200, known=[known])

    assert windows == []


def test_parallel_lines_counts_lines_with_paper_between() -> None:
    strip = np.zeros((10, 50), dtype=bool)
    strip[1] = strip[4] = strip[5] = strip[8] = True  # rows 4 and 5 touch: one line

    assert parallel_lines(strip) == 3


def test_parallel_lines_ignores_part_filled_rows() -> None:
    strip = np.zeros((10, 50), dtype=bool)
    strip[1] = strip[8] = True
    strip[2:8, ::4] = True  # hatching: every row a quarter inked, never clear paper

    assert parallel_lines(strip) == 2


def test_window_that_only_stops_the_hatching_is_found() -> None:
    """Like the 48 DPI test plan: the hatched wall has a third, outer line that stops at
    the window, so the line count stays the same; only the hatching stopping shows it."""

    image = drawn_wall(window=True)
    image[103, 150:250] = 0  # one glass line only
    image[111, 20:150] = 255  # outer line along the hatched parts
    image[111, 250:380] = 255

    windows = find_inline_windows([WALL], image, dpi=200)

    assert len(windows) == 1
    assert windows[0].position.x == pytest.approx(200, abs=5)


def test_wavy_lines_along_the_wall_are_not_glass() -> None:
    """Hand-drawn insulation hatch runs along the wall in short flat pieces at different
    heights. Each piece is long enough to count as a line, but no row runs the whole way."""

    image = drawn_wall(hatched=False)

    for start in range(150, 250, 60):
        for offset, row in enumerate((95, 98, 101)):
            x = start + 20 * offset
            image[row, x : x + 26] = 255
            image[row + 6, x : x + 26] = 255

    assert find_inline_windows([WALL], image, dpi=200) == []
