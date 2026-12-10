import pytest

from blueprintgraph.geometry import (
    Axes,
    Segment,
    angle_degrees,
    direction,
    length,
    opening_ends,
    span,
)
from blueprintgraph.models import Opening, OpeningKind, Point, Wall, opening_wall, walls_by_id


def seg(x1: float, y1: float, x2: float, y2: float) -> tuple[Point, Point]:
    return Point(x=x1, y=y1), Point(x=x2, y=y2)


def coords(segment: Segment) -> tuple[float, float, float, float]:
    start, end = segment

    return start.x, start.y, end.x, end.y


@pytest.mark.parametrize(
    ("segment", "expected"),
    [
        (seg(0, 0, 10, 0), 0.0),
        (seg(10, 0, 0, 0), 0.0),
        (seg(0, 0, 0, 10), 90.0),
        (seg(0, 10, 0, 0), 90.0),
        (seg(0, 0, 10, 10), 45.0),
        (seg(10, 10, 0, 0), 45.0),
    ],
    ids=["right", "left", "down", "up", "diag", "diag-reversed"],
)
def test_angle_is_direction_independent(
    segment: tuple[Point, Point],
    expected: float,
) -> None:
    assert angle_degrees(*segment) == pytest.approx(expected)


def test_angle_never_returns_180() -> None:
    assert angle_degrees(Point(x=0, y=0), Point(x=10, y=-1e-15)) < 180


def test_length_is_pythagorean() -> None:
    assert length(Point(x=0, y=0), Point(x=3, y=4)) == pytest.approx(5.0)


def test_axes_do_not_depend_on_which_end_comes_first() -> None:
    a, b = Point(x=10, y=20), Point(x=110, y=70)

    assert Axes.of(a, b) == pytest.approx(Axes.of(b, a))


def test_axes_round_trip_a_point() -> None:
    axes = Axes.of(Point(x=0, y=0), Point(x=3, y=4))
    p = Point(x=7.5, y=-2.0)
    back = axes.point(axes.along(p), axes.across(p))

    assert back.x == pytest.approx(p.x) and back.y == pytest.approx(p.y)


def test_span_gives_extent_and_offset_of_a_horizontal_wall() -> None:
    wall = Wall(start=Point(x=50, y=30), end=Point(x=10, y=30), thickness_px=5)

    assert span(wall, Axes.of_wall(wall)) == pytest.approx((10, 50, 30))


def test_direction_points_from_start_to_end() -> None:
    assert direction(Point(x=0, y=0), Point(x=0, y=-5)) == pytest.approx((0, -1))


def test_opening_ends_lie_along_its_wall() -> None:
    wall = Wall(start=Point(x=0, y=100), end=Point(x=0, y=0), thickness_px=10)
    door = Opening(kind=OpeningKind.DOOR, position=Point(x=0, y=50), width_px=20, wall_id=wall.id)
    start, end = opening_ends(door, wall)

    assert (start.x, start.y) == pytest.approx((0, 60))
    assert (end.x, end.y) == pytest.approx((0, 40))


def test_opening_wall_rejects_an_opening_on_an_unknown_wall() -> None:
    wall = Wall(start=Point(x=0, y=0), end=Point(x=10, y=0), thickness_px=2)
    stray = Opening(kind=OpeningKind.WINDOW, position=Point(x=5, y=0), width_px=4)

    with pytest.raises(ValueError, match="does not belong"):
        opening_wall(stray, walls_by_id([wall]))


def test_an_opening_across_its_wall_runs_square_to_it() -> None:
    wall = Wall(start=Point(x=0, y=100), end=Point(x=0, y=0), thickness_px=10)
    door = Opening(kind=OpeningKind.DOOR, position=Point(x=30, y=0), width_px=20, wall_id=wall.id, across_wall=True)
    start, end = opening_ends(door, wall)

    assert sorted([(start.x, start.y), (end.x, end.y)]) == [pytest.approx((20, 0)), pytest.approx((40, 0))]
