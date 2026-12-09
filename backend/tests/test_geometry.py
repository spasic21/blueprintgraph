import pytest

from blueprintgraph.geometry import (
    Axes,
    Segment,
    angle_degrees,
    direction,
    group_collinear,
    length,
    merge_collinear,
    opening_ends,
    pair_walls,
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


def test_fragments_of_one_line_form_one_group() -> None:
    left = seg(40, 100, 200, 100)
    right = seg(250, 100, 360, 100)

    groups = group_collinear([left, right])

    assert len(groups) == 1
    assert sorted(groups[0], key=lambda s: s[0].x) == [left, right]


def test_same_segment_backwards_joins_same_group() -> None:
    segment = seg(40, 100, 200, 100)
    backwards = seg(300, 101, 120, 101)

    groups = group_collinear([segment, backwards])

    assert len(groups) == 1
    assert sorted(groups[0], key=lambda s: s[0].x) == [segment, backwards]


def test_two_parallel_lines_stay_in_seperate_groups() -> None:
    top_line = seg(40, 100, 360, 100)
    bottom_line = seg(40, 105, 360, 105)

    groups = group_collinear([top_line, bottom_line])

    assert len(groups) == 2
    assert [top_line] in groups
    assert [bottom_line] in groups


def test_perpendicular_lines_stay_in_seperate_groups() -> None:
    horizontal = seg(40, 100, 360, 100)
    vertical = seg(100, 40, 100, 360)

    groups = group_collinear([horizontal, vertical])

    assert len(groups) == 2
    assert [horizontal] in groups
    assert [vertical] in groups


def test_two_lines_with_small_angle_are_in_same_group() -> None:
    tilted_down = seg(0, 50, 100, 50.3)
    tilted_up = seg(0, 50.3, 100, 50)

    groups = group_collinear([tilted_down, tilted_up])

    assert len(groups) == 1


def test_overlapping_segments_merge_into_full_extent() -> None:
    merged = merge_collinear(
        [seg(40, 100, 200, 100), seg(150, 100, 360, 100)],
        max_gap=5,
    )

    assert len(merged) == 1
    assert coords(merged[0]) == pytest.approx((40, 100, 360, 100))


def test_gap_smaller_than_max_gap_is_bridged() -> None:
    merged = merge_collinear(
        [seg(40, 100, 200, 100), seg(203, 100, 360, 100)],
        max_gap=5,
    )

    assert len(merged) == 1
    assert coords(merged[0]) == pytest.approx((40, 100, 360, 100))


def test_gap_larger_than_max_gap_is_kept() -> None:
    merged = merge_collinear(
        [seg(40, 100, 200, 100), seg(250, 100, 360, 100)],
        max_gap=5,
    )

    assert len(merged) == 2
    assert coords(merged[0]) == pytest.approx((40, 100, 200, 100))
    assert coords(merged[1]) == pytest.approx((250, 100, 360, 100))


def test_contained_segment_does_not_shrink_result() -> None:
    outer = seg(40, 100, 360, 100)
    inner = seg(100, 100, 200, 100)

    merged = merge_collinear([outer, inner], max_gap=5)

    assert len(merged) == 1
    assert coords(merged[0]) == pytest.approx((40, 100, 360, 100))


def test_empty_group_returns_empty_list() -> None:
    assert merge_collinear([], max_gap=5) == []


def test_parallel_faces_become_one_wall_on_the_centerline() -> None:
    walls = pair_walls(
        [seg(40, 100, 360, 100), seg(40, 106, 360, 106)],
        min_thickness=3,
        max_thickness=9,
    )

    assert len(walls) == 1

    wall = walls[0]

    assert wall.thickness_px == pytest.approx(6)
    assert (wall.start.x, wall.start.y) == pytest.approx((40, 103))
    assert (wall.end.x, wall.end.y) == pytest.approx((360, 103))


def test_partial_overlap_spans_only_the_shared_stretch() -> None:
    walls = pair_walls(
        [seg(40, 100, 240, 100), seg(90, 106, 290, 106)],
        min_thickness=3,
        max_thickness=9,
    )

    assert len(walls) == 1

    wall = walls[0]

    assert wall.start.x == pytest.approx(90)
    assert wall.end.x == pytest.approx(240)
    assert wall.confidence == pytest.approx(150 / 200)


def test_each_face_joins_at_most_one_wall() -> None:
    top = seg(40, 100, 360, 100)
    middle = seg(40, 106, 360, 106)
    bottom = seg(60, 112, 340, 112)

    walls = pair_walls([top, middle, bottom], min_thickness=3, max_thickness=9)

    assert len(walls) == 1
    assert walls[0].start.y == pytest.approx(103)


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
