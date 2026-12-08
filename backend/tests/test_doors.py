import pytest

from blueprintgraph.detect.doors import find_doorways
from blueprintgraph.detect.junctions import find_junctions, snap_walls
from blueprintgraph.models import OpeningKind, Point, Wall


def wall(x1: float, y1: float, x2: float, y2: float, thickness: float = 10) -> Wall:
    return Wall(start=Point(x=x1, y=y1), end=Point(x=x2, y=y2), thickness_px=thickness)


def test_gap_part_way_along_a_wall_is_one_doorway() -> None:
    left, right = wall(100, 100, 200, 100), wall(260, 100, 400, 100)

    doors = find_doorways([left, right], [], dpi=200)

    assert len(doors) == 1  # found from both sides, recorded once
    assert doors[0].kind is OpeningKind.DOOR
    assert (doors[0].position.x, doors[0].position.y) == pytest.approx((230, 100))
    assert doors[0].width_px == pytest.approx(60)
    assert doors[0].wall_id in (left.id, right.id)


def test_gap_wider_than_a_doorway_is_not_one() -> None:
    walls = [wall(100, 100, 200, 100), wall(600, 100, 800, 100)]  # 400px: about 51 mm

    assert find_doorways(walls, [], dpi=200) == []


def test_doorway_at_the_end_of_a_wall_runs_to_the_wall_beside_it() -> None:
    through = wall(100, 100, 500, 100)
    stem = wall(300, 180, 300, 400)  # stops 80px short of the through wall

    doors = find_doorways([through, stem], [], dpi=200)

    assert len(doors) == 1
    assert (doors[0].position.x, doors[0].position.y) == pytest.approx((300, 140))
    assert doors[0].width_px == pytest.approx(80)
    assert doors[0].wall_id == stem.id


def test_wall_ends_that_meet_at_a_junction_are_not_doorways() -> None:
    walls = snap_walls([wall(100, 100, 305, 100), wall(300, 95, 300, 400)])

    assert find_doorways(walls, find_junctions(walls), dpi=200) == []


def test_a_wall_in_the_gap_is_reached_before_the_facing_end() -> None:
    """Two pieces of one wall with another wall standing across the gap between
    them: each piece has its own doorway, up to that wall."""
    walls = [wall(100, 100, 200, 100), wall(300, 100, 400, 100), wall(250, 50, 250, 150)]

    doors = find_doorways(walls, [], dpi=200)

    assert sorted(d.width_px for d in doors) == pytest.approx([50, 50])


def test_walls_side_by_side_do_not_make_a_doorway() -> None:
    """The ends are near each other but 30px apart sideways: not the same wall line."""
    walls = [wall(100, 100, 200, 100), wall(260, 130, 400, 130)]

    assert find_doorways(walls, [], dpi=200) == []


def test_an_end_that_lies_on_the_line_but_points_elsewhere_keeps_its_own_doorway() -> None:
    """A corner with both walls stopping short: the upright's top end sits on the
    other wall's line but points up, at a third wall. Two doorways, not one."""
    across = wall(100, 100, 200, 100)
    upright = wall(260, 100, 260, 300)
    above = wall(100, 40, 400, 40)

    doors = find_doorways([across, upright, above], [], dpi=200)

    assert sorted(d.width_px for d in doors) == pytest.approx([60, 60])


def test_far_side_of_a_doorway_does_not_start_a_second_one_across_its_neighbour() -> None:
    """Once a doorway joins two ends, the far end must not look on past the near
    wall to a wall standing further along it."""
    left, right = wall(100, 100, 200, 100), wall(260, 100, 400, 100)
    stem = wall(150, 100, 150, 300)  # meets the left piece part-way along
    walls = [left, right, stem]

    doors = find_doorways(walls, find_junctions(walls), dpi=200)

    assert [d.width_px for d in doors] == pytest.approx([60])


def test_end_at_a_junction_does_not_look_through_the_wall_it_meets() -> None:
    through = wall(100, 100, 500, 100)
    stem = wall(300, 100, 300, 400)  # ends on the through wall
    beyond = wall(100, 40, 500, 40)  # 60px past it
    walls = [through, stem, beyond]

    assert find_doorways(walls, find_junctions(walls), dpi=200) == []
