import pytest

from blueprintgraph.detect.junctions import JunctionKind, find_junctions, free_ends, snap_walls
from blueprintgraph.models import Point, Wall


def wall(x1: float, y1: float, x2: float, y2: float, thickness: float = 10) -> Wall:
    return Wall(start=Point(x=x1, y=y1), end=Point(x=x2, y=y2), thickness_px=thickness)


def test_corner_walls_are_trimmed_to_one_shared_point() -> None:
    """As detected, each wall of a corner runs on to the other's outer face."""
    across = wall(100, 100, 305, 100)  # the upright's centerline is x=300: 5px too long
    upright = wall(300, 95, 300, 400)  # the other's centerline is y=100: 5px too long

    snapped = snap_walls([across, upright])

    assert (snapped[0].end.x, snapped[0].end.y) == pytest.approx((300, 100))
    assert (snapped[1].start.x, snapped[1].start.y) == pytest.approx((300, 100))

    junctions = find_junctions(snapped)

    assert [j.kind for j in junctions] == [JunctionKind.CORNER]
    assert set(junctions[0].wall_ids) == {across.id, upright.id}


def test_wall_ending_on_another_makes_a_tee_and_leaves_the_other_alone() -> None:
    through = wall(100, 100, 500, 100)
    stem = wall(300, 95, 300, 400)  # runs on to the through wall's outer face

    snapped = snap_walls([through, stem])

    assert snapped[0] == through
    assert (snapped[1].start.x, snapped[1].start.y) == pytest.approx((300, 100))
    assert [j.kind for j in find_junctions(snapped)] == [JunctionKind.TEE]


def test_wall_stopping_short_is_extended_to_meet() -> None:
    through = wall(100, 100, 500, 100)
    stem = wall(300, 106, 300, 400)  # stops at the through wall's face, 6px short

    snapped = snap_walls([through, stem])

    assert snapped[1].start.y == pytest.approx(100)


def test_door_jamb_stays_free() -> None:
    """A wall end further than one wall thickness from any wall is a real end: a doorway."""
    through = wall(100, 100, 500, 100)
    stem = wall(300, 180, 300, 400)  # an 80px doorway between it and the through wall

    snapped = snap_walls([through, stem])

    assert snapped[1] == stem
    assert find_junctions(snapped) == []
    assert len(free_ends(snapped, [])) == 4


def test_walls_passing_through_each_other_make_a_cross_and_do_not_move() -> None:
    a = wall(100, 200, 500, 200)
    b = wall(300, 50, 300, 400)

    snapped = snap_walls([a, b])

    assert snapped == [a, b]
    junctions = find_junctions(snapped)
    assert [j.kind for j in junctions] == [JunctionKind.CROSS]
    assert (junctions[0].point.x, junctions[0].point.y) == pytest.approx((300, 200))


def test_snapped_wall_keeps_its_id_and_its_line() -> None:
    """A tilted wall slides along its own line: its direction must not change."""
    through = wall(100, 100, 500, 100)
    stem = wall(300, 95, 310, 400)

    moved = snap_walls([through, stem])[1]

    assert moved.id == stem.id

    slope_before = (stem.end.x - stem.start.x) / (stem.end.y - stem.start.y)
    slope_after = (moved.end.x - moved.start.x) / (moved.end.y - moved.start.y)

    assert slope_after == pytest.approx(slope_before)
    assert moved.start.y == pytest.approx(100)


def test_result_does_not_depend_on_the_order_of_the_walls() -> None:
    walls = [wall(100, 100, 305, 100), wall(300, 95, 300, 400), wall(100, 395, 300, 395)]

    forward = snap_walls(walls)
    backward = snap_walls(walls[::-1])[::-1]

    assert forward == backward


def test_parallel_walls_close_together_do_not_snap() -> None:
    walls = [wall(100, 100, 300, 100), wall(100, 108, 300, 108)]

    assert snap_walls(walls) == walls


def test_stub_is_not_collapsed_onto_a_single_point() -> None:
    """Both ends of a very short stub are in reach of the same crossing. Moving both
    there would leave a wall of no length, so the stub is kept as detected."""
    through = wall(100, 100, 500, 100, thickness=20)
    stub = wall(300, 92, 300, 108)

    assert snap_walls([through, stub])[1] == stub


def test_free_ends_are_the_ends_at_no_junction() -> None:
    snapped = snap_walls([wall(100, 100, 305, 100), wall(300, 95, 300, 400)])
    junctions = find_junctions(snapped)

    ends = free_ends(snapped, junctions)

    assert sorted((p.x, p.y) for p in ends) == [(100, 100), (300, 400)]


def test_wall_far_away_along_its_own_line_is_not_met() -> None:
    """The other wall's line passes right by this end, but the wall itself is 100px off."""
    distant = wall(400, 100, 600, 100)
    stem = wall(300, 95, 300, 400)

    assert snap_walls([distant, stem]) == [distant, stem]


def test_nearly_parallel_walls_do_not_snap_sideways() -> None:
    """Two pieces 5 degrees apart cross near their ends, but they are one line, not a corner."""
    walls = [wall(100, 100, 300, 100), wall(290, 99, 500, 117)]

    assert snap_walls(walls) == walls


def test_end_in_reach_of_two_walls_takes_the_nearer() -> None:
    far = wall(100, 100, 500, 100, thickness=20)
    near = wall(100, 112, 500, 112, thickness=20)
    stem = wall(300, 110, 300, 400)

    snapped = snap_walls([far, near, stem])

    assert snapped[2].start.y == pytest.approx(112)


def test_junction_lies_on_the_walls_that_meet_there() -> None:
    """A far wall whose line passes within the tolerance must not set the junction's position."""
    far = wall(500, 0.6, 600, 0.6)  # on nearly the same line as 'through', well away from the tee
    through = wall(0, 0, 100, 0)
    stem = wall(50, 0, 50, 100)

    junctions = find_junctions([far, through, stem])

    assert len(junctions) == 1
    assert (junctions[0].point.x, junctions[0].point.y) == pytest.approx((50, 0))
    assert junctions[0].kind is JunctionKind.TEE
