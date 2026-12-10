import numpy as np
import pytest

from blueprintgraph.detect.doors import extend_wall_ends, find_doorway_stubs, find_doorways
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


def test_doorway_may_not_run_through_another_walls_body() -> None:
    """A sliding door between two pocket walls: the left pocket is one thick wall, the
    right one two thin strips (as if its strips had not been merged). The top strip
    pairs with the left wall: the real opening. The bottom strip's end has no partner
    left, so it looks on to the wall crossing at x=100, right through the left pocket.
    That stretch is not open, so it is not a doorway."""

    across = wall(100, 0, 100, 400)
    left_pocket = wall(100, 200, 300, 200, thickness=40)
    top_strip = wall(600, 186, 900, 186, thickness=12)
    bottom_strip = wall(600, 214, 900, 214, thickness=12)

    doors = find_doorways([across, left_pocket, top_strip, bottom_strip], [], dpi=400)
    near_pocket = [d for d in doors if 150 < d.position.y < 250]

    assert len(near_pocket) == 1
    assert near_pocket[0].width_px == pytest.approx(300)  # x=300 to x=600, the real opening


def test_short_wall_past_a_doorway_is_recovered_and_the_doorway_stops_at_it() -> None:
    """A closet wall: a piece above the door, the door, then a piece too short for the
    wall detector, running into the closet's bottom wall. The short piece is drawn in
    the thick-ink mask, but not given as a wall."""

    thick = np.zeros((400, 400), dtype=np.uint8)
    thick[100:300, 95:105] = 255  # the whole west wall line, ink-wise...
    thick[180:240, 95:105] = 0  # ...with the doorway left open (y=180 to 240)
    thick[295:305, 95:300] = 255  # the bottom wall

    upper = wall(100, 100, 100, 180)  # detected: the piece above the door
    bottom = wall(100, 300, 300, 300)  # detected: the closet's bottom wall
    walls = [upper, bottom]

    stubs = find_doorway_stubs(walls, find_junctions(walls), thick, dpi=200)

    assert len(stubs) == 1
    assert stubs[0].start.y == pytest.approx(240, abs=2) and stubs[0].end.y == pytest.approx(300)

    doors = find_doorways([*walls, *stubs], find_junctions([*walls, *stubs]), dpi=200)

    assert len(doors) == 1
    assert doors[0].width_px == pytest.approx(60, abs=2)  # the opening only, not on to y=300


def test_digits_too_short_to_be_a_wall_are_not_recovered() -> None:
    """The same, but the ink past the doorway is only 3mm long: handwriting, not wall."""

    thick = np.zeros((400, 400), dtype=np.uint8)
    thick[100:180, 95:105] = 255
    thick[276:300, 95:105] = 255  # 24px = 3mm at 200 dpi
    thick[295:305, 95:300] = 255

    walls = [wall(100, 100, 100, 180), wall(100, 300, 300, 300)]

    assert find_doorway_stubs(walls, find_junctions(walls), thick, dpi=200) == []


def test_door_between_staggered_wall_ends_runs_across_the_gap() -> None:
    hall = wall(300, 0, 300, 130)  # runs down, ends at y=130
    closet = wall(360, 125, 360, 300)  # beside it, runs on down from y=125

    doors = find_doorways([hall, closet], [], dpi=50)
    across = [d for d in doors if d.across_wall]

    assert len(across) == 1
    assert (across[0].position.x, across[0].position.y) == pytest.approx((330, 127.5))
    assert across[0].width_px == pytest.approx(60)


def test_staggered_walls_running_the_same_way_or_blocked_are_not_doorways() -> None:
    same_way = [wall(300, 0, 300, 130), wall(360, 0, 360, 125)]  # both stop at the same line: a passage mouth
    blocked = [wall(300, 0, 300, 130), wall(360, 125, 360, 300), wall(330, 60, 330, 200)]  # a wall in the gap

    assert not any(d.across_wall for d in find_doorways(same_way, [], dpi=50))
    assert not any(d.across_wall for d in find_doorways(blocked, [], dpi=50))


def test_wall_ends_that_frame_staggered_doors_start_no_door_between_them() -> None:
    # A hall wall broken by an open gap (y 130-190), with a closet wall beside the gap.
    # Each hall wall end frames a door across to the closet wall, so the gap between
    # the two hall wall ends is open floor, not a third door.
    upper, lower = wall(300, 0, 300, 130), wall(300, 190, 300, 400)
    closet = wall(360, 125, 360, 195)

    doors = find_doorways([upper, lower, closet], [], dpi=50)

    assert len(doors) == 2
    assert all(d.across_wall for d in doors)


def hatched_wall(image: np.ndarray, top: int, bottom: int, left: int = 100, right: int = 110) -> None:
    """A vertical wall drawn as two face lines with diagonal hatching between them."""

    image[top:bottom, left] = 255
    image[top:bottom, right] = 255

    for y in range(top, bottom):
        image[y, left + 1 + (y % 8)] = 255 if left + 1 + (y % 8) < right else 0


def test_free_end_moves_out_to_where_the_drawing_closes_the_wall() -> None:
    image = np.zeros((300, 300), dtype=np.uint8)
    hatched_wall(image, 40, 260)
    image[40, 100:111] = 255  # the line closing the wall's top end
    found = wall(105, 56, 105, 260)  # the detector stopped 16px short

    moved = extend_wall_ends([found], [], image, pen=1)

    assert moved[0].id == found.id
    assert (moved[0].start.x, moved[0].start.y) == pytest.approx((105, 40))
    assert moved[0].end == found.end


def test_free_end_does_not_follow_lines_that_are_not_wall() -> None:
    image = np.zeros((300, 300), dtype=np.uint8)
    hatched_wall(image, 100, 260)
    image[80:100, 100] = 255  # the faces carry on as two thin lines with paper between,
    image[80:100, 110] = 255
    image[80, 100:111] = 255  # even though a line closes them
    hollow = wall(105, 100, 105, 260)

    open_ended = np.zeros_like(image)
    hatched_wall(open_ended, 40, 260)  # hatched all the way, but never closed

    assert extend_wall_ends([hollow], [], image, pen=1)[0].start == hollow.start
    assert extend_wall_ends([wall(105, 56, 105, 260)], [], open_ended, pen=1)[0].start.y == 56


def test_free_end_moves_no_further_than_its_limit() -> None:
    image = np.zeros((300, 300), dtype=np.uint8)
    hatched_wall(image, 40, 260)
    image[40, 100:111] = 255  # closed, but 60px (6 thicknesses) past the end found
    image[70, 90:121] = 255  # a line crossing the wall at the 3-thickness limit is not its end
    found = wall(105, 100, 105, 260)

    assert extend_wall_ends([found], [], image, pen=1)[0].start == found.start
