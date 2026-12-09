from uuid import UUID, uuid4

import pytest

from blueprintgraph.detect.rooms import find_rooms, reachable, room_graph
from blueprintgraph.models import OUTSIDE, Opening, OpeningKind, Point, Wall

SHAPE = (400, 600)  # rows, columns


def wall(x1: float, y1: float, x2: float, y2: float, thickness: float = 10) -> Wall:
    return Wall(start=Point(x=x1, y=y1), end=Point(x=x2, y=y2), thickness_px=thickness)


def door(x: float, y: float, width: float, on: Wall) -> Opening:
    return Opening(kind=OpeningKind.DOOR, position=Point(x=x, y=y), width_px=width, wall_id=on.id)

def joins(doorway: Opening) -> set[UUID]:
    """The two sides a doorway joins. Fails the test if the doorway was never linked."""

    assert doorway.connects is not None

    return set(doorway.connects)

def box() -> list[Wall]:
    """Four walls around x=100..500, y=100..300."""
    return [
        wall(100, 100, 500, 100),
        wall(500, 100, 500, 300),
        wall(500, 300, 100, 300),
        wall(100, 300, 100, 100),
    ]


def divided_box() -> tuple[list[Wall], Opening]:
    """The box split down the middle at x=300, with a 60px doorway in the dividing wall."""
    upper, lower = wall(300, 100, 300, 180), wall(300, 240, 300, 300)
    return [*box(), upper, lower], door(300, 210, 60, on=upper)


def test_four_walls_enclose_one_room() -> None:
    rooms, _ = find_rooms(box(), [], SHAPE, dpi=200)

    assert len(rooms) == 1
    assert rooms[0].area_px() == pytest.approx(390 * 190, rel=0.05)  # clear floor, inside the faces
    assert len(rooms[0].polygon) == 4
    assert rooms[0].center is not None
    assert 110 < rooms[0].center.x < 490 and 110 < rooms[0].center.y < 290


def test_room_polygon_and_center_are_in_image_coordinates() -> None:
    """Rooms are traced on a crop around each patch; results must still be in full-image pixels."""

    walls = [wall(350, 200, 550, 200), wall(550, 200, 550, 350), wall(550, 350, 350, 350), wall(350, 350, 350, 200)]
    rooms, _ = find_rooms(walls, [], SHAPE, dpi=200)

    assert len(rooms) == 1
    xs = sorted(p.x for p in rooms[0].polygon)
    ys = sorted(p.y for p in rooms[0].polygon)
    assert xs[0] == pytest.approx(355, abs=2) and xs[-1] == pytest.approx(545, abs=2)  # inside the 10px-thick walls
    assert ys[0] == pytest.approx(205, abs=2) and ys[-1] == pytest.approx(345, abs=2)
    assert rooms[0].center is not None
    # Wider than tall, so the points furthest from the walls run along y=275, from x=425 to 475.
    assert 423 <= rooms[0].center.x <= 477 and rooms[0].center.y == pytest.approx(275, abs=2)


def test_doorway_in_a_dividing_wall_joins_the_two_rooms() -> None:
    walls, doorway = divided_box()

    rooms, doors = find_rooms(walls, [doorway], SHAPE, dpi=200)

    assert len(rooms) == 2
    assert joins(doors[0]) == {rooms[0].id, rooms[1].id}
    assert room_graph(doors) == {rooms[0].id: {rooms[1].id}, rooms[1].id: {rooms[0].id}}


def test_doorway_in_an_outer_wall_leads_outside() -> None:
    walls = [*box()[:2], wall(500, 300, 340, 300), wall(280, 300, 100, 300), box()[3]]
    front = door(310, 300, 60, on=walls[2])

    rooms, doors = find_rooms(walls, [front], SHAPE, dpi=200)

    assert len(rooms) == 1
    assert joins(doors[0]) == {rooms[0].id, OUTSIDE}


def test_gap_in_the_outer_walls_with_no_doorway_leaves_no_room() -> None:
    """The floor inside leaks out through the gap to the edge of the image."""
    walls = [*box()[:2], wall(500, 300, 340, 300), wall(280, 300, 100, 300), box()[3]]

    rooms, _ = find_rooms(walls, [], SHAPE, dpi=200)

    assert rooms == []


def test_sliver_too_small_to_be_a_room_is_ignored() -> None:
    inner = [wall(200, 180, 240, 180), wall(240, 180, 240, 220), wall(240, 220, 200, 220)]
    walls = [*box(), *inner, wall(200, 220, 200, 180)]  # a 30px cell inside the box

    rooms, _ = find_rooms(walls, [], SHAPE, dpi=200)

    assert len(rooms) == 1


def test_doorway_through_a_double_wall_still_joins_the_rooms_beyond() -> None:
    """Two dividing walls 16px apart, each with a doorway. The strip between them is
    too thin to be a room, so each doorway must look past it to the room behind."""
    walls, first = divided_box()
    upper, lower = wall(316, 100, 316, 180), wall(316, 240, 316, 300)
    second = door(316, 210, 60, on=upper)

    rooms, doors = find_rooms([*walls, upper, lower], [first, second], SHAPE, dpi=200)

    assert len(rooms) == 2
    assert all(joins(d) == {rooms[0].id, rooms[1].id} for d in doors)


def test_room_graph_leaves_out_doorways_that_join_nothing() -> None:
    walls, doorway = divided_box()
    loose = door(550, 350, 40, on=walls[0])  # out in the open, no room on either side

    _, doors = find_rooms(walls, [doorway, loose], SHAPE, dpi=200)

    assert doors[1].connects is None
    assert len(room_graph(doors)) == 2


def test_reachable_follows_doorways_but_not_through_the_outside() -> None:
    a, b, c, d = (uuid4() for _ in range(4))
    graph = {a: {b, OUTSIDE}, b: {a, c}, c: {b}, d: {OUTSIDE}, OUTSIDE: {a, d}}

    assert reachable(graph, a) == {a, b, c}
    assert reachable(graph, d) == {d}
