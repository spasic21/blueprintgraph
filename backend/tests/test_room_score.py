"""Scoring rooms (label points in detected rooms), door links and corrections."""

from uuid import UUID

from blueprintgraph.evaluation.score import (
    MatchScore,
    count_corrections,
    score_links,
    score_openings,
    score_rooms,
)
from blueprintgraph.geometry import contains
from blueprintgraph.models import OUTSIDE, Opening, OpeningKind, Point, Room


def box(x0: float, y0: float, x1: float, y1: float) -> Room:
    return Room(polygon=[Point(x=x0, y=y0), Point(x=x1, y=y0), Point(x=x1, y=y1), Point(x=x0, y=y1)])


def at(x: float, y: float) -> Point:
    return Point(x=x, y=y)


def door(x: float, y: float, connects: tuple[UUID, UUID] | None) -> Opening:
    return Opening(kind=OpeningKind.DOOR, position=at(x, y), width_px=20, connects=connects)


def test_contains_tells_inside_from_outside_an_l_shape() -> None:
    l_shape = [at(0, 0), at(100, 0), at(100, 40), at(40, 40), at(40, 100), at(0, 100)]

    assert contains(l_shape, at(20, 80))
    assert contains(l_shape, at(80, 20))
    assert not contains(l_shape, at(80, 80))  # the notch
    assert not contains(l_shape, at(150, 20))


def test_each_point_in_its_own_room_is_found() -> None:
    score = score_rooms([box(0, 0, 100, 100), box(100, 0, 200, 100)], [at(50, 50), at(150, 50)])

    assert score.matches == [(0, 0), (1, 1)]
    assert score.recall == 1.0
    assert score.corrections == 0


def test_two_points_in_one_room_are_a_merge_needing_one_split() -> None:
    score = score_rooms([box(0, 0, 200, 100)], [at(50, 50), at(150, 50)])

    assert score.merged == [(0, [0, 1])]
    assert score.matches == []
    assert score.corrections == 1


def test_point_outside_every_room_is_missed_and_empty_room_is_extra() -> None:
    score = score_rooms([box(0, 0, 100, 100)], [at(300, 300)])

    assert score.missed == [0]
    assert score.extra == [0]
    assert score.corrections == 2


def test_link_is_right_when_door_joins_the_labelled_rooms() -> None:
    rooms = [box(0, 0, 100, 100), box(100, 0, 200, 100)]
    room_score = score_rooms(rooms, [at(50, 50), at(150, 50)])
    doors = [door(100, 50, (rooms[0].id, rooms[1].id)), door(50, 0, (rooms[0].id, OUTSIDE))]
    door_labels = [(at(100, 40), at(100, 60)), (at(40, 0), at(60, 0))]
    door_score = score_openings(doors, door_labels, max_offset=3)

    links = score_links(
        doors, [("bed", "hall"), ("bed", "outside")], door_score, rooms, ["bed", "hall"], room_score, "outside"
    )

    assert links.checked == 2
    assert links.wrong == []


def test_link_into_the_wrong_room_is_one_correction() -> None:
    rooms = [box(0, 0, 100, 100), box(100, 0, 200, 100)]
    room_score = score_rooms(rooms, [at(50, 50), at(150, 50)])
    doors = [door(100, 50, (rooms[0].id, OUTSIDE))]  # leads into "bed" and outside, not "hall"
    door_score = score_openings(doors, [(at(100, 40), at(100, 60))], max_offset=3)

    links = score_links(doors, [("bed", "hall")], door_score, rooms, ["bed", "hall"], room_score, "outside")

    assert links.wrong == [0]


def test_unlinked_door_and_label_without_connection() -> None:
    rooms = [box(0, 0, 100, 100), box(100, 0, 200, 100)]
    room_score = score_rooms(rooms, [at(50, 50), at(150, 50)])
    doors = [door(100, 50, None), door(100, 80, None)]
    door_labels = [(at(100, 40), at(100, 60)), (at(100, 70), at(100, 90))]
    door_score = score_openings(doors, door_labels, max_offset=3)

    links = score_links(doors, [("bed", "hall"), None], door_score, rooms, ["bed", "hall"], room_score, "outside")

    assert links.checked == 1  # the second label names no rooms, so it is not checked
    assert links.wrong == [0]  # the first door joins nothing


def test_corrections_add_up_every_kind_of_fix() -> None:
    walls = MatchScore(matches=[(0, 0)], missed=[1], false_positives=[1, 2], detected_count=3, label_count=2)
    rooms = score_rooms([box(0, 0, 200, 100)], [at(50, 50), at(150, 50)])

    corrections = count_corrections(walls, None, None, rooms, None)

    assert (corrections.walls, corrections.windows, corrections.rooms) == (3, 0, 1)
    assert corrections.total == 4
