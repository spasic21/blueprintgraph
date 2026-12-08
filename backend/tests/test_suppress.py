from blueprintgraph.detect.geometry import suppress_overlapping
from blueprintgraph.models import Point, Wall


def wall(x1: float, y1: float, x2: float, y2: float) -> Wall:
    return Wall(start=Point(x=x1, y=y1), end=Point(x=x2, y=y2), thickness_px=6)


def test_shorter_duplicate_is_removedand_longer_kept() -> None:
    long = wall(40, 100, 360, 100)
    short = wall(60, 103, 300, 103)
    kept = suppress_overlapping([short, long], max_distance=9)

    assert kept == [long]


def test_parallel_walls_further_apart_are_both_kept() -> None:
    walls = [wall(40, 100, 360, 100), wall(40, 120, 360, 120)]

    assert len(suppress_overlapping(walls, max_distance=9)) == 2


def test_walls_meeting_at_a_corner_are_both_kept() -> None:
    walls = [wall(40, 100, 360, 100), wall(40, 100, 40, 250)]

    assert len(suppress_overlapping(walls, max_distance=9)) == 2


def test_wall_pieces_either_side_of_a_doorway_are_both_kept() -> None:
    walls = [wall(40, 100, 200, 100), wall(250, 100, 360, 100)]

    assert len(suppress_overlapping(walls, max_distance=9)) == 2
