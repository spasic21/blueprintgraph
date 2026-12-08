import pytest

from blueprintgraph.detect.geometry import Segment
from blueprintgraph.evaluation.score import score_wall_lengths, score_walls, score_windows
from blueprintgraph.models import Opening, OpeningKind, Point, Wall


def seg(x1: float, y1: float, x2: float, y2: float) -> Segment:
    return Point(x=x1, y=y1), Point(x=x2, y=y2)


def wall(x1: float, y1: float, x2: float, y2: float) -> Wall:
    return Wall(start=Point(x=x1, y=y1), end=Point(x=x2, y=y2), thickness_px=6)


def window(x: float, y: float, width: float = 60) -> Opening:
    return Opening(kind=OpeningKind.WINDOW, position=Point(x=x, y=y), width_px=width)


LABELS = [seg(10, 100, 300, 100), seg(10, 100, 10, 250)]


def test_perfect_detection_scores_one() -> None:
    score = score_walls(
        [wall(10, 100, 300, 100), wall(10, 100, 10, 250)],
        LABELS,
        max_offset=3,
    )

    assert score.precision == 1.0
    assert score.recall == 1.0
    assert score.f1 == 1.0


def test_small_offset_still_matches() -> None:
    score = score_walls([wall(12, 102, 298, 102)], LABELS, max_offset=3)

    assert score.matches == [(0, 0)]


def test_offset_beyond_tolerance_does_not_match() -> None:
    score = score_walls([wall(10, 106, 300, 106)], LABELS, max_offset=3)

    assert score.matches == []
    assert score.false_positives == [0]


def test_duplicate_detection_is_a_false_positive() -> None:
    score = score_walls(
        [wall(10, 100, 300, 100), wall(10, 102, 300, 102)],
        LABELS,
        max_offset=3,
    )

    assert len(score.matches) == 1
    assert score.false_positives == [1]
    assert score.precision == pytest.approx(0.5)


def test_short_overlap_does_not_match() -> None:
    score = score_walls([wall(250, 100, 450, 100)], LABELS, max_offset=3)

    assert score.matches == []


def test_missed_labels_are_listed() -> None:
    score = score_walls([wall(10, 100, 300, 100)], LABELS, max_offset=3)

    assert score.missed == [1]
    assert score.recall == pytest.approx(0.5)


def test_nothing_detected_scores_zero() -> None:
    score = score_walls([], LABELS, max_offset=3)

    assert (score.precision, score.recall, score.f1) == (0.0, 0.0, 0.0)


def test_fragmented_wall_keeps_high_length_scores() -> None:
    label = [seg(0, 100, 300, 100)]
    pieces = [wall(0, 100, 140, 100), wall(160, 100, 300, 100)]
    counted = score_walls(pieces, label, max_offset=3)
    measured = score_wall_lengths(pieces, label, max_offset=3)

    assert counted.precision == pytest.approx(0.5)
    assert measured.precision == pytest.approx(1.0)
    assert measured.recall == pytest.approx(280 / 300)


def test_duplicate_wall_halves_length_precision() -> None:
    label = [seg(0, 100, 300, 100)]
    twice = [wall(0, 100, 300, 100), wall(0, 101, 300, 101)]
    measured = score_wall_lengths(twice, label, max_offset=3)

    assert measured.recall == pytest.approx(1.0)
    assert measured.precision == pytest.approx(0.5)


def test_wall_off_the_label_covers_nothing() -> None:
    measured = score_wall_lengths(
        [wall(0, 110, 300, 110)],
        [seg(0, 100, 300, 100)],
        max_offset=3,
    )

    assert measured.covered == 0.0
    assert measured.f1 == 0.0


def test_wall_bridging_a_doorway_loses_precision_for_the_gap() -> None:
    labels = [seg(0, 100, 100, 100), seg(150, 100, 250, 100)]  # a 50px doorway between
    measured = score_wall_lengths([wall(0, 100, 250, 100)], labels, max_offset=3)

    assert measured.recall == pytest.approx(1.0)
    assert measured.precision == pytest.approx(200 / 250)


def test_window_on_its_label_matches() -> None:
    score = score_windows([window(130, 12)], [seg(100, 12, 160, 12)], max_offset=5)

    assert score.matches == [(0, 0)]


def test_window_on_the_same_wall_but_past_the_label_does_not_match() -> None:
    score = score_windows([window(300, 12)], [seg(100, 12, 160, 12)], max_offset=5)

    assert score.matches == []
    assert score.missed == [0]
    assert score.false_positives == [0]


def test_window_found_twice_counts_once() -> None:
    score = score_windows([window(128, 12), window(133, 12)], [seg(100, 12, 160, 12)], max_offset=5)

    assert score.precision == 0.5
    assert score.recall == 1.0
