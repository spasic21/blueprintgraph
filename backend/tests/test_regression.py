"""End-to-end scores on the labelled plans must not drop.

Each plan has a floor a little under its current score, a ceiling on how many
wall ends may be left unconnected, and a least number of rooms. A change that
lowers a score below its floor fails here, instead of going unnoticed until
someone reruns evaluate.py. When a change raises a score, raise its floor to match.
"""

from pathlib import Path
from typing import NamedTuple

import pytest

from blueprintgraph.detect.junctions import free_ends
from blueprintgraph.detect.rooms import reachable, room_graph
from blueprintgraph.evaluation.labels import PlanLabels, load_labels
from blueprintgraph.evaluation.score import score_plan
from blueprintgraph.pipeline import Detection, detect_plan
from blueprintgraph.preprocess.load import load_grayscale

ROOT = Path(__file__).parent.parent


class Floor(NamedTuple):
    """The least each plan must score. Current scores are in results.md.

    Door and correction limits apply only to plans whose labels have doors and
    rooms (None skips them).
    """

    wall_f1: float
    window_f1: float
    most_free_ends: int  # free ends should only be doorways and stubs
    rooms: int
    rooms_joined: int  # rooms in the largest group connected through doorways
    door_f1: float | None = None
    most_corrections: int | None = None  # edits a user would need, see evaluate.py


FLOORS = {
    # Door and room labels are unreviewed drafts: add door_f1 and most_corrections once checked.
    "folsom_second_floor": Floor(0.93, 0.90, most_free_ends=22, rooms=9, rooms_joined=9),
    "synthetic_plan": Floor(0.98, 0.98, most_free_ends=13, rooms=6, rooms_joined=6, door_f1=0.95, most_corrections=0),
    "test_blueprint": Floor(0.95, 0.85, most_free_ends=12, rooms=11, rooms_joined=10),
}


def detect_labelled(plan: str) -> tuple[PlanLabels, Detection]:
    labels = load_labels(ROOT / "labels" / f"{plan}.json")
    image = ROOT / labels.image

    if not image.exists():
        pytest.skip(f"{labels.image} is not in this checkout")

    return labels, detect_plan(load_grayscale(image), labels.dpi)


@pytest.mark.parametrize("plan", sorted(FLOORS))
def test_scores_stay_above_their_floor(plan: str) -> None:
    labels, found = detect_labelled(plan)
    score = score_plan(labels, found)
    floor = FLOORS[plan]

    assert score.walls.f1 >= floor.wall_f1, f"wall F1 fell to {score.walls.f1:.2f}"
    assert score.windows is not None and score.windows.f1 >= floor.window_f1, "window F1 fell below its floor"

    free = free_ends(found.walls, found.junctions)
    assert len(free) <= floor.most_free_ends, f"{len(free)} wall ends are free"

    graph = room_graph(found.doors)
    joined = max((len(reachable(graph, room.id)) for room in found.rooms), default=0)
    assert len(found.rooms) >= floor.rooms, f"only {len(found.rooms)} rooms found"
    assert joined >= floor.rooms_joined, f"only {joined} rooms are joined by doorways"

    if floor.door_f1 is not None:
        assert score.doors is not None and score.doors.f1 >= floor.door_f1, "door F1 fell below its floor"

    if floor.most_corrections is not None:
        assert score.corrections.total <= floor.most_corrections, f"{score.corrections} needed"


def test_synthetic_plan_doors_rooms_and_links_are_all_right() -> None:
    """The synthetic plan is drawn from known geometry, so its door and room
    labels are exact: six rooms, five inside doors and a front door. Every one
    must be found, and every door must join the right two rooms."""

    labels, found = detect_labelled("synthetic_plan")
    score = score_plan(labels, found)

    assert score.doors is not None and score.rooms is not None and score.links is not None
    assert score.doors.f1 == 1.0
    assert score.rooms.recall == 1.0 and score.rooms.corrections == 0
    assert score.links.checked == 6 and score.links.wrong == []
