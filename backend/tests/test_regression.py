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
from blueprintgraph.evaluation.labels import load_labels
from blueprintgraph.evaluation.score import MATCH_TOLERANCE_MM, score_walls, score_windows
from blueprintgraph.models import OUTSIDE
from blueprintgraph.pipeline import detect_plan
from blueprintgraph.preprocess.load import load_grayscale
from blueprintgraph.units import mm_to_px

ROOT = Path(__file__).parent.parent


class Floor(NamedTuple):
    """The least each plan must score. Current scores are in results.md."""

    wall_f1: float
    window_f1: float
    most_free_ends: int  # free ends should only be doorways and stubs
    rooms: int
    rooms_joined: int  # rooms in the largest group connected through doorways


FLOORS = {
    "folsom_second_floor": Floor(0.88, 0.90, most_free_ends=24, rooms=9, rooms_joined=9),
    "synthetic_plan": Floor(0.95, 0.98, most_free_ends=13, rooms=6, rooms_joined=6),
    "test_blueprint": Floor(0.81, 0.85, most_free_ends=24, rooms=9, rooms_joined=8),
}


@pytest.mark.parametrize("plan", sorted(FLOORS))
def test_scores_stay_above_their_floor(plan: str) -> None:
    labels = load_labels(ROOT / "labels" / f"{plan}.json")
    image = ROOT / labels.image
    if not image.exists():
        pytest.skip(f"{labels.image} is not in this checkout")

    found = detect_plan(load_grayscale(image), labels.dpi)
    tolerance = mm_to_px(MATCH_TOLERANCE_MM, labels.dpi)
    walls = score_walls(found.walls, [w.segment() for w in labels.walls], max_offset=tolerance)
    windows = score_windows(found.windows, [w.segment() for w in labels.windows], max_offset=tolerance)

    floor = FLOORS[plan]
    assert walls.f1 >= floor.wall_f1, f"wall F1 fell to {walls.f1:.2f}"
    assert windows.f1 >= floor.window_f1, f"window F1 fell to {windows.f1:.2f}"

    free = free_ends(found.walls, found.junctions)
    assert len(free) <= floor.most_free_ends, f"{len(free)} wall ends are free"

    graph = room_graph(found.doors)
    joined = max((len(reachable(graph, room.id)) for room in found.rooms), default=0)
    assert len(found.rooms) >= floor.rooms, f"only {len(found.rooms)} rooms found"
    assert joined >= floor.rooms_joined, f"only {joined} rooms are joined by doorways"


def test_synthetic_plan_has_exactly_its_six_rooms_and_six_doors() -> None:
    """The synthetic plan is drawn from known geometry: six rooms, five inside doors
    and a front door. Every room must be reachable from every other."""
    labels = load_labels(ROOT / "labels" / "synthetic_plan.json")
    image = ROOT / labels.image
    if not image.exists():
        pytest.skip(f"{labels.image} is not in this checkout")

    found = detect_plan(load_grayscale(image), labels.dpi)

    assert len(found.rooms) == 6
    assert len(found.doors) == 6
    assert sum(1 for d in found.doors if d.connects and OUTSIDE in d.connects) == 1
    assert len(reachable(room_graph(found.doors), found.rooms[0].id)) == 6
