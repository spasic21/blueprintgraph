import numpy as np

from blueprintgraph.models import FloorPlan, OpeningKind
from blueprintgraph.pipeline import detect_plan, to_floor_plan


def test_detect_plan_finds_a_wall_and_returns_its_working_images() -> None:
    gray = np.full((300, 600), 255, dtype=np.uint8)
    gray[140:160, 50:550] = 0  # one solid horizontal wall, dark ink on white paper
    gray[40:42, 50:550] = 0  # a thin line, so the pen width reads as thin

    found = detect_plan(gray, dpi=200)

    assert len(found.walls) == 1
    assert found.windows == [] and found.stairs == []
    assert found.binary.shape == gray.shape
    assert found.binary[150, 300] == 255  # ink is white in the binary image


def test_floor_plan_holds_everything_on_one_floor_and_survives_saving() -> None:
    grey = np.full((500, 700), 255, dtype=np.uint8)
    grey[100:120, 100:600] = 0  # four solid walls around a box
    grey[380:400, 100:600] = 0
    grey[100:400, 100:120] = 0
    grey[100:400, 580:600] = 0
    
    for y in range(20, 80, 10):  # thin lines outside it, so the pen width reads as thin
        grey[y : y + 2, 100:600] = 0

    found = detect_plan(grey, dpi=200)
    plan = to_floor_plan(found, "box.png", dpi=200)

    assert len(plan.floors) == 1
    assert len(plan.floors[0].walls) == 4
    assert len(plan.floors[0].rooms) == 1
    assert all(o.kind in (OpeningKind.DOOR, OpeningKind.WINDOW) for o in plan.floors[0].openings)
    assert FloorPlan.model_validate_json(plan.model_dump_json()) == plan