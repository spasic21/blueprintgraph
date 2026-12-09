from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from blueprintgraph.models import FloorPlan, OpeningKind, Point
from blueprintgraph.pipeline import Detection, detect_plan, to_floor_plan
from blueprintgraph.preprocess.load import load_grayscale
from blueprintgraph.settings import (
    BinarizeMethod,
    BinarizeSettings,
    DoorSettings,
    InkSettings,
    JunctionSettings,
    PipelineSettings,
    RoomSettings,
    StairSettings,
    WallSettings,
    WindowSettings,
)

SYNTHETIC = Path(__file__).parent.parent / "data" / "synthetic_plan.png"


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


def summary(found: Detection) -> tuple[object, ...]:
    """What was detected, without ids (which differ on every run)."""

    def at(p: Point) -> tuple[float, float]:
        return round(p.x, 3), round(p.y, 3)

    return (
        [(at(w.start), at(w.end), round(w.thickness_px, 3)) for w in found.walls],
        [at(o.position) for o in found.windows],
        [at(o.position) for o in found.doors],
        [[at(p) for p in r.polygon] for r in found.rooms],
        [(s.x0, s.y0, s.x1, s.y1) for s in found.stairs],
    )


@cache
def synthetic_default() -> tuple[object, ...]:
    return summary(detect_plan(load_grayscale(SYNTHETIC), dpi=300))


def test_default_settings_are_what_detect_plan_uses_without_any() -> None:
    found = detect_plan(load_grayscale(SYNTHETIC), dpi=300, settings=PipelineSettings())

    assert summary(found) == synthetic_default()


@pytest.mark.parametrize(
    "changed",
    [
        {"binarize": BinarizeSettings(method=BinarizeMethod.ADAPTIVE)},
        {"ink": InkSettings(min_wall_pens=4.0)},
        {"walls": WallSettings(min_aspect=8.0)},
        {"stairs": StairSettings(min_treads=40)},
        {"windows": WindowSettings(min_coverage=1.01)},
        {"junctions": JunctionSettings(reach=0.0)},
        {"doors": DoorSettings(max_width_mm=1.0)},
        {"rooms": RoomSettings(min_area_mm2=1e6)},
    ],
    ids=lambda changed: next(iter(changed)),
)
def test_every_settings_group_reaches_its_step(changed: dict[str, object]) -> None:
    """Guards against a group that detect_plan accepts but never passes on."""

    settings = replace(PipelineSettings(), **changed)
    found = detect_plan(load_grayscale(SYNTHETIC), dpi=300, settings=settings)

    assert summary(found) != synthetic_default()
