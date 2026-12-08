from pathlib import Path

import pytest
from pydantic import ValidationError

from blueprintgraph.evaluation.labels import (
    PlanLabels,
    WallLabel,
    WindowLabel,
    load_labels,
    save_labels,
)


def test_labels_round_trip_through_a_file(tmp_path: Path) -> None:
    labels = PlanLabels(
        image="data/test_blueprint.png",
        dpi=48,
        walls=[
            WallLabel(start=(8, 12), end=(548, 12), note="exterior top"),
            WallLabel(start=(205, 180), end=(205, 320)),
        ],
    )

    path = tmp_path / "plan.json"

    save_labels(labels, path)

    assert load_labels(path) == labels


def test_zero_length_wall_is_rejected() -> None:
    with pytest.raises(ValidationError, match="zero length"):
        WallLabel(start=(10, 10), end=(10, 10))


def test_hand_written_json_loads(tmp_path: Path) -> None:
    path = tmp_path / "plan.json"

    path.write_text(
        '{"image": "data/plan.png", "dpi": 48, "walls": [{"start": [1, 2], "end": [3, 4]}]}',
        encoding="utf-8",
    )

    labels = load_labels(path)

    assert labels.walls[0].segment()[1].y == 4


def test_windows_round_trip_through_a_file(tmp_path: Path) -> None:
    labels = PlanLabels(
        image="data/plan.png",
        dpi=48,
        walls=[WallLabel(start=(8, 12), end=(548, 12))],
        windows=[WindowLabel(start=(100, 12), end=(160, 12), note="north, bedroom")],
    )
    path = tmp_path / "plan.json"

    save_labels(labels, path)

    assert load_labels(path) == labels


def test_label_file_without_windows_stills_loads(tmp_path: Path) -> None:
    path = tmp_path / "plan.json"
    path.write_text('{"image": "data/plan.png", "dpi": 48, "walls": [{"start": [1, 2], "end": [3, 4]}]}', encoding="utf-8")

    assert load_labels(path).windows == []
