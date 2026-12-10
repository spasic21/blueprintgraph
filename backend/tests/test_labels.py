from pathlib import Path

import pytest
from pydantic import ValidationError

from blueprintgraph.evaluation.labels import (
    DoorLabel,
    PlanLabels,
    RoomLabel,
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


def test_label_file_has_one_entry_per_line_and_consistent_indentation(tmp_path: Path) -> None:
    labels = PlanLabels(
        image="data/plan.png",
        dpi=300,
        walls=[WallLabel(start=(0, 0), end=(10.5, 0), note="top")],
        windows=[WindowLabel(start=(2, 0), end=(4, 0))],
    )
    path = tmp_path / "plan.json"

    save_labels(labels, path)

    assert path.read_text(encoding="utf-8") == (
        "{\n"
        '  "image": "data/plan.png",\n'
        '  "dpi": 300,\n'
        '  "walls": [\n'
        '    {"start": [0, 0], "end": [10.5, 0], "note": "top"}\n'
        "  ],\n"
        '  "windows": [\n'
        '    {"start": [2, 0], "end": [4, 0]}\n'
        "  ]\n"
        "}\n"
    )


def test_empty_wall_list_is_written_compactly(tmp_path: Path) -> None:
    path = tmp_path / "plan.json"

    save_labels(PlanLabels(image="data/plan.png", dpi=300, walls=[]), path)

    assert '"walls": []' in path.read_text(encoding="utf-8")
    assert load_labels(path).walls == []


def test_doors_and_rooms_round_trip_through_a_file(tmp_path: Path) -> None:
    labels = PlanLabels(
        image="data/plan.png",
        dpi=300,
        walls=[WallLabel(start=(0, 0), end=(100, 0))],
        doors=[DoorLabel(start=(40, 0), end=(60, 0), connects=("hall", "outside"), note="front")],
        rooms=[RoomLabel(at=(50, 30), name="hall")],
    )
    path = tmp_path / "plan.json"

    save_labels(labels, path)
    text = path.read_text(encoding="utf-8")

    assert load_labels(path) == labels
    assert '{"start": [40, 0], "end": [60, 0], "connects": ["hall", "outside"], "note": "front"}' in text
    assert '{"at": [50, 30], "name": "hall"}' in text


def test_door_naming_an_unknown_room_is_rejected() -> None:
    with pytest.raises(ValidationError, match="unknown room"):
        PlanLabels(
            image="p.png",
            dpi=300,
            walls=[],
            doors=[DoorLabel(start=(0, 0), end=(10, 0), connects=("hall", "kitchen"))],
            rooms=[RoomLabel(at=(5, 5), name="hall")],
        )


def test_room_names_must_be_unique_and_not_outside() -> None:
    with pytest.raises(ValidationError, match="unique"):
        PlanLabels(image="p.png", dpi=300, walls=[], rooms=[RoomLabel(at=(0, 0), name="bath")] * 2)

    with pytest.raises(ValidationError, match="reserved"):
        PlanLabels(image="p.png", dpi=300, walls=[], rooms=[RoomLabel(at=(0, 0), name="outside")])
