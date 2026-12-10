"""Hand-labelled ground truth for evaluating the pipeline.

One JSON file per plan, kept in version control. Coordinates are pixels in the
original image, written as [x, y] pairs so they are quick to type by hand.
Walls, windows and doors are stretches of wall centerline. Rooms are one point
anywhere inside the room, with a name; each door names the two rooms it joins
(or "outside"), which gives the room graph.
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Self

from pydantic import BaseModel, Field, model_validator

from blueprintgraph.geometry import Segment
from blueprintgraph.models import Point

Coordinate = tuple[float, float]


class SegmentLabel(BaseModel):
    """A labelled stretch of wall centerline, from 'start' to 'end'."""

    start: Coordinate
    end: Coordinate
    note: str | None = None

    @model_validator(mode="after")
    def _not_zero_length(self) -> Self:
        if self.start == self.end:
            raise ValueError(f"{type(self).__name__} has zero length at {self.start}")

        return self

    def segment(self) -> Segment:
        return Point(x=self.start[0], y=self.start[1]), Point(x=self.end[0], y=self.end[1])


class WallLabel(SegmentLabel):
    """One straight, continuous stretch of wall, as its centerline."""


class WindowLabel(SegmentLabel):
    """One window, as the stretch of wall centerline it occupies (jamb to jamb)."""


# The name a door's 'connects' uses for the outside of the building.
OUTSIDE_NAME = "outside"


class DoorLabel(SegmentLabel):
    """One doorway, as the stretch of wall line it spans (jamb to jamb).

    'connects' names the two rooms it joins, or "outside" for one of them. Leave
    it out to skip checking this door's connection.
    """

    connects: tuple[str, str] | None = None


class RoomLabel(BaseModel):
    """One room, as a point anywhere inside it, and a name unique within the plan."""

    at: Coordinate
    name: str
    note: str | None = None

    def point(self) -> Point:
        return Point(x=self.at[0], y=self.at[1])


class PlanLabels(BaseModel):
    """Ground truth for one plan image. Doors and rooms are optional."""

    image: str
    dpi: float = Field(gt=0)
    walls: list[WallLabel]
    windows: list[WindowLabel] = Field(default_factory=list)
    doors: list[DoorLabel] = Field(default_factory=list)
    rooms: list[RoomLabel] = Field(default_factory=list)

    @model_validator(mode="after")
    def _connections_name_known_rooms(self) -> Self:
        names = [room.name for room in self.rooms]

        if OUTSIDE_NAME in names:
            raise ValueError(f'"{OUTSIDE_NAME}" is reserved for the outside of the building; rename that room')

        duplicates = sorted({name for name in names if names.count(name) > 1})

        if duplicates:
            raise ValueError(f"room names must be unique; repeated: {', '.join(duplicates)}")

        known = {*names, OUTSIDE_NAME}

        for i, door in enumerate(self.doors):
            unknown = [side for side in door.connects or () if side not in known]

            if unknown:
                raise ValueError(f"door {i} connects unknown room(s): {', '.join(unknown)}")

        return self



def load_labels(path: Path) -> PlanLabels:
    """Read and validate a label file."""

    return PlanLabels.model_validate_json(path.read_text(encoding="utf-8"))


def save_labels(labels: PlanLabels, path: Path) -> None:
    """Write a label file, one entry per line so hand edits and git diff stay readable."""

    def compact(value: object) -> object:
        """Coordinates without a needless '.0'; other values as they are."""

        if isinstance(value, float) and value.is_integer():
            return int(value)

        if isinstance(value, (list, tuple)):
            return [compact(v) for v in value]

        return value

    def rows(items: Sequence[BaseModel]) -> str:
        """A JSON list with one entry per line, each entry's note last."""

        if not items:
            return "[]"

        lines = []

        for item in items:
            entry = {key: compact(value) for key, value in item.model_dump(exclude_none=True).items() if key != "note"}
            note = getattr(item, "note", None)

            if note:
                entry["note"] = note

            lines.append("    " + json.dumps(entry))

        return "[\n" + ",\n".join(lines) + "\n  ]"

    fields = [
        f'  "image": {json.dumps(labels.image)}',
        f'  "dpi": {compact(labels.dpi)}',
        f'  "walls": {rows(labels.walls)}',
    ]

    for name in ("windows", "doors", "rooms"):
        items = getattr(labels, name)

        if items:
            fields.append(f'  "{name}": {rows(items)}')

    path.write_text("{\n" + ",\n".join(fields) + "\n}\n", encoding="utf-8")
