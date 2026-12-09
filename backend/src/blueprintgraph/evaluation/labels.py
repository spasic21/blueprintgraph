"""Hand-labelled ground truth for evaluating the pipeline.

One JSON file per plan, kept in version control. Walls and windows are
centerlines in the pixel coordinates of the original image, written as [x, y]
pairs so they are quick to type by hand.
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


class PlanLabels(BaseModel):
    """Ground truth for one plan image."""

    image: str
    dpi: float = Field(gt=0)
    walls: list[WallLabel]
    windows: list[WindowLabel] = Field(default_factory=list)


def load_labels(path: Path) -> PlanLabels:
    """Read and validate a label file."""

    return PlanLabels.model_validate_json(path.read_text(encoding="utf-8"))


def save_labels(labels: PlanLabels, path: Path) -> None:
    """Write a label file, one wall per line so hand edits and git diff stay readable."""

    def compact(value: float) -> float | int:
        return int(value) if float(value).is_integer() else value

    def rows(items: Sequence[SegmentLabel]) -> str:
        """A JSON list with one entry per line."""

        if not items:
            return "[]"

        lines = []

        for item in items:
            entry: dict[str, object] = {
                "start": [compact(v) for v in item.start],
                "end": [compact(v) for v in item.end],
            }

            if item.note:
                entry["note"] = item.note

            lines.append("    " + json.dumps(entry))

        return "[\n" + ",\n".join(lines) + "\n  ]"

    fields = [
        f'  "image": {json.dumps(labels.image)}',
        f'  "dpi": {compact(labels.dpi)}',
        f'  "walls": {rows(labels.walls)}',
    ]

    if labels.windows:
        fields.append(f'  "windows": {rows(labels.windows)}')

    path.write_text("{\n" + ",\n".join(fields) + "\n}\n", encoding="utf-8")
