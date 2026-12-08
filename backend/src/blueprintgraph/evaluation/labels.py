"""Hand-labeld ground truth for evaluating the pipeline.

One JSON file per plan, kept inversion control.
Walls are centerlines in the pixel coordinates of the original image, written as [x, y] pairs so they are quick to type by hand.
"""

import json
from pathlib import Path
from typing import Self

from pydantic import BaseModel, Field, model_validator

from blueprintgraph.detect.geometry import Segment
from blueprintgraph.models import Point

Coordinate = tuple[float, float]


class WallLabel(BaseModel):
    """One straight, continuous stretch of wall, as its centerline."""

    start: Coordinate
    end: Coordinate
    note: str | None = None

    @model_validator(mode="after")
    def _not_zero_length(self) -> Self:
        if self.start == self.end:
            raise ValueError(f"Wall label has zero length at {self.start}")

        return self

    def segment(self) -> Segment:
        return Point(x=self.start[0], y=self.start[1]), Point(x=self.end[0], y=self.end[1])


class WindowLabel(BaseModel):
    """One window, as the stretch of wall centerline it occupies (jamb to jamb)."""

    start: Coordinate
    end: Coordinate
    note: str | None = None

    @model_validator(mode="after")
    def _not_zero_length(self) -> Self:
        if self.start == self.end:
            raise ValueError(f"Window label has zero length at {self.start}")

        return self

    def segment(self) -> Segment:
        return Point(x=self.start[0], y=self.start[1]), Point(x=self.end[0], y=self.end[1])


class PlanLabels(BaseModel):
    """Ground truth for one plan image."""

    image: str
    dpi: float = Field(gt=0)
    walls: list[WallLabel]
    windows: list[WindowLabel] = Field(default_factory=list)


def load_labels(path: Path) -> PlanLabels:
    """Read a validate a label file."""

    return PlanLabels.model_validate_json(path.read_text(encoding="utf-8"))


def save_labels(labels: PlanLabels, path: Path) -> None:
    """Write a label file, one wall per line so hand edits and git diff stay readable."""

    def compact(value: float) -> float | int:
        return int(value) if float(value).is_integer() else value

    def rows(items: list[WallLabel] | list[WindowLabel]) -> str:
        lines = []

        for item in items:
            entry: dict[str, object] = {
                "start": [compact(v) for v in item.start],
                "end": [compact(v) for v in item.end],
            }

            if item.note:
                entry["note"] = item.note

            lines.append("    " + json.dumps(entry))

        return ",\n".join(lines)

    text = (
        "{\n"
        f'  "image": {json.dumps(labels.image)},\n'
        f'  "dpi": {compact(labels.dpi)}, \n'
        '   "walls": [\n' + rows(labels.walls) + "\n  ]"
    )

    if labels.windows:
        text += ',\n   "windows": [\n' + rows(labels.windows) + "\n  ]"

    text += "\n}\n"

    path.write_text(text, encoding="utf-8")
