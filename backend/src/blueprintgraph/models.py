from __future__ import annotations

from collections.abc import Iterable, Mapping
from enum import StrEnum
from typing import Self
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, model_validator

# Detections below this confidence are flagged for a human to check.
REVIEW_CONFIDENCE = 0.7

# Floor-to-floor height used until a plan gives its own.
DEFAULT_FLOOR_HEIGHT_MM = 2700.0


class Provenance(StrEnum):
    """Where an object came from. Governs re-run merge behavior"""

    DETECTED = "detected"
    EDITED = "edited"
    MANUAL = "manual"


class ScaleSource(StrEnum):
    SCALE_BAR = "scale_bar"
    DIMENSION_TEXT = "dimension_text"
    MANUAL = "manual"
    ASSUMED = "assumed"


class OpeningKind(StrEnum):
    DOOR = "door"
    WINDOW = "window"
    OPENING = "opening"
    STAIR = "stair"
    ELEVATOR = "elevator"


class RoomType(StrEnum):
    UNKNOWN = "unknown"
    ROOM = "room"
    CORRIDOR = "corridor"
    STAIRWELL = "stairwell"
    BATHROOM = "bathroom"
    UTILITY = "utility"
    OUTDOOR = "outdoor"


class Point(BaseModel):
    """A point in canonical raster pixel space."""

    x: float
    y: float


class Entity(BaseModel):
    """Base for anything that can be detected, edited, or hand-placed"""

    id: UUID = Field(default_factory=uuid4)
    provenance: Provenance = Provenance.DETECTED
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @property
    def needs_review(self) -> bool:
        """Low-confidence detections the editor should flag for a human."""

        return self.provenance is Provenance.DETECTED and self.confidence < REVIEW_CONFIDENCE


class Scale(BaseModel):
    """Pixel-to-world conversion for one plan."""

    pixels_per_mm: float = Field(gt=0)
    source: ScaleSource
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    def to_mm(self, pixels: float) -> float:
        return pixels / self.pixels_per_mm

    def to_pixels(self, mm: float) -> float:
        return mm * self.pixels_per_mm


class Wall(Entity):
    """A wall stored as a centerline plus thickness

    Not as a boundary polygon. Adjacent rooms share one wall; extruding room
    boundaries in 3D would produce doubled walls between every pair.
    """

    start: Point
    end: Point
    thickness_px: float = Field(gt=0)
    height_mm: float | None = None


class Opening(Entity):
    """A door, window, or unobstructed gap. Becomes an edge in the routing graph."""

    kind: OpeningKind
    position: Point
    width_px: float = Field(gt=0)
    wall_id: UUID | None = None
    # True for a doorway that runs square to its wall, from the wall's end
    # across to a staggered wall beside it, rather than along the wall's line.
    across_wall: bool = False
    connects: tuple[UUID, UUID] | None = None
    swing_degrees: float | None = None

    @property
    def is_traversable(self) -> bool:
        return self.kind is not OpeningKind.WINDOW


# Stands for "outside the building" in Opening.connects, for doors that lead out.
OUTSIDE = UUID(int=0)


def walls_by_id(walls: Iterable[Wall]) -> dict[UUID, Wall]:
    """Index walls by id, so each opening's wall is found without searching a list."""

    return {wall.id: wall for wall in walls}


def opening_wall(opening: Opening, walls: Mapping[UUID, Wall]) -> Wall:
    """The wall an opening lies on, which gives it its direction."""

    wall = walls.get(opening.wall_id) if opening.wall_id is not None else None

    if wall is None:
        raise ValueError(f"opening {opening.id} does not belong to any of the walls given")

    return wall


class Room(Entity):
    """An enclosed space. Becomes a node in the routing graph."""

    polygon: list[Point] = Field(min_length=3)
    center: Point | None = None  # a point well inside the room, for labels and graph drawing
    name: str | None = None
    room_type: RoomType = RoomType.UNKNOWN

    def area_px(self) -> float:
        """Shoelace formula. Kept dependency-free so models stay importable
        without the geo extras installed."""

        points = self.polygon
        total = sum(
            points[i].x * points[(i + 1) % len(points)].y - points[(i + 1) % len(points)].x * points[i].y
            for i in range(len(points))
        )

        return abs(total) / 2.0


class Floor(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    level: int = 0
    label: str | None = None
    height_mm: float = DEFAULT_FLOOR_HEIGHT_MM
    rooms: list[Room] = Field(default_factory=list)
    walls: list[Wall] = Field(default_factory=list)
    openings: list[Opening] = Field(default_factory=list)


class FloorPlan(BaseModel):
    """Top-level artifact. This is what the API returns and the editor edits"""

    id: UUID = Field(default_factory=uuid4)
    source_uri: str
    dpi: float = Field(default=300.0, gt=0)
    scale: Scale | None = None
    floors: list[Floor] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _levels_unique(self) -> Self:
        levels = [f.level for f in self.floors]
        if len(levels) != len(set(levels)):
            raise ValueError("Floor levels must be unique")

        return self

    @property
    def is_scaled(self) -> bool:
        return self.scale is not None

    def review_queue(self) -> list[Entity]:
        """Everything the editor should flag, in one list."""

        return [
            entity for floor in self.floors for entity in (*floor.rooms, *floor.walls, *floor.openings) if entity.needs_review
        ]
