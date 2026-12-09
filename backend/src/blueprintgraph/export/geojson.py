"""Write a FloorPlan as GeoJSON, the interchange format map tools read.

Every room, wall, door and window becomes one GeoJSON feature. Coordinates are
image pixels, not longitude and latitude: the plan is not placed on the Earth.
GIS tools such as QGIS open that as a plain flat drawing.
"""

from collections.abc import Callable
from typing import Any
from uuid import UUID

from blueprintgraph.detect.rooms import OUTSIDE, door_ends, walls_by_id
from blueprintgraph.models import Floor, FloorPlan, Opening, Point, Room, Wall

Coordinate = list[float]
Place = Callable[[Point], Coordinate]   # turns a model point into a GeoJSON coordinate


def to_geojson(plan: FloorPlan, image_height: int | None = None) -> dict[str, Any]:
    """Convert a FloorPlan to a GeoJSON FeatureCollection, as a plan dict.
    
    Rooms become Polygons; walls, doors and windows become LineStrings along
    their centerlines. Each feature's `properties.kind` says which it is, and
    its `id` is the entity's id, so a doorway's `connects` can be followed to
    the rooms it joins. That list is the routing graph.

    Image rows count downwards, but map tools draw y upwards. Pass
    `image_height` to flip y (y becomes image_height - y) so the plan appears
    the right way up; leave it out to keep raw image coordinates.

    The top-level `blueprintgraph` member records the units and the flip, so
    the file can be turned back into pixels.
    """

    def at(p: Point) -> Coordinate:
        y = p.y if image_height is None else image_height - p.y

        return [round(p.x, 1), round(y, 1)]

    features: list[dict[str, Any]] = []

    for floor in plan.floors:
        features += [_room_feature(room, floor, at) for room in floor.rooms]
        features += [_wall_feature(wall, floor, at) for wall in floor.walls]
        by_id = walls_by_id(floor.walls)
        features += [_opening_feature(o, floor, by_id, at) for o in floor.openings]

    return {
        "type": "FeatureCollection",
        "blueprintgraph": {
            "source": plan.source_uri,
            "dpi": plan.dpi,
            "units": "pixels",
            "y_axis": "down" if image_height is None else "up",
            "image_height": image_height
        },
        "features": features,
    }

def _feature(entity: Room | Wall | Opening, floor: Floor, geometry: dict[str, Any], **properties: Any) -> dict[str, Any]:
    """One GeoJSON feature, with the properties every entity shares."""

    return {
        "type": "Feature",
        "id": str(entity.id),
        "geometry": geometry,
        "properties": {
            **properties,
            "level": floor.level,
            "confidence": entity.confidence,
            "provenance": entity.provenance.value,
        }
    }

def _room_feature(room: Room, floor: Floor, at: Place) -> dict[str, Any]:
    ring = [at(p) for p in room.polygon]
    ring.append(ring[0])    # GeoJSON rings repeat their first point to close

    return _feature(
        room,
        floor,
        {"type": "Polygon", "coordinates": [ring]},
        kind="room",
        name=room.name,
        room_type=room.room_type.value,
        area_px=round(room.area_px(), 1),
        center=at(room.center) if room.center is not None else None
    )

def _wall_feature(wall: Wall, floor: Floor, at: Place) -> dict[str, Any]:
    return _feature(
        wall,
        floor,
        {"type": "LineString", "coordinates": [at(wall.start), at(wall.end)]},
        kind="wall",
        thickness_px=round(wall.thickness_px, 1)
    )

def _opening_feature(opening: Opening, floor: Floor, walls: dict[UUID, Wall], at: Place) -> dict[str, Any]:
    """A door or window: a line across the opening, or a point if its wall is unknown."""

    geometry: dict[str, Any]
    wall = walls.get(opening.wall_id) if opening.wall_id is not None else None

    if wall is not None:
        start, end = door_ends(opening, wall)    # works for any opening on a wall
        geometry = {"type": "LineString", "coordinates": [at(start), at(end)]}
    else:
        geometry = {"type": "Point", "coordinates": at(opening.position)}

    connects = None

    if opening.connects is not None:
        connects = ["outside" if side == OUTSIDE else str(side) for side in opening.connects]

    return _feature(
        opening,
        floor,
        geometry,
        kind=opening.kind.value,
        width_px=round(opening.width_px, 1),
        wall_id=str(opening.wall_id) if opening.wall_id is not None else None,
        connects=connects,
        traversable=opening.is_traversable,
    )