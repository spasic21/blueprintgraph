import json

from blueprintgraph.detect.rooms import OUTSIDE
from blueprintgraph.export.geojson import to_geojson
from blueprintgraph.models import Floor, FloorPlan, Opening, OpeningKind, Point, Room, Wall


def plan_with(
    rooms: list[Room] | None = None, walls: list[Wall] | None = None, openings: list[Opening] | None = None
) -> FloorPlan:
    floor = Floor(rooms=rooms or [], walls=walls or [], openings=openings or [])
    return FloorPlan(source_uri="plan.png", dpi=200, floors=[floor])


def only_feature(plan: FloorPlan, **options: int) -> dict:
    features = to_geojson(plan, **options)["features"]
    assert len(features) == 1
    return features[0]


def test_wall_becomes_a_line_along_its_centerline() -> None:
    wall = Wall(start=Point(x=10, y=20), end=Point(x=110, y=20), thickness_px=8)

    feature = only_feature(plan_with(walls=[wall]))

    assert feature["id"] == str(wall.id)
    assert feature["geometry"] == {"type": "LineString", "coordinates": [[10, 20], [110, 20]]}
    assert feature["properties"]["kind"] == "wall"
    assert feature["properties"]["thickness_px"] == 8


def test_room_becomes_a_closed_polygon() -> None:
    corners = [Point(x=0, y=0), Point(x=10, y=0), Point(x=10, y=20), Point(x=0, y=20)]
    room = Room(polygon=corners, center=Point(x=5, y=10), name="Hall")

    feature = only_feature(plan_with(rooms=[room]))

    ring = feature["geometry"]["coordinates"][0]
    
    assert feature["geometry"]["type"] == "Polygon"
    assert len(ring) == 5 and ring[0] == ring[-1]  # first corner repeated to close the ring
    assert feature["properties"]["kind"] == "room"
    assert feature["properties"]["name"] == "Hall"
    assert feature["properties"]["area_px"] == 200
    assert feature["properties"]["center"] == [5, 10]


def test_doorway_is_a_line_across_the_opening_and_names_what_it_joins() -> None:
    wall = Wall(start=Point(x=0, y=50), end=Point(x=100, y=50), thickness_px=8)
    room = Room(polygon=[Point(x=0, y=0), Point(x=100, y=0), Point(x=100, y=50)])
    door = Opening(
        kind=OpeningKind.DOOR,
        position=Point(x=130, y=50),
        width_px=60,
        wall_id=wall.id,
        connects=(room.id, OUTSIDE),
    )

    features = to_geojson(plan_with(walls=[wall], openings=[door]))["features"]
    feature = next(f for f in features if f["properties"]["kind"] == "door")

    assert feature["geometry"] == {"type": "LineString", "coordinates": [[100, 50], [160, 50]]}
    assert feature["properties"]["connects"] == [str(room.id), "outside"]
    assert feature["properties"]["wall_id"] == str(wall.id)
    assert feature["properties"]["traversable"] is True


def test_window_is_not_traversable() -> None:
    wall = Wall(start=Point(x=0, y=50), end=Point(x=100, y=50), thickness_px=8)
    window = Opening(
        kind=OpeningKind.WINDOW, position=Point(x=50, y=50), width_px=30, wall_id=wall.id
    )

    features = to_geojson(plan_with(walls=[wall], openings=[window]))["features"]
    feature = next(f for f in features if f["properties"]["kind"] == "window")

    assert feature["geometry"]["coordinates"] == [[35, 50], [65, 50]]
    assert feature["properties"]["traversable"] is False
    assert feature["properties"]["connects"] is None


def test_opening_without_a_wall_is_a_point() -> None:
    door = Opening(kind=OpeningKind.DOOR, position=Point(x=30, y=40), width_px=60)

    feature = only_feature(plan_with(openings=[door]))

    assert feature["geometry"] == {"type": "Point", "coordinates": [30, 40]}


def test_image_height_flips_y_so_the_plan_is_the_right_way_up() -> None:
    wall = Wall(start=Point(x=10, y=20), end=Point(x=110, y=30), thickness_px=8)
    plan = plan_with(walls=[wall])

    flipped = to_geojson(plan, image_height=100)
    raw = to_geojson(plan)

    assert flipped["features"][0]["geometry"]["coordinates"] == [[10, 80], [110, 70]]
    assert flipped["blueprintgraph"]["y_axis"] == "up"
    assert flipped["blueprintgraph"]["image_height"] == 100
    assert raw["features"][0]["geometry"]["coordinates"] == [[10, 20], [110, 30]]
    assert raw["blueprintgraph"]["y_axis"] == "down"


def test_result_can_be_written_as_json() -> None:
    wall = Wall(start=Point(x=10, y=20), end=Point(x=110, y=20), thickness_px=8)
    room = Room(polygon=[Point(x=0, y=0), Point(x=10, y=0), Point(x=10, y=20)])

    document = to_geojson(plan_with(walls=[wall], rooms=[room]), image_height=100)

    assert json.loads(json.dumps(document)) == document
    assert document["type"] == "FeatureCollection"
    assert document["blueprintgraph"]["units"] == "pixels"