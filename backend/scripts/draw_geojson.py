"""Draw a plan.geojson file as a picture, using nothing but the file itself.

Usage:
    uv run python scripts/draw_geojson.py outputs/<plan>/plan.geojson

Writes <plan>/plan_from_geojson.png next to the file. This is a check that the
export is complete: if the picture shows the rooms, walls, doors, windows and
the room-to-room graph, another program can rebuild them from the file too.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

COLORS = {"wall": (0, 0, 255), "window": (255, 0, 0), "door": (0, 170, 0)}  # BGR
TINTS = [(255, 215, 180), (190, 230, 255), (200, 245, 200), (245, 200, 230), (185, 240, 240)]


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: draw_geojson.py <plan.geojson>")

    path = Path(sys.argv[1])
    document = json.loads(path.read_text(encoding="utf-8"))
    features = document["features"]
    height = document["blueprintgraph"]["image_height"]
    flipped = document["blueprintgraph"]["y_axis"] == "up"

    def pixel(coordinate: list[float]) -> tuple[int, int]:
        x, y = coordinate

        return round(x), round(height - y if flipped else y)

    points = [c for f in features for c in _coordinates(f["geometry"])]
    width = round(max(x for x, _ in points)) + 50
    canvas = np.full((height or round(max(y for _, y in points)) + 50, width, 3), 255, np.uint8)

    rooms = [f for f in features if f["properties"]["kind"] == "room"]
    center = {}

    for index, room in enumerate(rooms):
        outline = np.array([pixel(c) for c in room["geometry"]["coordinates"][0]], np.int32)
        cv2.fillPoly(canvas, [outline], TINTS[index % len(TINTS)])

        if room["properties"]["center"] is not None:
            center[room["id"]] = pixel(room["properties"]["center"])

    for feature in features:
        kind = feature["properties"]["kind"]

        if kind in COLORS:
            a, b = (pixel(c) for c in feature["geometry"]["coordinates"])
            thick = round(feature["properties"].get("thickness_px", 8)) if kind == "wall" else 8
            cv2.line(canvas, a, b, COLORS[kind], max(2, thick))

    # The graph: every doorway that joins two things, drawn through its middle.
    for feature in features:
        connects = feature["properties"].get("connects")

        if not connects or feature["geometry"]["type"] != "LineString":
            continue

        a, b = (pixel(c) for c in feature["geometry"]["coordinates"])
        middle = ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)

        for side in connects:
            if side in center:
                cv2.line(canvas, center[side], middle, (30, 30, 30), 3)

    for index, at in enumerate(center.values()):
        cv2.circle(canvas, at, 10, (30, 30, 30), -1)
        cv2.putText(canvas, str(index), (at[0] + 14, at[1] - 10), 0, 1.2, (30, 30, 30), 3)

    out = path.with_name("plan_from_geojson.png")
    cv2.imwrite(str(out), canvas)

    print(f"{len(rooms)} rooms, {len(features)} features -> {out}")

def _coordinates(geometry: dict) -> list[list[float]]:
    if geometry["type"] == "Point":
        return [geometry["coordinates"]]

    if geometry["type"] == "LineString":
        return geometry["coordinates"]

    return geometry["coordinates"][0]


if __name__ == "__main__":
    main()