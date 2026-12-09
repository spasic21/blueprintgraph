"""Run the pipeline on one image and write every intermediate stage to disk.

Usage:
    uv run python scripts/run_pipeline.py data/plan.png [dpi]

Writes to outputs/<image name>/:
    1_binary.png      ink (white) and paper (black)
    2_thick.png       ink thicker than a pen line: hatching and fill joined into bands
    3_horizontal.png  long horizontal bands
    4_vertical.png    long vertical bands
    5_walls.png       detected walls, windows, stairs and junctions drawn over the original
    6_rooms.png       rooms, doorways and the room graph drawn over the original
    plan.json         the result as a FloorPlan
    plan.geojson      the same as GeoJSON
"""

import json
import sys
from pathlib import Path

import cv2

from blueprintgraph.debug.overlay import (
    draw_doors,
    draw_junctions,
    draw_room_graph,
    draw_rooms,
    draw_walls,
    draw_windows,
)
from blueprintgraph.detect.junctions import free_ends
from blueprintgraph.detect.rooms import OUTSIDE, reachable, room_graph
from blueprintgraph.export.geojson import to_geojson
from blueprintgraph.pipeline import detect_plan, to_floor_plan
from blueprintgraph.preprocess.load import load_grayscale
from blueprintgraph.preprocess.pen import pen_width_px


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: run_pipeline.py <image> [dpi]")

    path = Path(sys.argv[1])
    dpi = float(sys.argv[2]) if len(sys.argv) > 2 else 300.0

    out_dir = Path("outputs") / path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    gray = load_grayscale(path)
    found = detect_plan(gray, dpi)

    print(f"Loaded {path}  shape={gray.shape}  dpi={dpi}  pen={pen_width_px(found.binary):.1f}px")

    cv2.imwrite(str(out_dir / "1_binary.png"), found.binary)
    cv2.imwrite(str(out_dir / "2_thick.png"), found.bands.thick)
    cv2.imwrite(str(out_dir / "3_horizontal.png"), found.bands.horizontal)
    cv2.imwrite(str(out_dir / "4_vertical.png"), found.bands.vertical)

    overlay = draw_windows(draw_walls(gray, found.walls), found.windows, found.walls)

    for stair in found.stairs:
        corners = (round(stair.x0), round(stair.y0)), (round(stair.x1), round(stair.y1))
        cv2.rectangle(overlay, *corners, (0, 160, 0), 2)

    free = free_ends(found.walls, found.junctions)
    draw_junctions(overlay, found.junctions, free, radius=max(4, round(dpi / 50)))
    cv2.imwrite(str(out_dir / "5_walls.png"), overlay)

    print(f"walls={len(found.walls)}  windows={len(found.windows)}  stairs={len(found.stairs)}")
    print(f"junctions={len(found.junctions)}  free ends={len(free)} of {2 * len(found.walls)}")

    dot = max(4, round(dpi / 40))
    picture = draw_rooms(gray, found.rooms)
    picture = draw_windows(draw_walls(picture, found.walls), found.windows, found.walls)
    picture = draw_doors(picture, found.doors, found.walls)
    picture = draw_room_graph(picture, found.rooms, found.doors, dot)
    cv2.imwrite(str(out_dir / "6_rooms.png"), picture)

    graph = room_graph(found.doors)
    outside = sum(1 for d in found.doors if d.connects and OUTSIDE in d.connects)
    joined = max((len(reachable(graph, room.id)) for room in found.rooms), default=0)

    print(f"rooms={len(found.rooms)}  doors={len(found.doors)} ({outside} to outside)")
    print(f"largest group of rooms joined by doors: {joined} of {len(found.rooms)}")

    plan = to_floor_plan(found, source_uri=str(path), dpi=dpi)
    (out_dir / "plan.json").write_text(plan.model_dump_json(indent=2), encoding="utf-8")

    geojson = to_geojson(plan, image_height=gray.shape[0])
    (out_dir / "plan.geojson").write_text(json.dumps(geojson, indent=1), encoding="utf-8")

    print(f"Wrote {out_dir}/")


if __name__ == "__main__":
    main()
