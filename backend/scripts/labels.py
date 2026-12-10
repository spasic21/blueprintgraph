"""Create and check ground-truth label files.

Usage:
    uv run python scripts/labels.py draft data/plan.png 300
        Run the pipeline and write everything it finds (walls, windows, doors and
        rooms) to labels/plan.json as a starting point, each noted "auto".

    uv run python scripts/labels.py draft-rooms labels/plan.json
        Add draft doors and rooms to an existing label file, leaving its walls
        and windows as they are. For plans whose walls are already checked.

    uv run python scripts/labels.py show labels/plan.json
        Draw the labels over the image to outputs/<plan>/labels.png: walls
        (green, numbered), windows (blue), doors (orange, numbered d0, d1, ...),
        rooms (black dot and name), and a thin line from each door to the rooms
        it connects.

Drafts are a starting point. Correct the file by hand: delete wrong entries,
add missing ones, and clear the "auto" note once an entry is checked. Rooms are
drafted as "room 0", "room 1", ... in the same order as 6_rooms.png; rename them
to something readable (and update the doors' "connects" to match).
"""

import argparse
from pathlib import Path

import cv2

from blueprintgraph.evaluation.labels import (
    OUTSIDE_NAME,
    DoorLabel,
    PlanLabels,
    RoomLabel,
    WallLabel,
    WindowLabel,
    load_labels,
    save_labels,
)
from blueprintgraph.geometry import opening_ends
from blueprintgraph.models import OUTSIDE, Opening, Point, walls_by_id
from blueprintgraph.pipeline import Detection, detect_plan
from blueprintgraph.preprocess.load import load_grayscale

GREEN = (0, 160, 0)
BLUE = (200, 80, 0)
ORANGE = (0, 140, 255)
BLACK = (30, 30, 30)


def _rounded(p: Point) -> tuple[int, int]:
    return round(p.x), round(p.y)


def _draft_openings(found: Detection) -> tuple[list[WindowLabel], list[DoorLabel], list[RoomLabel]]:
    """Windows, doors and rooms from a detection, as draft labels noted "auto"."""

    by_id = walls_by_id(found.walls)
    rooms: list[RoomLabel] = []
    name_of = {OUTSIDE: OUTSIDE_NAME}

    for i, room in enumerate(found.rooms):  # numbered as in 6_rooms.png
        if room.center is not None:
            rooms.append(RoomLabel(at=_rounded(room.center), name=f"room {i}", note="auto"))
            name_of[room.id] = f"room {i}"

    def ends(opening: Opening) -> tuple[tuple[int, int], tuple[int, int]] | None:
        if opening.wall_id not in by_id:
            return None

        start, end = opening_ends(opening, by_id[opening.wall_id])

        return _rounded(start), _rounded(end)

    windows = [WindowLabel(start=e[0], end=e[1], note="auto") for w in found.windows if (e := ends(w))]
    doors: list[DoorLabel] = []

    for door in found.doors:
        if (e := ends(door)) is None:
            continue

        sides = door.connects
        connects = (name_of[sides[0]], name_of[sides[1]]) if sides and all(s in name_of for s in sides) else None
        doors.append(DoorLabel(start=e[0], end=e[1], connects=connects, note="auto"))

    return windows, doors, rooms


def draft(image_path: Path, dpi: float) -> None:
    out = Path("labels") / f"{image_path.stem}.json"

    if out.exists():
        raise SystemExit(f"{out} already exists; refusing to overwrite hand-made labels (see draft-rooms)")

    found = detect_plan(load_grayscale(image_path), dpi)
    walls = [WallLabel(start=_rounded(w.start), end=_rounded(w.end), note="auto") for w in found.walls]
    windows, doors, rooms = _draft_openings(found)

    out.parent.mkdir(exist_ok=True)
    save_labels(PlanLabels(image=image_path.as_posix(), dpi=dpi, walls=walls, windows=windows, doors=doors, rooms=rooms), out)

    print(f"Wrote {len(walls)} walls, {len(windows)} windows, {len(doors)} doors and {len(rooms)} rooms to {out}")


def draft_rooms(labels_path: Path) -> None:
    labels = load_labels(labels_path)

    if labels.doors or labels.rooms:
        raise SystemExit(f"{labels_path} already has doors or rooms; refusing to overwrite them")

    found = detect_plan(load_grayscale(Path(labels.image)), labels.dpi)
    _, doors, rooms = _draft_openings(found)
    save_labels(labels.model_copy(update={"doors": doors, "rooms": rooms}), labels_path)

    print(f"Added {len(doors)} draft doors and {len(rooms)} draft rooms to {labels_path}")


def show(labels_path: Path) -> None:
    labels = load_labels(labels_path)
    gray = load_grayscale(Path(labels.image))
    canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    width = max(1, round(gray.shape[1] / 600))
    font = width / 3

    def line(a: tuple[float, float], b: tuple[float, float], color: tuple[int, int, int], thickness: int) -> None:
        cv2.line(canvas, (round(a[0]), round(a[1])), (round(b[0]), round(b[1])), color, thickness)

    def text(label: str, at: tuple[float, float], color: tuple[int, int, int]) -> None:
        corner = (round(at[0]) + 3 * width, round(at[1]) - 3 * width)
        cv2.putText(canvas, label, corner, cv2.FONT_HERSHEY_SIMPLEX, font, color, width)

    def middle(start: tuple[float, float], end: tuple[float, float]) -> tuple[float, float]:
        return (start[0] + end[0]) / 2, (start[1] + end[1]) / 2

    room_at = {room.name: room.at for room in labels.rooms}

    for door in labels.doors:
        for side in door.connects or ():
            if side in room_at:
                line(middle(door.start, door.end), room_at[side], BLACK, max(1, width // 2))

    for i, wall in enumerate(labels.walls):
        line(wall.start, wall.end, GREEN, 2 * width)
        text(str(i), middle(wall.start, wall.end), GREEN)

    for window in labels.windows:
        line(window.start, window.end, BLUE, 4 * width)

    for i, door in enumerate(labels.doors):
        line(door.start, door.end, ORANGE, 5 * width)
        text(f"d{i}", middle(door.start, door.end), ORANGE)

    for room in labels.rooms:
        cv2.circle(canvas, (round(room.at[0]), round(room.at[1])), 4 * width, BLACK, -1)
        text(room.name, room.at, BLACK)

    out_dir = Path("outputs") / Path(labels.image).stem
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "labels.png"
    cv2.imwrite(str(out), canvas)

    counts = f"{len(labels.walls)} walls, {len(labels.windows)} windows, {len(labels.doors)} doors, {len(labels.rooms)} rooms"
    print(f"{counts} drawn to {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    draft_cmd = commands.add_parser("draft", help="Write pipeline output as a new draft label file")
    draft_cmd.add_argument("image", type=Path)
    draft_cmd.add_argument("dpi", type=float)

    rooms_cmd = commands.add_parser("draft-rooms", help="Add draft doors and rooms to an existing label file")
    rooms_cmd.add_argument("labels", type=Path)

    show_cmd = commands.add_parser("show", help="Draw a label file over its image")
    show_cmd.add_argument("labels", type=Path)

    args = parser.parse_args()

    if args.command == "draft":
        draft(args.image, args.dpi)
    elif args.command == "draft-rooms":
        draft_rooms(args.labels)
    else:
        show(args.labels)


if __name__ == "__main__":
    main()
