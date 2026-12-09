"""Draw pipeline results over the source image for visual inspection."""

import math

import cv2
import numpy as np

from blueprintgraph.detect.junctions import Junction
from blueprintgraph.detect.rooms import door_ends, door_wall, walls_by_id
from blueprintgraph.models import Opening, Point, Room, Wall

ROOM_TINTS = [
    (255, 200, 150),
    (170, 220, 255),
    (180, 240, 180),
    (240, 180, 220),
    (160, 235, 235),
    (215, 190, 255),
    (200, 225, 160),
    (190, 200, 240),
]


def draw_segments(
    image: np.ndarray,
    segments: list[tuple[Point, Point]],
    color: tuple[int, int, int] = (0, 0, 255),
    thickness: int = 2,
) -> np.ndarray:
    """Return a color copy of 'image' with each segment drawn over it.

    Args:
        image: 2D grayscale or binary source image.
        segments: endpoint pairs, as returned by detect_segments.
        color: BGR, not RGB. Default is red.
    """

    canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    for start, end in segments:
        cv2.line(
            canvas,
            (round(start.x), round(start.y)),
            (round(end.x), round(end.y)),
            color,
            thickness,
        )

    return canvas


def draw_walls(
    image: np.ndarray,
    walls: list[Wall],
    color: tuple[int, int, int] = (0, 0, 255),
) -> np.ndarray:
    """Return a color copy of 'image' with each wall drawn at its own thickness."""

    canvas = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    for wall in walls:
        cv2.line(
            canvas,
            (round(wall.start.x), round(wall.start.y)),
            (round(wall.end.x), round(wall.end.y)),
            color,
            max(1, round(wall.thickness_px)),
        )

    return canvas


def draw_windows(
    canvas: np.ndarray, windows: list[Opening], walls: list[Wall], color: tuple[int, int, int] = (255, 0, 0)
) -> np.ndarray:
    """Draw each window over its wall, as a stretch of that wall in 'color'"""

    by_id = {wall.id: wall for wall in walls}

    for window in windows:
        wall = by_id.get(window.wall_id) if window.wall_id else None

        if wall is None:
            continue

        length = math.hypot(wall.end.x - wall.start.x, wall.end.y - wall.start.y) or 1.0
        dx = (wall.end.x - wall.start.x) / length
        dy = (wall.end.y - wall.start.y) / length
        half = window.width_px / 2
        cx, cy = window.position.x, window.position.y

        cv2.line(
            canvas,
            (round(cx - half * dx), round(cy - half * dy)),
            (round(cx + half * dx), round(cy + half * dy)),
            color,
            max(1, round(wall.thickness_px)),
        )

    return canvas


def draw_junctions(canvas: np.ndarray, junctions: list[Junction], free: list[Point], radius: int = 8) -> np.ndarray:
    """Mark where walls meet (filled greed dots) and where they end free (orange rings).

    Draws ont 'canvas' in place and returns it. Free ends are expected at
    doorways; anywhere else, an orange ring is a wall that failed to connect.
    """

    for junction in junctions:
        center = (round(junction.point.x), round(junction.point.y))
        cv2.circle(canvas, center, radius, (0, 160, 0), -1)

    for end in free:
        cv2.circle(canvas, (round(end.x), round(end.y)), radius, (0, 140, 255), max(2, radius // 3))

    return canvas


def draw_rooms(image: np.ndarray, rooms: list[Room], strength: float = 0.45) -> np.ndarray:
    """Tint each room over a grayscale image, and return the result in color."""

    canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    tinted = canvas.copy()

    for index, room in enumerate(rooms):
        outline = np.array([[p.x, p.y] for p in room.polygon], dtype=np.int32)
        cv2.fillPoly(tinted, [outline], ROOM_TINTS[index % len(ROOM_TINTS)])

    return cv2.addWeighted(tinted, strength, canvas, 1 - strength, 0)


def draw_doors(
    canvas: np.ndarray, doors: list[Opening], walls: list[Wall], color: tuple[int, int, int] = (0, 170, 0)
) -> np.ndarray:
    """Draw each doorway as a stretch of its wall line in 'color' (green by default)."""

    by_id = walls_by_id(walls)

    for door in doors:
        wall = door_wall(door, by_id)
        start, end = door_ends(door, wall)
        thickness = max(3, round(wall.thickness_px / 2))
        a, b = (round(start.x), round(start.y)), (round(end.x), round(end.y))
        cv2.line(canvas, a, b, color, thickness)

    return canvas


def _room_point(room: Room) -> tuple[int, int]:
    """Where to mark a room: its stored center, or the average of its corners without one."""

    if room.center is not None:
        return round(room.center.x), round(room.center.y)

    xs = [p.x for p in room.polygon]
    ys = [p.y for p in room.polygon]

    return round(sum(xs) / len(xs)), round(sum(ys) / len(ys))


def draw_room_graph(canvas: np.ndarray, rooms: list[Room], doors: list[Opening], radius: int = 8) -> np.ndarray:
    """Draw the room-to-room graph: a numbered dot in each room, and a line from
    room to room through every doorway that joins two rooms."""

    center = {room.id: _room_point(room) for room in rooms}
    black = (30, 30, 30)

    for door in doors:
        if door.connects is None:
            continue

        middle = (round(door.position.x), round(door.position.y))

        for room_id in door.connects:
            if room_id in center:
                cv2.line(canvas, center[room_id], middle, black, max(1, radius // 3))

        cv2.circle(canvas, middle, max(2, radius // 2), black, -1)

    for index, room in enumerate(rooms):
        cv2.circle(canvas, center[room.id], radius, black, -1)
        at = (center[room.id][0] + radius + 2, center[room.id][1] - radius)
        cv2.putText(canvas, str(index), at, cv2.FONT_HERSHEY_SIMPLEX, radius / 9, black, 2)

    return canvas
