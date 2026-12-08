"""Find rooms, and work out which rooms each doorway joins.

Walls and doorways are drawn as solid barriers on a blank image; whatever
floor is left over falls into separate patches. A patch that cannot reach the
edge of the image is enclosed: a room. A doorway then joins the two patches on
either side of it, which gives the room-to-room graph.
"""

import math
from uuid import UUID

import cv2
import numpy as np

from blueprintgraph.models import Opening, Point, Room, Wall
from blueprintgraph.units import mm2_to_px, mm_to_px

# Stands for "outside the building" in Opening.connects, for doors that lead out.
OUTSIDE = UUID(int=0)


def door_wall(door: Opening, walls: list[Wall]) -> Wall:
    """The wall a doorway was found from, which gives the doorway its direction."""

    for wall in walls:
        if wall.id == door.wall_id:
            return wall

    raise ValueError(f"doorway {door.id} does not belong to any of the walls given")


def door_ends(door: Opening, walls: list[Wall]) -> tuple[Point, Point]:
    """The two ends of a doorway: 'width_px' long, centered on its position, along its wall."""

    wall = door_wall(door, walls)
    span = math.hypot(wall.end.x - wall.start.x, wall.end.y - wall.start.y)
    ux, uy = (wall.end.x - wall.start.x) / span, (wall.end.y - wall.start.y) / span
    half = door.width_px / 2

    return (
        Point(x=door.position.x - half * ux, y=door.position.y - half * uy),
        Point(x=door.position.x + half * ux, y=door.position.y + half * uy),
    )


def _thickness(wall: Wall) -> int:
    return max(3, round(wall.thickness_px))


def floor_patches(walls: list[Wall], doors: list[Opening], shape: tuple[int, int]) -> tuple[np.ndarray, set[int]]:
    """Label every patch of floor that walls and doorways separate.

    Returns (labels, outside): 'labels' gives each pixel its patch number (0
    for walls and doorways), and 'outside' holds the numbers of patches that
    touch the edge of the image, which are not enclosed.
    """

    barrier = np.zeros(shape, dtype=np.uint8)

    for wall in walls:
        a = (round(wall.start.x), round(wall.start.y))
        b = (round(wall.end.x), round(wall.end.y))
        cv2.line(barrier, a, b, 255, _thickness(wall))

    for door in doors:
        start, end = door_ends(door, walls)
        a, b = (round(start.x), round(start.y)), (round(end.x), round(end.y))
        cv2.line(barrier, a, b, 255, _thickness(door_wall(door, walls)))

    floor = (barrier == 0).astype(np.uint8)
    _, labels = cv2.connectedComponents(floor, connectivity=4)
    edge = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])

    return labels, set(np.unique(edge).tolist()) - {0}


def find_rooms(
    walls: list[Wall],
    doors: list[Opening],
    shape: tuple[int, int],
    dpi: float,
    min_area_mm2: float = 30.0,
    simplify_mm: float = 0.5,
) -> tuple[list[Room], list[Opening]]:
    """Find the rooms that walls and doorways enclose, and link each doorway to its rooms.

    A room is a patch of floor that does not reach the edge of the image and
    covers at least `min_area_mm2` on paper (smaller patches are slivers
    between lines, not rooms). Its polygon follows the clear floor, inside the
    wall faces, simplified to within `simplify_mm`.

    If the outer walls have a break that no doorway closes, the floor inside
    leaks out to the edge and those rooms are not found.

    Returns the rooms, and the doorways with `connects` set to the two rooms
    they join. A doorway with a room on one side and open ground on the other
    leads out of the building: that side is OUTSIDE. A doorway that does not
    have a room on at least one side is returned unchanged.
    """

    labels, outside = floor_patches(walls, doors, shape)
    min_area = mm2_to_px(min_area_mm2, dpi)
    epsilon = max(1.0, mm_to_px(simplify_mm, dpi))
    rooms: list[Room] = []
    room_of: dict[int, UUID] = {}

    for patch in range(1, int(labels.max()) + 1):
        if patch in outside:
            continue

        mask = (labels == patch).astype(np.uint8)
        area = int(mask.sum())

        if area < min_area:
            continue

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        outline = cv2.approxPolyDP(max(contours, key=cv2.contourArea), epsilon, True)

        if len(outline) < 3:
            continue

        # The point furthest from any wall: always inside the room, even an L-shaped one.
        depth = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
        cy, cx = np.unravel_index(int(depth.argmax()), depth.shape)

        room = Room(
            polygon=[Point(x=float(x), y=float(y)) for x, y in outline.reshape(-1, 2)], center=Point(x=float(cx), y=float(cy))
        )

        rooms.append(room)
        room_of[patch] = room.id

    return rooms, [_link(door, walls, labels, room_of, outside) for door in doors]


def _link(
    door: Opening, walls: list[Wall], labels: np.ndarray, room_of: dict[int, UUID], outside: set[int], max_reach: float = 3.0
) -> Opening:
    """Set 'connects' on a doorway from what lies on its two sides.

    Walks out from the doorway's middle, square to its wall, until it reaches
    a room or open ground, for at most `max_reach` wall thicknesses. Barriers
    and slivers too small to be rooms are stepped over, so a doorway drawn as
    two close lines still finds the rooms beyond them.
    """

    wall = door_wall(door, walls)
    span = math.hypot(wall.end.x - wall.start.x, wall.end.y - wall.start.y)
    nx, ny = -(wall.end.y - wall.start.y) / span, (wall.end.x - wall.start.x) / span
    height, width = labels.shape
    sides: list[UUID | None] = []

    for sign in (-1.0, 1.0):
        found: UUID | None = None

        for step in range(1, round(max_reach * _thickness(wall)) + 1):
            x = round(door.position.x + sign * step * nx)
            y = round(door.position.y + sign * step * ny)

            if not (0 <= x < width and 0 <= y < height):
                found = OUTSIDE
                break

            patch = int(labels[y, x])

            if patch in room_of:
                found = room_of[patch]
                break

            if patch in outside:
                found = OUTSIDE
                break

        sides.append(found)

    if sides[0] is None or sides[1] is None or sides[0] == sides[1] == OUTSIDE:
        return door

    return door.model_copy(update={"connects": (sides[0], sides[1])})


def room_graph(doors: list[Opening]) -> dict[UUID, set[UUID]]:
    """Which rooms can be reached directly from which, through one doorway.

    Keys and values are room ids; OUTSIDE appears as a room for doors that
    lead out of the building.
    """

    graph: dict[UUID, set[UUID]] = {}

    for door in doors:
        if door.connects is None or door.connects[0] == door.connects[1]:
            continue

        a, b = door.connects
        graph.setdefault(a, set()).add(b)
        graph.setdefault(b, set()).add(a)

    return graph


def reachable(graph: dict[UUID, set[UUID]], start: UUID) -> set[UUID]:
    """Every room that can be reached from 'start' through any number of doorways.

    Includes 'start' itself. Routes do not pass through OUTSIDE: leaving the
    building by one door and coming back in by another does not count.
    """

    seen = {start}
    queue = [start]

    while queue:
        for neighbor in graph.get(queue.pop(), set()):
            if neighbor not in seen and neighbor != OUTSIDE:
                seen.add(neighbor)
                queue.append(neighbor)

    return seen
