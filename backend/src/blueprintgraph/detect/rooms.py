"""Find rooms, and work out which rooms each doorway joins.

Walls and doorways are drawn as solid barriers on a blank image; whatever
floor is left over falls into separate patches. A patch that cannot reach the
edge of the image is enclosed: a room. A doorway then joins the two patches on
either side of it, which gives the room-to-room graph.
"""

from uuid import UUID

import cv2
import numpy as np

from blueprintgraph.geometry import direction, opening_ends
from blueprintgraph.models import OUTSIDE, Opening, Point, Room, Wall, opening_wall, walls_by_id
from blueprintgraph.settings import RoomSettings
from blueprintgraph.units import mm2_to_px, mm_to_px


def _thickness(wall: Wall) -> int:
    return max(3, round(wall.thickness_px))


def floor_patches(
    walls: list[Wall], doors: list[Opening], shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, set[int]]:
    """Label every patch of floor that walls and doorways separate.

    Returns (labels, stats, outside): 'labels' gives each pixel its patch
    number (0 for walls and doorways), 'stats' holds each patch's bounding box
    and area as cv2.connectedComponentsWithStats gives them (row = patch
    number; columns x, y, width, height, area), and 'outside' holds the numbers
    of patches that touch the edge of the image, which are not enclosed.
    """

    barrier = np.zeros(shape, dtype=np.uint8)
    by_id = walls_by_id(walls)

    for wall in walls:
        a = (round(wall.start.x), round(wall.start.y))
        b = (round(wall.end.x), round(wall.end.y))
        cv2.line(barrier, a, b, 255, _thickness(wall))

    for door in doors:
        wall = opening_wall(door, by_id)
        start, end = opening_ends(door, wall)
        a, b = (round(start.x), round(start.y)), (round(end.x), round(end.y))
        cv2.line(barrier, a, b, 255, _thickness(wall))

    floor = (barrier == 0).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(floor, connectivity=4)
    edge = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])

    return labels, stats, set(np.unique(edge).tolist()) - {0}


def find_rooms(
    walls: list[Wall],
    doors: list[Opening],
    shape: tuple[int, int],
    dpi: float,
    settings: RoomSettings = RoomSettings(),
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

    labels, stats, outside = floor_patches(walls, doors, shape)
    min_area = mm2_to_px(settings.min_area_mm2, dpi)
    epsilon = max(1.0, mm_to_px(settings.simplify_mm, dpi))
    rooms: list[Room] = []
    room_of: dict[int, UUID] = {}

    for patch in range(1, len(stats)):
        x, y, width, height, area = (int(v) for v in stats[patch])

        if patch in outside or area < min_area:
            continue

        # Work on the patch's bounding box only, not the whole image. The box is
        # grown by a one-pixel border of non-floor, so contours and distances
        # come out exactly as they would on the full image.
        mask = np.zeros((height + 2, width + 2), dtype=np.uint8)
        mask[1:-1, 1:-1] = labels[y : y + height, x : x + width] == patch
        left, top = x - 1, y - 1

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=(left, top))
        outline = cv2.approxPolyDP(max(contours, key=cv2.contourArea), epsilon, True)

        if len(outline) < 3:
            continue

        # The point furthest from any wall: always inside the room, even an L-shaped one.
        depth = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
        cy, cx = np.unravel_index(int(depth.argmax()), depth.shape)

        room = Room(
            polygon=[Point(x=float(px), y=float(py)) for px, py in outline.reshape(-1, 2)],
            center=Point(x=float(cx + left), y=float(cy + top)),
        )

        rooms.append(room)
        room_of[patch] = room.id

    by_id = walls_by_id(walls)

    return rooms, [_link(door, opening_wall(door, by_id), labels, room_of, outside, settings.link_reach) for door in doors]


def _link(
    door: Opening, wall: Wall, labels: np.ndarray, room_of: dict[int, UUID], outside: set[int], max_reach: float
) -> Opening:
    """Set 'connects' on a doorway from what lies on its two sides.

    Walks out from the doorway's middle, square to 'wall' (the wall it was
    found from), until it reaches a room or open ground, for at most
    `max_reach` wall thicknesses. Barriers and slivers too small to be rooms
    are stepped over, so a doorway drawn as two close lines still finds the
    rooms beyond them.
    """

    ux, uy = direction(wall.start, wall.end)
    nx, ny = -uy, ux  # square to the wall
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
