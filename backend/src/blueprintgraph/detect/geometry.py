import math

from blueprintgraph.models import Point, Wall

Segment = tuple[Point, Point]


def angle_degrees(start: Point, end: Point) -> float:
    """Orientation of a segment, noramalized to [0, 180) degrees."""

    dx = end.x - start.x
    dy = end.y - start.y
    angle = math.degrees(math.atan2(dy, dx)) % 180

    return 0.0 if angle >= 180 else angle


def length(start: Point, end: Point) -> float:
    """Euclidean length of a segment."""

    return math.hypot(end.x - start.x, end.y - start.y)


def angle_difference(a: float, b: float) -> float:
    """Smallest angle between two orientations in [0, 180), result in [0, 90]."""

    diff = abs(a - b) % 180

    return min(diff, 180 - diff)


def perpendicular_offset(start: Point, end: Point) -> float:
    """Signed distance from the origin to the segment's infinite line."""

    theta = math.radians(angle_degrees(start, end))
    mid_x = (start.x + end.x) / 2
    mid_y = (start.y + end.y) / 2

    return -mid_x * math.sin(theta) + mid_y * math.cos(theta)


def _project(p: Point, ux: float, uy: float) -> float:
    """Coordinate of `p` along the unit vector (ux, uy): the dot product."""

    return p.x * ux + p.y * uy


def _same_line(
    angle_a: float,
    offset_a: float,
    angle_b: float,
    offset_b: float,
    angle_tolerance: float,
    offset_tolerance: float,
) -> bool:
    """Whether two lines, given as (angle, offset), are the same line within tolerance."""

    if angle_difference(angle_a, angle_b) > angle_tolerance:
        return False

    # Lines near 0 and near 180 degrees are nearly parallel, but their normals
    # point in opposite directions, so their offsets have opposite signs.
    if abs(angle_a - angle_b) > 90:
        offset_b = -offset_b

    return abs(offset_a - offset_b) <= offset_tolerance


def group_collinear(
    segments: list[Segment],
    angle_tolerance: float = 2.0,
    offset_tolerance: float = 1.5,
) -> list[list[Segment]]:
    """Group segments that lie on the same infinite line.
    Each group is anchored by its longest segment, since long segments give the
    most reliable angle and offset. Segments are visited longest first, and each
    joins the first group whose anchor it matches, or starts a new group.
    """

    ordered = sorted(segments, key=lambda s: length(*s), reverse=True)

    anchors: list[tuple[float, float]] = []
    groups: list[list[Segment]] = []

    for segment in ordered:
        angle = angle_degrees(*segment)
        offset = perpendicular_offset(*segment)

        for (anchor_angle, anchor_offset), group in zip(anchors, groups, strict=True):
            if _same_line(
                anchor_angle,
                anchor_offset,
                angle,
                offset,
                angle_tolerance,
                offset_tolerance,
            ):
                group.append(segment)
                break
        else:
            anchors.append((angle, offset))
            groups.append([segment])

    return groups


def merge_collinear(group: list[Segment], max_gap: float) -> list[Segment]:
    """Merge a group of collinear segments into as few segments as possible"""

    if not group:
        return []

    anchor = max(group, key=lambda s: length(*s))
    theta = math.radians(angle_degrees(*anchor))
    dx, dy = math.cos(theta), math.sin(theta)
    nx, ny = -dy, dx  # across the line

    intervals: list[tuple[float, float]] = []
    weighted_s = 0.0
    total_length = 0.0

    for start, end in group:
        t1 = start.x * dx + start.y * dy
        t2 = end.x * dx + end.y * dy
        intervals.append((min(t1, t2), max(t1, t2)))

        mid_s = ((start.x + end.x) * nx + (start.y + end.y) * ny) / 2
        seg_length = length(start, end)
        weighted_s += mid_s * seg_length
        total_length += seg_length

    s = weighted_s / total_length if total_length else 0.0

    intervals.sort()
    merged: list[tuple[float, float]] = [intervals[0]]

    for low, high in intervals[1:]:
        last_low, last_high = merged[-1]

        if low - last_high <= max_gap:
            merged[-1] = (last_low, max(last_high, high))
        else:
            merged.append((low, high))

    def to_point(t: float) -> Point:
        return Point(x=t * dx + s * nx, y=t * dy + s * ny)

    return [(to_point(low), to_point(high)) for low, high in merged]


def pair_walls(
    segments: list[Segment],
    min_thickness: float,
    max_thickness: float,
    angle_tolerance: float = 2.0,
    min_overlap: float = 0.5,
) -> list[Wall]:
    """Pair parallel segments into walls, one segment per wall face."""

    candidates: list[tuple[float, int, int, Wall]] = []

    for i, face_a in enumerate(segments):
        angle_a = angle_degrees(*face_a)
        theta = math.radians(angle_a)
        dx, dy = math.cos(theta), math.sin(theta)
        nx, ny = -dy, dx

        a_low, a_high = sorted(
            (_project(face_a[0], dx, dy), _project(face_a[1], dx, dy)),
        )
        s_a = (_project(face_a[0], nx, ny) + _project(face_a[1], nx, ny)) / 2

        for j in range(i + 1, len(segments)):
            face_b = segments[j]

            if angle_difference(angle_a, angle_degrees(*face_b)) > angle_tolerance:
                continue

            s_b = (_project(face_b[0], nx, ny) + _project(face_b[1], nx, ny)) / 2
            thickness = abs(s_b - s_a)

            if not min_thickness <= thickness <= max_thickness:
                continue

            b_low, b_high = sorted(
                (_project(face_b[0], dx, dy), _project(face_b[1], dx, dy)),
            )
            low, high = max(a_low, b_low), min(a_high, b_high)
            overlap = high - low
            shorter = min(a_high - a_low, b_high - b_low)

            if overlap <= 0 or shorter <= 0 or overlap / shorter < min_overlap:
                continue

            s_mid = (s_a + s_b) / 2
            wall = Wall(
                start=Point(x=low * dx + s_mid * nx, y=low * dy + s_mid * ny),
                end=Point(x=high * dx + s_mid * nx, y=high * dy + s_mid * ny),
                thickness_px=thickness,
                confidence=min(overlap / shorter, 1.0),
            )

            candidates.append((overlap, i, j, wall))

    candidates.sort(key=lambda c: c[0], reverse=True)
    used: set[int] = set()
    walls: list[Wall] = []

    for _, i, j, wall in candidates:
        if i in used or j in used:
            continue

        used.update((i, j))
        walls.append(wall)

    return walls


# Remove walls that duplicate a longer wall nearby (non-maximum suppression)
def suppress_overlapping(
    walls: list[Wall],
    max_distance: float,
    angle_tolerance: float = 2.0,
    min_overlap: float = 0.5,
) -> list[Wall]:
    kept: list[Wall] = []

    for wall in sorted(walls, key=lambda w: length(w.start, w.end), reverse=True):
        angle = angle_degrees(wall.start, wall.end)
        theta = math.radians(angle)
        dx, dy = math.cos(theta), math.sin(theta)
        nx, ny = -dy, dx

        low, high = sorted((_project(wall.start, dx, dy), _project(wall.end, dx, dy)))
        s = (_project(wall.start, nx, ny) + _project(wall.end, nx, ny)) / 2

        duplicate = False

        for other in kept:
            if angle_difference(angle, angle_degrees(other.start, other.end)) > angle_tolerance:
                continue

            s_other = (_project(other.start, nx, ny) + _project(other.end, nx, ny)) / 2

            if abs(s_other - s) > max_distance:
                continue

            o_low, o_high = sorted(
                (_project(other.start, dx, dy), _project(other.end, dx, dy)),
            )
            overlap = min(high, o_high) - max(low, o_low)
            shorter = min(high - low, o_high - o_low)

            if shorter > 0 and overlap / shorter >= min_overlap:
                duplicate = True
                break

        if not duplicate:
            kept.append(wall)

    return kept
