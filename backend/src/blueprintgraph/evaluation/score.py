import math
from dataclasses import dataclass, field
from uuid import UUID

from blueprintgraph.evaluation.labels import OUTSIDE_NAME, PlanLabels
from blueprintgraph.geometry import (
    Axes,
    Segment,
    angle_degrees,
    angle_difference,
    contains,
    direction,
    length,
)
from blueprintgraph.models import OUTSIDE, Opening, Point, Room, Wall
from blueprintgraph.pipeline import Detection
from blueprintgraph.units import mm_to_px

# How far, on paper, a detection may sit from its label and still match.
MATCH_TOLERANCE_MM = 1.5


@dataclass(frozen=True)
class MatchScore:
    """Result of matching detected walls against labeled walls.

    Indices refer to positions in the detected and labeled lists that were
    passed to score_walls or score_openings.
    """

    matches: list[tuple[int, int]]  # (detected index, label index)
    missed: list[int]  # label indices with no matching detection
    false_positives: list[int]  # detected indices matching no label
    detected_count: int
    label_count: int

    # Fraction of detected walls that are real
    @property
    def precision(self) -> float:
        return len(self.matches) / self.detected_count if self.detected_count else 0.0

    # Fraction of labelled walls that were detected
    @property
    def recall(self) -> float:
        return len(self.matches) / self.label_count if self.label_count else 0.0

    # Harmonic mean of precision and recall
    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall

        return 2 * p * r / (p + r) if p + r else 0.0


@dataclass(frozen=True)
class LengthScore:
    """Wall length found, rather than walls counted.

    A wall detected in several pieces still covers most of its length, so
    fragmentation costs little here; a wall detected twice covers its length
    only once, so duplicates still lower precision
    """

    covered: float  # labeled length that lies under some detected wall, in pixels
    label_length: float
    detected_length: float

    @property
    def precision(self) -> float:
        """Fraction of detected length that lies on real walls."""

        return min(self.covered / self.detected_length, 1.0) if self.detected_length else 0.0

    @property
    def recall(self) -> float:
        """Fraction of real wall length that was detected."""

        return self.covered / self.label_length if self.label_length else 0.0

    @property
    def f1(self) -> float:
        """Harmonic mean of length precision and length recall."""

        p, r = self.precision, self.recall

        return 2 * p * r / (p + r) if p + r else 0.0


def _union_length(intervals: list[tuple[float, float]]) -> float:
    """Total length covered by a set of intervals, counting overlaps once.

    Sweeps the intervals in order of their start and adds only the part of each
    one that extends beyond everything counted so far.
    """

    total = 0.0
    counted_to = -math.inf

    for low, high in sorted(intervals):
        low = max(low, counted_to)

        if high > low:
            total += high - low
            counted_to = high

    return total


def _project_onto_label(
    detected: Segment,
    label: Segment,
    max_angle: float,
    max_offset: float,
) -> tuple[float, float, float, float] | None:
    """Positions of both segments along the label's line, if they are parallel and close.

    Returns (detected_low, detected_high, label_low, label_high) measured along the label,
    or None when the detected wall is not parallel to the label within 'max_angle'
    degrees, or its midpoint lies more than 'max_offset' pixels from the label's line.
    """

    label_angle = angle_degrees(*label)

    if angle_difference(label_angle, angle_degrees(*detected)) > max_angle:
        return None

    axes = Axes.of(*label)
    along, across = axes.along, axes.across

    detected_mid = Point(
        x=(detected[0].x + detected[1].x) / 2,
        y=(detected[0].y + detected[1].y) / 2,
    )

    if abs(across(detected_mid) - across(label[0])) > max_offset:
        return None

    d_low, d_high = sorted((along(detected[0]), along(detected[1])))
    l_low, l_high = sorted((along(label[0]), along(label[1])))

    return d_low, d_high, l_low, l_high


def _match_overlap(
    detected: Segment,
    label: Segment,
    max_angle: float,
    max_offset: float,
    min_overlap: float,
) -> float | None:
    """Overlap length in pixels if the two walls match, otherwise None"""

    projected = _project_onto_label(detected, label, max_angle, max_offset)

    if projected is None:
        return None

    d_low, d_high, l_low, l_high = projected

    overlap = min(d_high, l_high) - max(d_low, l_low)
    shorter = min(length(*detected), length(*label))

    if overlap <= 0 or shorter <= 0 or overlap / shorter < min_overlap:
        return None

    return overlap


def _greedy_match(
    candidates: list[tuple[float, int, int]],
    detected_count: int,
    label_count: int,
    largest_first: bool,
) -> MatchScore:
    """Pair detections with labels one-to-one, best candidate pairs first.

    'candidates' holds (key, detected index, label index) for every pair that
    could match. Pairs are taken in order of key (largest first if
    'largest_first', otherwise smallest first), and a pair is skipped once
    either side is already used. Ties keep their order in 'candidates'.
    """

    ordered = sorted(candidates, key=lambda c: c[0], reverse=largest_first)
    used_detected: set[int] = set()
    used_labels: set[int] = set()
    matches: list[tuple[int, int]] = []

    for _, d, g in ordered:
        if d in used_detected or g in used_labels:
            continue

        used_detected.add(d)
        used_labels.add(g)
        matches.append((d, g))

    return MatchScore(
        matches=sorted(matches),
        missed=[g for g in range(label_count) if g not in used_labels],
        false_positives=[d for d in range(detected_count) if d not in used_detected],
        detected_count=detected_count,
        label_count=label_count,
    )


def score_walls(
    detected: list[Wall],
    labels: list[Segment],
    max_offset: float,
    max_angle: float = 3.0,
    min_overlap: float = 0.5,
) -> MatchScore:
    """Match detected walls to labelled walls one-to-one and count the results.

    A detected wall matches a label when they are parallel within 'max_angle'
    degrees, its midpoint lies within 'max_offset' pixels of the label's line,
    and they overlap by at least 'min_overlap' of the shorter one. Pairs are
    accepted greedily, largest overlap first.
    """

    candidates: list[tuple[float, int, int]] = []

    for d, wall in enumerate(detected):
        segment = (wall.start, wall.end)

        for g, label in enumerate(labels):
            overlap = _match_overlap(segment, label, max_angle, max_offset, min_overlap)

            if overlap is not None:
                candidates.append((overlap, d, g))

    return _greedy_match(candidates, len(detected), len(labels), largest_first=True)  # most overlap first


def score_wall_lengths(
    detected: list[Wall],
    labels: list[Segment],
    max_offset: float,
    max_angle: float = 3.0,
) -> LengthScore:
    """Measure how much labeled wall length the detected walls cover.

    A detected wall covers the stretch of label it lies along, when the two
    are parallel within 'max_angle' degrees and the detected walls's midpoint is
    within 'max_offset' pixels of the label's line
    """

    covered = 0.0

    for label in labels:
        stretches: list[tuple[float, float]] = []

        for wall in detected:
            projected = _project_onto_label(
                (wall.start, wall.end),
                label,
                max_angle,
                max_offset,
            )

            if projected is None:
                continue

            d_low, d_high, l_low, l_high = projected
            low, high = max(d_low, l_low), min(d_high, l_high)

            if high > low:
                stretches.append((low, high))

        covered += _union_length(stretches)

    return LengthScore(
        covered=covered,
        label_length=sum(length(*label) for label in labels),
        detected_length=sum(length(w.start, w.end) for w in detected),
    )


def score_openings(detected: list[Opening], labels: list[Segment], max_offset: float) -> MatchScore:
    """Match detected windows or doors to labelled ones one-to-one and count the results.

    A detection matches a label when its position lies within `max_offset`
    pixels of the label's centreline, and between the label's two ends (with
    `max_offset` of slack at each end). Pairs are accepted greedily, closest
    centres first, so an opening found twice counts once and the copy is a false
    positive. Width is not scored: where an opening is matters more for the graph
    than exactly how wide it was measured.
    """

    candidates: list[tuple[float, int, int]] = []

    for d, window in enumerate(detected):
        p = window.position

        for g, (a, b) in enumerate(labels):
            span = length(a, b)
            dx, dy = direction(a, b)
            along = (p.x - a.x) * dx + (p.y - a.y) * dy
            across = abs((p.x - a.x) * -dy + (p.y - a.y) * dx)

            if across > max_offset or not -max_offset <= along <= span + max_offset:
                continue

            center = Point(x=(a.x + b.x) / 2, y=(a.y + b.y) / 2)
            candidates.append((length(p, center), d, g))

    return _greedy_match(candidates, len(detected), len(labels), largest_first=False)  # closest first


@dataclass(frozen=True)
class RoomScore:
    """Result of placing labelled room points in detected rooms.

    Indices refer to the detected rooms and labelled room points passed to
    score_rooms. Each labelled room lands in exactly one of 'matches',
    'missed' or 'merged'.
    """

    matches: list[tuple[int, int]]  # (detected index, label index): one label point in one room
    missed: list[int]  # labels inside no detected room
    merged: list[tuple[int, list[int]]]  # a detected room holding several labelled rooms
    extra: list[int]  # detected rooms holding no label: a split-off piece, or not a room at all
    detected_count: int
    label_count: int

    @property
    def recall(self) -> float:
        """Fraction of labelled rooms found on their own."""

        return len(self.matches) / self.label_count if self.label_count else 0.0

    @property
    def corrections(self) -> int:
        """Edits to fix the rooms: add each missed room, split each merge, remove each extra."""

        return len(self.missed) + sum(len(labels) - 1 for _, labels in self.merged) + len(self.extra)


def score_rooms(detected: list[Room], labels: list[Point]) -> RoomScore:
    """Find which detected room each labelled room point lies in.

    A detected room holding exactly one label point has found that room. One
    holding several has merged them (usually a wall that leaks). A label point
    in no detected room was missed. A detected room holding no point is extra:
    either a piece of a room that was split in two, or not a room at all; one
    point per room cannot tell those apart.
    """

    inside: dict[int, list[int]] = {d: [] for d in range(len(detected))}
    missed: list[int] = []

    for g, point in enumerate(labels):
        holders = [d for d, room in enumerate(detected) if contains(room.polygon, point)]

        if holders:
            inside[holders[0]].append(g)  # rooms do not overlap; take the first if they touch
        else:
            missed.append(g)

    return RoomScore(
        matches=[(d, gs[0]) for d, gs in inside.items() if len(gs) == 1],
        missed=missed,
        merged=[(d, gs) for d, gs in inside.items() if len(gs) > 1],
        extra=[d for d, gs in inside.items() if not gs],
        detected_count=len(detected),
        label_count=len(labels),
    )


@dataclass(frozen=True)
class LinkScore:
    """Whether each correctly found doorway joins the right two rooms."""

    checked: int  # found doorways whose label names its rooms
    wrong: list[int] = field(default_factory=list)  # label indices of doorways joining the wrong rooms

    @property
    def correct(self) -> int:
        return self.checked - len(self.wrong)


def score_links(
    detected_doors: list[Opening],
    door_connections: list[tuple[str, str] | None],
    door_score: MatchScore,
    detected_rooms: list[Room],
    room_names: list[str],
    room_score: RoomScore,
    outside_name: str,
) -> LinkScore:
    """Check the rooms each correctly found doorway joins against its label.

    Only doorways matched in 'door_score' are checked, so a missed or false
    doorway is not counted twice. A detected room counts as a labelled room only
    when 'room_score' matched the two one-to-one; a doorway into a merged,
    extra or unlinked room is wrong. Labels without connections are skipped.
    """

    name_of: dict[UUID, str] = {detected_rooms[d].id: room_names[g] for d, g in room_score.matches}
    name_of[OUTSIDE] = outside_name
    checked = 0
    wrong: list[int] = []

    for d, g in door_score.matches:
        truth = door_connections[g]

        if truth is None:
            continue

        checked += 1
        sides = detected_doors[d].connects

        if sides is None or {name_of.get(side) for side in sides} != set(truth):
            wrong.append(g)

    return LinkScore(checked=checked, wrong=sorted(wrong))


@dataclass(frozen=True)
class Corrections:
    """Roughly how many edits a user would make to turn the detection into the truth.

    Each false wall, window or door is one deletion and each missed one is one
    addition; rooms and links count as in RoomScore and LinkScore. A plan with
    no door or room labels counts only walls and windows.
    """

    walls: int
    windows: int
    doors: int
    rooms: int
    links: int

    @property
    def total(self) -> int:
        return self.walls + self.windows + self.doors + self.rooms + self.links


def count_corrections(
    walls: MatchScore,
    windows: MatchScore | None,
    doors: MatchScore | None,
    rooms: RoomScore | None,
    links: LinkScore | None,
) -> Corrections:
    """Add up the edits each score implies. Scores that were not taken count as 0."""

    def fixes(score: MatchScore | None) -> int:
        return len(score.missed) + len(score.false_positives) if score else 0

    return Corrections(
        walls=fixes(walls),
        windows=fixes(windows),
        doors=fixes(doors),
        rooms=rooms.corrections if rooms else 0,
        links=len(links.wrong) if links else 0,
    )


@dataclass(frozen=True)
class PlanScore:
    """Every score for one plan. Scores whose labels the plan lacks are None."""

    walls: MatchScore
    lengths: LengthScore
    windows: MatchScore | None
    doors: MatchScore | None
    rooms: RoomScore | None
    links: LinkScore | None
    corrections: Corrections


def score_plan(labels: PlanLabels, found: Detection) -> PlanScore:
    """Score a detection against a plan's labels: every kind of label the plan has."""

    tolerance = mm_to_px(MATCH_TOLERANCE_MM, labels.dpi)
    wall_segments = [w.segment() for w in labels.walls]
    walls = score_walls(found.walls, wall_segments, max_offset=tolerance)
    lengths = score_wall_lengths(found.walls, wall_segments, max_offset=tolerance)

    windows = doors = rooms = links = None

    if labels.windows:
        windows = score_openings(found.windows, [w.segment() for w in labels.windows], max_offset=tolerance)

    if labels.doors:
        doors = score_openings(found.doors, [d.segment() for d in labels.doors], max_offset=tolerance)

    if labels.rooms:
        rooms = score_rooms(found.rooms, [r.point() for r in labels.rooms])

    if doors is not None and rooms is not None:
        links = score_links(
            found.doors,
            [d.connects for d in labels.doors],
            doors,
            found.rooms,
            [r.name for r in labels.rooms],
            rooms,
            OUTSIDE_NAME,
        )

    corrections = count_corrections(walls, windows, doors, rooms, links)

    return PlanScore(walls, lengths, windows, doors, rooms, links, corrections)
