import math
from dataclasses import dataclass

from blueprintgraph.geometry import (
    Axes,
    Segment,
    angle_degrees,
    angle_difference,
    direction,
    length,
)
from blueprintgraph.models import Opening, Point, Wall

# How far, on paper, a detection may sit from its label and still match.
MATCH_TOLERANCE_MM = 1.5


@dataclass(frozen=True)
class MatchScore:
    """Result of matching detected walls against labeled walls.

    Indices refer to positions in the detected and labeled lists that were
    passed to score_walls or score_windows.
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


def score_windows(detected: list[Opening], labels: list[Segment], max_offset: float) -> MatchScore:
    """Match detected windows to labelled windows one-to-one and count the results.

    A detected window matches a label when its position lies within `max_offset`
    pixels of the label's centreline, and between the label's two ends (with
    `max_offset` of slack at each end). Pairs are accepted greedily, closest
    centres first, so a window found twice counts once and the copy is a false
    positive. Width is not scored: where a window is matters more for the graph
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
