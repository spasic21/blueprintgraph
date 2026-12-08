"""Score the wall detector against hand-labelled plans.

Usage:
    uv run python scripts/evaluate.py                    # every plan in labels/
    uv run python scripts/evaluate.py labels/plan.json   # one or more specific plans
    uv run python scripts/evaluate.py -v                 # also list misses and false positives

For each plan, draws outputs/<plan>/evaluation.png:
    green  = labelled wall that was found
    red    = labelled wall that was missed
    orange = detected wall that matches nothing
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from blueprintgraph.detect.geometry import Segment
from blueprintgraph.detect.walls import detect_walls
from blueprintgraph.evaluation.labels import PlanLabels, load_labels
from blueprintgraph.evaluation.score import (
    MATCH_TOLERANCE_MM,
    LengthScore,
    MatchScore,
    score_wall_lengths,
    score_walls,
    score_windows,
)
from blueprintgraph.models import Opening, Point, Wall
from blueprintgraph.pipeline import detect_plan
from blueprintgraph.preprocess.binarize import binarize
from blueprintgraph.preprocess.clean import clean
from blueprintgraph.preprocess.load import load_grayscale
from blueprintgraph.units import mm_to_px

GREEN = (0, 160, 0)
RED = (0, 0, 230)
ORANGE = (0, 140, 255)


def evaluate_plan(path: Path, verbose: bool, detector: str) -> tuple[MatchScore, LengthScore, MatchScore | None]:
    """Run the pipeline on one labeled plan, score it, and draw the result.

    Returns the wall score, the wall length score, and the window score (None
    when the plan has no window labels).
    """

    labels = load_labels(path)
    unreviewed = sum(1 for w in [*labels.walls, *labels.windows] if (w.note or "").startswith("auto"))

    if unreviewed:
        print(f"WARNING: {path.name}: {unreviewed} labels are still unreviewed drafts")

    gray = load_grayscale(Path(labels.image))
    windows: list[Opening] = []

    if detector == "bands":
        found = detect_plan(gray, labels.dpi)
        detected, windows = found.walls, found.windows
    else:
        binary = binarize(gray, dpi=labels.dpi)
        detected = detect_walls(clean(binary, dpi=labels.dpi), dpi=labels.dpi).walls

    label_segments = [w.segment() for w in labels.walls]
    tolerance = mm_to_px(MATCH_TOLERANCE_MM, labels.dpi)
    score = score_walls(detected, label_segments, max_offset=tolerance)
    lengths = score_wall_lengths(detected, label_segments, max_offset=tolerance)
    window_segments = [w.segment() for w in labels.windows]
    window_score = score_windows(windows, window_segments, max_offset=tolerance) if labels.windows else None

    if verbose:
        print_details(path.stem, labels, detected, score, windows, window_score)

    draw(gray, labels, label_segments, detected, score, window_segments, windows, window_score)

    return score, lengths, window_score


def print_details(
    name: str,
    labels: PlanLabels,
    detected: list[Wall],
    score: MatchScore,
    windows: list[Opening],
    window_score: MatchScore | None,
) -> None:
    print(f"\n{name}")

    for m in score.missed:
        print(f"    Missed [{m}] {labels.walls[m].note or ''}")

    for f in score.false_positives:
        wall = detected[f]

        print(
            f"  false   ({wall.start.x:.0f}, {wall.start.y:.0f}) -> ({wall.end.x:.0f}, {wall.end.y:.0f})"
            f"  thickness {wall.thickness_px:.1f}px",
        )

    if window_score is None:
        return

    for m in window_score.missed:
        print(f"  missed window [{m}] {labels.windows[m].note or ''}")

    for f in window_score.false_positives:
        o = windows[f]
        print(f"  false window at ({o.position.x:.0f}, {o.position.y:.0f})  width {o.width_px:.0f}px")


def draw(
    gray: np.ndarray,
    labels: PlanLabels,
    label_segments: list[Segment],
    detected: list[Wall],
    score: MatchScore,
    window_segments: list[Segment],
    windows: list[Opening],
    window_score: MatchScore | None,
) -> None:
    """Draw found, missed and false walls and windows over the plan image."""

    canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    width = max(2, round(gray.shape[1] / 300))

    def line(a: Point, b: Point, color: tuple[int, int, int], thickness: int) -> None:
        cv2.line(
            canvas,
            (round(a.x), round(a.y)),
            (round(b.x), round(b.y)),
            color,
            thickness,
        )

    missed = set(score.missed)

    for segment, (a, b) in enumerate(label_segments):
        line(a, b, RED if segment in missed else GREEN, width)

    for d in score.false_positives:
        line(detected[d].start, detected[d].end, ORANGE, width)

    if window_score is not None:
        missed_windows = set(window_score.missed)

        for segment, (a, b) in enumerate(window_segments):
            line(a, b, RED if segment in missed_windows else GREEN, 3 * width)

        for f in window_score.false_positives:
            o = windows[f]
            center = (round(o.position.x), round(o.position.y))
            cv2.circle(canvas, center, max(round(o.width_px / 2), 3 * width), ORANGE, width)

    out_dir = Path("outputs") / Path(labels.image).stem
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / "evaluation.png"), canvas)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the wall detector.")
    parser.add_argument(
        "labels",
        nargs="*",
        type=Path,
        help="Label files (default: all)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="List misses and False Positives",
    )
    parser.add_argument("-d", "--detector", choices=["lines", "bands"], default="bands", help="wall detector")

    args = parser.parse_args()
    paths = args.labels or sorted(Path("labels").glob("*.json"))

    if not paths:
        raise SystemExit("No label files found in labels/")

    results = [(path.stem, *evaluate_plan(path, args.verbose, args.detector)) for path in paths]

    prf = f"{'P':>5} {'R':>5} {'F1':>5}"
    print(f"\n{'':24} {'---- counted walls ----':>23}", end="")
    print(f"   {'---- wall length ----':>21}   {'------ windows ------':>21}")
    print(f"{'plan':24} {prf}       {prf}       {prf}")

    for name, s, ls, ws in results:
        windows = f"{ws.precision:5.2f} {ws.recall:5.2f} {ws.f1:5.2f}" if ws else f"{'-':>5} {'-':>5} {'-':>5}"
        print(
            f"{name:24} {s.precision:5.2f} {s.recall:5.2f} {s.f1:5.2f}"
            f"       {ls.precision:5.2f} {ls.recall:5.2f} {ls.f1:5.2f}"
            f"       {windows}"
        )
    mean_f1 = sum(s.f1 for _, s, _, _ in results) / len(results)
    mean_length_f1 = sum(ls.f1 for _, _, ls, _ in results) / len(results)
    window_f1s = [ws.f1 for _, _, _, ws in results if ws]
    mean_window = f"{sum(window_f1s) / len(window_f1s):5.2f}" if window_f1s else f"{'-':>5}"
    print(
        f"{'mean':24} {'':5} {'':5} {mean_f1:5.2f}       {'':5} {'':5} {mean_length_f1:5.2f}       {'':5} {'':5} {mean_window}"
    )


if __name__ == "__main__":
    main()
