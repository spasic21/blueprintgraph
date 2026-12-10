"""Score the pipeline against hand-labelled plans.

Usage:
    uv run python scripts/evaluate.py                    # every plan in labels/
    uv run python scripts/evaluate.py labels/plan.json   # one or more specific plans
    uv run python scripts/evaluate.py -v                 # also list every mistake

Prints two tables: walls and windows, then doors, rooms, door links and the
corrections a user would need to make. Doors, rooms and links are scored only
for plans whose label file has them.

For each plan, draws outputs/<plan>/evaluation.png:
    green   = labelled wall, window, door or room that was found
    red     = labelled one that was missed
    orange  = detection that matches nothing (walls, windows, doors, extra rooms)
    magenta = found door joining the wrong rooms, or rooms merged into one
Windows are drawn thicker than walls, doors thicker still; rooms are dots.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from blueprintgraph.evaluation.labels import OUTSIDE_NAME, PlanLabels, load_labels
from blueprintgraph.evaluation.score import LengthScore, MatchScore, PlanScore, score_plan
from blueprintgraph.models import OUTSIDE, Point
from blueprintgraph.pipeline import Detection, detect_plan
from blueprintgraph.preprocess.load import load_grayscale

GREEN = (0, 160, 0)
RED = (0, 0, 230)
ORANGE = (0, 140, 255)
MAGENTA = (200, 0, 200)


def evaluate_plan(path: Path, verbose: bool) -> PlanScore:
    """Run the pipeline on one labelled plan, score it, and draw the result."""

    labels = load_labels(path)
    unreviewed = sum(
        1 for item in [*labels.walls, *labels.windows, *labels.doors, *labels.rooms] if (item.note or "").startswith("auto")
    )

    if unreviewed:
        print(f"WARNING: {path.name}: {unreviewed} labels are still unreviewed drafts")

    gray = load_grayscale(Path(labels.image))
    found = detect_plan(gray, labels.dpi)
    score = score_plan(labels, found)

    if verbose:
        print_details(path.stem, labels, found, score)

    draw(gray, labels, found, score)

    return score


def print_details(name: str, labels: PlanLabels, found: Detection, score: PlanScore) -> None:
    print(f"\n{name}")

    for m in score.walls.missed:
        print(f"  missed wall [{m}] {labels.walls[m].note or ''}")

    for f in score.walls.false_positives:
        w = found.walls[f]
        print(
            f"  false wall   ({w.start.x:.0f}, {w.start.y:.0f}) -> ({w.end.x:.0f}, {w.end.y:.0f})"
            f"  thickness {w.thickness_px:.1f}px"
        )

    for kind, opening_score, items, detected in (
        ("window", score.windows, labels.windows, found.windows),
        ("door", score.doors, labels.doors, found.doors),
    ):
        if opening_score is None:
            continue

        for m in opening_score.missed:
            print(f"  missed {kind} [{m}] {items[m].note or ''}")

        for f in opening_score.false_positives:
            o = detected[f]
            print(f"  false {kind} at ({o.position.x:.0f}, {o.position.y:.0f})  width {o.width_px:.0f}px")

    if score.rooms is not None:
        for m in score.rooms.missed:
            print(f"  missed room '{labels.rooms[m].name}'")

        for _, merged in score.rooms.merged:
            print(f"  merged rooms: {', '.join(labels.rooms[g].name for g in merged)}")

        for d in score.rooms.extra:
            center = found.rooms[d].center
            where = f"({center.x:.0f}, {center.y:.0f})" if center else ""
            print(f"  extra room at {where}")

    if score.links is not None and score.rooms is not None:
        name_of = {found.rooms[d].id: labels.rooms[g].name for d, g in score.rooms.matches}
        name_of[OUTSIDE] = OUTSIDE_NAME
        detected_of = {g: d for d, g in score.doors.matches} if score.doors else {}

        for g in score.links.wrong:
            sides = found.doors[detected_of[g]].connects
            got = " / ".join(name_of.get(side, "?") for side in sides) if sides else "nothing"
            truth = " / ".join(labels.doors[g].connects or ())
            print(f"  wrong link: door [{g}] should join {truth}, joins {got}")


def draw(gray: np.ndarray, labels: PlanLabels, found: Detection, score: PlanScore) -> None:
    """Draw found, missed and false detections over the plan image."""

    canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    width = max(2, round(gray.shape[1] / 300))

    def line(a: Point, b: Point, color: tuple[int, int, int], thickness: int) -> None:
        cv2.line(canvas, (round(a.x), round(a.y)), (round(b.x), round(b.y)), color, thickness)

    def ring(p: Point, radius: float, color: tuple[int, int, int]) -> None:
        cv2.circle(canvas, (round(p.x), round(p.y)), max(round(radius), 3 * width), color, width)

    missed = set(score.walls.missed)

    for i, label in enumerate(labels.walls):
        line(*label.segment(), RED if i in missed else GREEN, width)

    for f in score.walls.false_positives:
        line(found.walls[f].start, found.walls[f].end, ORANGE, width)

    wrong_links = set(score.links.wrong) if score.links else set()

    for opening_score, items, detected, thickness in (
        (score.windows, labels.windows, found.windows, 3 * width),
        (score.doors, labels.doors, found.doors, 5 * width),
    ):
        if opening_score is None:
            continue

        missed_openings = set(opening_score.missed)

        for i, label in enumerate(items):
            is_door = detected is found.doors
            color = RED if i in missed_openings else MAGENTA if is_door and i in wrong_links else GREEN
            line(*label.segment(), color, thickness)

        for f in opening_score.false_positives:
            ring(detected[f].position, detected[f].width_px / 2, ORANGE)

    if score.rooms is not None:
        merged = {g for _, gs in score.rooms.merged for g in gs}
        missed_rooms = set(score.rooms.missed)

        for d in score.rooms.extra:
            outline = np.array([[p.x, p.y] for p in found.rooms[d].polygon], dtype=np.int32)
            cv2.polylines(canvas, [outline], True, ORANGE, width)

        for i, room in enumerate(labels.rooms):
            color = RED if i in missed_rooms else MAGENTA if i in merged else GREEN
            p = (round(room.at[0]), round(room.at[1]))
            cv2.circle(canvas, p, 4 * width, color, -1)
            cv2.putText(canvas, room.name, (p[0] + 5 * width, p[1]), cv2.FONT_HERSHEY_SIMPLEX, width / 3, color, width)

    out_dir = Path("outputs") / Path(labels.image).stem
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / "evaluation.png"), canvas)


def _prf(score: MatchScore | LengthScore | None) -> str:
    if score is None:
        return f"{'-':>5} {'-':>5} {'-':>5}"

    return f"{score.precision:5.2f} {score.recall:5.2f} {score.f1:5.2f}"


def _mean(values: list[float]) -> str:
    return f"{sum(values) / len(values):5.2f}" if values else f"{'-':>5}"


def print_tables(results: list[tuple[str, PlanScore]]) -> None:
    prf = f"{'P':>5} {'R':>5} {'F1':>5}"
    gap = " " * 7

    print(f"\n{'':24} {'---- counted walls ----':>23}   {'---- wall length ----':>21}   {'------ windows ------':>21}")
    print(f"{'plan':24} {prf}{gap}{prf}{gap}{prf}")

    for name, s in results:
        print(f"{name:24} {_prf(s.walls)}{gap}{_prf(s.lengths)}{gap}{_prf(s.windows)}")

    wall_f1 = _mean([s.walls.f1 for _, s in results])
    length_f1 = _mean([s.lengths.f1 for _, s in results])
    window_f1 = _mean([s.windows.f1 for _, s in results if s.windows])
    blank = f"{'':5} {'':5}"
    print(f"{'mean':24} {blank} {wall_f1}{gap}{blank} {length_f1}{gap}{blank} {window_f1}")

    print(f"\n{'':24} {'------- doors -------':>21}   {'-------- rooms --------':>23}   {'links':>7}   {'corrections':>11}")
    print(f"{'plan':24} {prf}   {'found':>7} {'merged':>7} {'extra':>7}   {'right':>7}   {'total':>11}")

    for name, s in results:
        if s.rooms:
            merged = sum(len(g) for _, g in s.rooms.merged)
            rooms = f"{len(s.rooms.matches):>3}/{s.rooms.label_count:<3} {merged:>7} {len(s.rooms.extra):>7}"
        else:
            rooms = f"{'-':>7} {'-':>7} {'-':>7}"

        links = f"{s.links.correct:>3}/{s.links.checked:<3}" if s.links else f"{'-':>7}"
        c = s.corrections
        breakdown = f"walls {c.walls}, windows {c.windows}, doors {c.doors}, rooms {c.rooms}, links {c.links}"
        print(f"{name:24} {_prf(s.doors)}   {rooms}   {links}   {c.total:>11}   ({breakdown})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the pipeline against hand-labelled plans.")
    parser.add_argument("labels", nargs="*", type=Path, help="Label files (default: all)")
    parser.add_argument("-v", "--verbose", action="store_true", help="List every miss and false detection")

    args = parser.parse_args()
    paths = args.labels or sorted(Path("labels").glob("*.json"))

    if not paths:
        raise SystemExit("No label files found in labels/")

    print_tables([(path.stem, evaluate_plan(path, args.verbose)) for path in paths])


if __name__ == "__main__":
    main()
