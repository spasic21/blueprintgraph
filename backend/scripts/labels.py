"""Create and check ground-truth label files

Usage:
    uv run python scripts/labels.py draft data/plan.png 48
        Run the pipline and write its walls to labels/plan.json as a starting point.
        Correct the file by hand: delete wrong walls, add missing walls ones.

    uv run python scripts/labels.py show labels/plan.json
        Draw the labeled walls over the image, numbered, to outputs/<plan>/labels.png
"""

import argparse
from pathlib import Path

import cv2

from blueprintgraph.debug.overlay import draw_segments
from blueprintgraph.detect.walls import detect_walls
from blueprintgraph.evaluation.labels import (
    PlanLabels,
    WallLabel,
    load_labels,
    save_labels,
)
from blueprintgraph.preprocess.binarize import binarize
from blueprintgraph.preprocess.clean import clean
from blueprintgraph.preprocess.load import load_grayscale


def draft(image_path: Path, dpi: float) -> None:
    out = Path("labels") / f"{image_path.stem}.json"

    if out.exists():
        raise SystemExit(
            f"{out} already exists; refusing to overwrite hand-made labels",
        )

    gray = load_grayscale(image_path)
    result = detect_walls(clean(binarize(gray), dpi=dpi), dpi=dpi)

    walls = [
        WallLabel(
            start=(round(w.start.x), round(w.start.y)),
            end=(round(w.end.x), round(w.end.y)),
            note="auto",
        )
        for w in result.walls
    ]

    out.parent.mkdir(exist_ok=True)
    save_labels(PlanLabels(image=image_path.as_posix(), dpi=dpi, walls=walls), out)

    print(f"Wrote {len(walls)} draft walls to {out}")


def show(labels_path: Path) -> None:
    labels = load_labels(labels_path)
    gray = load_grayscale(Path(labels.image))
    canvas = draw_segments(gray, [w.segment() for w in labels.walls], color=(0, 160, 0))

    for i, wall in enumerate(labels.walls):
        x = round((wall.start[0] + wall.end[0]) / 2)
        y = round((wall.start[1] + wall.end[1]) / 2)
        cv2.putText(
            canvas,
            str(i),
            (x + 3, y - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 0, 0),
            1,
        )

    out_dir = Path("outputs") / Path(labels.image).stem
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "labels.png"
    cv2.imwrite(str(out), canvas)

    print(f"{len(labels.walls)} labeled walls drawn to {out}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)

    draft_cmd = commands.add_parser(
        "draft",
        help="Write pipeline output as draft labels",
    )
    draft_cmd.add_argument("image", type=Path)
    draft_cmd.add_argument("dpi", type=float)

    show_cmd = commands.add_parser("show", help="Draw a label file over its image")
    show_cmd.add_argument("labels", type=Path)

    args = parser.parse_args()

    if args.command == "draft":
        draft(args.image, args.dpi)
    else:
        show(args.labels)


if __name__ == "__main__":
    main()
