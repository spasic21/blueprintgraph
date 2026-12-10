# BlueprintGraph

BlueprintGraph turns a scanned floor plan into an editable, routable digital floor plan. It
reads a raster image of a 2D plan and finds the walls (as centrelines with a thickness),
windows, doors, stairs and rooms, then works out which rooms connect to which through their
doorways. The result is saved as JSON and exported as GeoJSON.

Detection is rule-based computer vision with OpenCV, measured against hand-labelled plans.
The project is at an early stage: the whole chain runs end to end, and each stage is being
made more accurate.

## What it does

`blueprintgraph.pipeline.detect_plan()` runs these steps in order:

1. **Binarize**: converts the image to black and white with Otsu thresholding (adaptive
   thresholding is available in `binarize()` but the pipeline doesn't use it). Ink becomes
   white.
2. **Wall bands**: finds thick, straight runs of ink and turns each into a wall segment
   with a centreline and a thickness.
3. **Stairs**: finds stacks of evenly spaced treads, and removes "walls" that are really a
   stair's hollow outline.
4. **Window bridging**: joins wall pieces separated by a window (a line runs across the
   gap) and records the window. Gaps with nothing across them stay open.
5. **Inline windows**: finds windows drawn as glass lines inside an unbroken wall.
6. **Junctions**: snaps each wall end onto the centreline of the wall it meets, so walls
   connect.
7. **Doorways**: records the gaps that walls leave open as doors.
8. **Rooms**: finds the floor areas that walls and doorways enclose, and links each doorway
   to the rooms on its two sides. That gives the room-to-room graph.

`to_floor_plan()` packages the result as a `FloorPlan`, and `export.geojson.to_geojson()`
converts it to GeoJSON.

No threshold is a fixed number of pixels. Sizes are given in millimetres on paper and
converted with the image's DPI, or as multiples of the measured pen width, so the same
settings work across scan resolutions.

Every threshold is in `settings.py`, grouped by step (`WallSettings`, `WindowSettings`,
`RoomSettings`, ...). `detect_plan()` takes a `PipelineSettings` holding them all, so you
only replace the values you want to try:

```python
detect_plan(gray, dpi, PipelineSettings(windows=WindowSettings(max_gap_mm=25)))
```

## Output

For each plan, `scripts/run_pipeline.py` writes to `outputs/<plan>/`:

| File | Contents |
|---|---|
| `plan.json` | The full result as a `FloorPlan`: FloorPlan > Floors > Rooms, Walls, Openings. This is the format an editor will load and save. |
| `plan.geojson` | The same as GeoJSON. Rooms are polygons; walls, doors and windows are lines. Each door's `connects` names the two rooms it joins (or `"outside"`). |
| `1_binary.png` to `6_rooms.png` | Debug images of each stage, ending with rooms, doorways and the room graph drawn over the scan. |

Other scripts add to the same folder: `evaluation.png` (`evaluate.py`), `labels.png`
(`labels.py show`) and `plan_from_geojson.png` (`draw_geojson.py`).

GeoJSON coordinates are image pixels with y flipped so the plan is upright, not longitude
and latitude. A `blueprintgraph` block at the top of the file records the units, DPI and
image height. GIS tools such as QGIS open it as a flat drawing.

## Usage

All commands run from the `backend/` folder.

```bash
cd backend

# Install everything, including pytest and ruff (the "dev" group, installed by default).
uv sync

# Run the pipeline on one image. The second argument is the scan's DPI (default 300).
uv run python scripts/run_pipeline.py data/folsom_second_floor.png 402

# Score labelled plans: all of labels/ by default, or the label files given.
# -v lists misses and false detections.
uv run python scripts/evaluate.py -v
uv run python scripts/evaluate.py labels/folsom_second_floor.json

# Redraw a plan from its GeoJSON alone, to check the export is complete.
uv run python scripts/draw_geojson.py outputs/folsom_second_floor/plan.geojson

# Start a label file from everything the pipeline finds (notes marked "auto"), add
# draft doors and rooms to an existing one, or draw one over its image.
uv run python scripts/labels.py draft data/plan.png 300
uv run python scripts/labels.py draft-rooms labels/plan.json
uv run python scripts/labels.py show labels/plan.json

uv run pytest
uv run ruff check .
uv run --with mypy mypy src   # mypy is not a project dependency
```

**Finding the DPI.** DPI is pixels per inch of paper. Measure a scale bar or a dimension
line in pixels and divide by its length on paper. For example, at 1/8" = 1'-0", a wall
marked 52'-4" is 6.54 in on paper. If it spans 2,664 px, the DPI is 2,664 / 6.54 ≈ 407.

## Evaluation

`labels/<plan>.json` holds hand labels for each test plan: wall centrelines; windows
and doors, jamb to jamb; and optionally rooms, as one named point inside each room, with
each door naming the two rooms it joins (or `"outside"`). `scripts/evaluate.py` matches
detections to labels one-to-one and reports:

- **Walls and windows:** precision, recall and F1 (walls by count and by length).
- **Doors:** precision, recall and F1, matched by position like windows.
- **Rooms:** how many labelled rooms were found on their own, merged with another
  (usually a wall that leaks) or missed, and how many detected rooms are extra (a piece
  of a split room, or not a room).
- **Links:** for each door found, whether it joins the right two rooms.
- **Corrections:** roughly how many edits a user would make to turn the detection into
  the truth: each wrong or missed wall, window and door, each room fix, and each wrong link.

It also draws `outputs/<plan>/evaluation.png`: green for found, red for missed, orange
for false or extra, magenta for merged rooms and wrongly linked doors.

- Labels whose note starts with `auto` are drafts that haven't been reviewed.
  `evaluate.py` warns about them.
- `tests/test_regression.py` runs the whole pipeline on Folsom, the synthetic plan and
  `test_blueprint`, and fails if a wall, window or door score drops below its floor, walls
  stop connecting, fewer rooms are found or joined, or more corrections are needed.
- Door and room labels: the synthetic plan's are exact (from its known geometry). Folsom's
  are unreviewed drafts from `labels.py draft-rooms`; check them with `labels.py show`.
- `labels/bullard_house_first_floor.json` is an empty placeholder, and Bullard's second
  floor has no labels yet. The placeholder doesn't load, so `evaluate.py` with no
  arguments stops on it. Until it's filled in or removed, pass the label files to score.
- Current scores and what has been tried are in `results.md`.

## Current limitations

- **No real-world scale yet.** Everything is in pixels, and the DPI must be supplied.
- **Axis-aligned walls only,** with no deskew.
- **Fireplaces and chimney masses break the walls they sit in.** This causes missed
  windows, false doors and rooms that leak.
- **Walls shorter than about 10 mm on paper are missed,** unless they sit across a doorway
  from another wall and are at least 5 mm long (those are recovered).
- **Every open gap is recorded as a door.** Doors aren't told apart from archways, and
  swing direction isn't detected.
- **Confidence isn't computed yet,** so every detection from the default pipeline has
  confidence 1.0.
- **One floor per image.**
- **Doors and rooms are only checked against reviewed labels on the synthetic plan;**
  Folsom's door and room labels are still drafts.

## Libraries

| Library | Purpose |
|---|---|
| **OpenCV** (`opencv-python-headless`) | Thresholding, morphology, connected components, distance transforms, drawing |
| **NumPy** | Array operations |
| **Pydantic** | The data models, validation and JSON serialization |
| **Pytest** | Tests |
| **Ruff** | Linting and formatting |
| **mypy** | Type checking (not installed by `uv sync`; run with `uv run --with mypy`) |

## Project structure

Paths are relative to `backend/`.

```
src/blueprintgraph/
    settings.py         # Every pipeline threshold, grouped by step
    models.py           # Data models: Point, Wall, Opening, Room, Floor, FloorPlan
    geometry.py         # Shared geometry: axes along a wall, crossings, distances
    spatial.py          # Grid index: nearby walls and ends without comparing every pair
    units.py            # Paper millimetres to pixels, via DPI
    pipeline.py         # detect_plan() and to_floor_plan(): every step in order
    preprocess/
        load.py         # Image loading
        binarize.py     # Grayscale to binary (adaptive or Otsu)
        pen.py          # Pen width, which scales the wall thresholds
    detect/
        masks.py        # Thick-ink and horizontal/vertical line masks
        bands.py        # Walls from thick ink bands
        openings.py     # Window bridging and inline windows
        stairs.py       # Stair detection and removal of stair outlines
        junctions.py    # Snapping wall ends together; corners, tees, crosses
        doors.py        # Doorways between free wall ends
        rooms.py        # Rooms, door-to-room links, the room graph
        strip.py        # Sampling the ink in a strip along a wall
    evaluation/
        labels.py       # Label file format (walls, windows)
        score.py        # Matching and precision/recall/F1
    export/
        geojson.py      # FloorPlan to GeoJSON
    debug/
        overlay.py      # Drawing walls, windows, doors, rooms and the graph
scripts/
    run_pipeline.py     # Run the pipeline on one image and write all outputs
    evaluate.py         # Score the pipeline against the labelled plans
    draw_geojson.py     # Redraw a plan from its GeoJSON file
    labels.py           # Draft label files from detections, or draw labels over an image
labels/                 # Hand labels for the test plans
tests/                  # Test suite
data/                   # Sample plan images
outputs/                # Generated per-plan results and debug images
results.md              # Scores per plan and what has been tried
```

## Sample plans

- **Folsom House (second floor) and Bullard Home (first and second floors)** are scans of
  measured drawings from the Historic American Buildings Survey (HABS) in the Library of
  Congress collection. They are public domain.
- **The synthetic plan** was generated from known geometry, so its labels are exact. The
  script that made it is no longer in the repository, so the image and labels are fixed
  files.

## Requirements

- Python >= 3.12