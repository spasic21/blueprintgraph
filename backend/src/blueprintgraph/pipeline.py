"""The detection pipeline, in one place.

Every script and test that wants walls, windows and stairs from an image calls
detect_plan(). The order of the steps matters (stair outlines must go before
bridging, bridged windows must be known before the inline pass), so it is
written once here rather than repeated in each script.
"""

from dataclasses import dataclass

import numpy as np

from blueprintgraph.detect.bands import BandDetection, detect_walls_from_bands, drop_text_walls, merge_double_walls
from blueprintgraph.detect.doors import extend_wall_ends, find_doorway_stubs, find_doorways
from blueprintgraph.detect.junctions import Junction, find_junctions, snap_walls
from blueprintgraph.detect.masks import thick_ink
from blueprintgraph.detect.openings import bridge_windows, find_inline_windows
from blueprintgraph.detect.rooms import find_rooms
from blueprintgraph.detect.stairs import Stair, find_stairs, remove_stair_walls
from blueprintgraph.models import Floor, FloorPlan, Opening, Room, Wall
from blueprintgraph.preprocess.binarize import binarize
from blueprintgraph.preprocess.pen import pen_width_px
from blueprintgraph.settings import PipelineSettings


@dataclass(frozen=True)
class Detection:
    """Everything the pipeline found in one plan, plus the images it worked from."""

    walls: list[Wall]
    windows: list[Opening]
    doors: list[Opening]
    rooms: list[Room]
    stairs: list[Stair]
    junctions: list[Junction]
    binary: np.ndarray
    bands: BandDetection  # the wall masks, kept for debugging
    pen_width: float  # typical stroke width in pixels, measured from 'binary'


def detect_plan(gray: np.ndarray, dpi: float, settings: PipelineSettings = PipelineSettings()) -> Detection:
    """Find the walls, windows and stairs in a grayscale plan image.

    Steps, in order:
    1. Binarize: ink becomes white, paper black.
    2. Wall bands: thick, straight runs of ink become wall pieces, all walls of
        one direction at one shared angle (exactly 0 unless the scan is rotated).
        Pieces that are really bold lettering (separate letters, not one line of
        ink) are dropped.
    3. Stairs: stacks of treads are found, and wall pieces that are really a
        stair's outline are dropped. Then walls drawn as two thin strips (a
        sliding door's pocket) are merged into one, after stair outlines are
        gone, since those are drawn as two lines too.
    4. Bridging: wall pieces separated by a window are joined, and the window
        recorded. Gaps that are not windows stay open.
    5. Inline windows: windows drawn inside an unbroken wall are added.
    6. Junctions: wall ends are snapped onto the walls they meet, so the walls
        connect, and the meeting points are listed.
    7. Doorways: free wall ends are moved out to where the drawing ends the
        wall, and short wall pieces across a doorway, too short for step 2, are
        recovered; then the gaps that walls leave open are recorded.
    8. Rooms: the areas that walls and doorways enclose are found, and each
        doorway is linked to the rooms on its two sides.

    The pen width and the thick-ink mask are measured once here and shared by
    the wall and stair steps, which both need them. Every tuning value comes
    from 'settings' (see settings.py).
    """

    binary = binarize(gray, dpi, settings.binarize)
    pen = pen_width_px(binary)
    thick = thick_ink(binary, settings.ink, pen=pen)
    bands = detect_walls_from_bands(binary, dpi, settings.walls, thick=thick)

    stairs = find_stairs(binary, dpi, settings.stairs, thick=thick)
    pieces = drop_text_walls(bands.walls, binary, settings.walls)
    pieces = remove_stair_walls(pieces, stairs, binary, settings.stairs)
    pieces = merge_double_walls(pieces, dpi, settings.walls)

    walls, windows = bridge_windows(pieces, binary, dpi, settings.windows)
    windows = windows + find_inline_windows(walls, binary, dpi, known=windows, settings=settings.windows)

    walls = snap_walls(walls, settings.junctions)
    junctions = find_junctions(walls)
    walls = extend_wall_ends(walls, junctions, binary, pen, settings.doors)
    junctions = find_junctions(walls)

    stubs = find_doorway_stubs(walls, junctions, thick, dpi, settings.doors)

    if stubs:
        walls = walls + stubs
        junctions = find_junctions(walls)

    doors = find_doorways(walls, junctions, dpi, settings.doors)
    rooms, doors = find_rooms(walls, doors, binary.shape, dpi, settings.rooms)

    return Detection(
        walls=walls,
        windows=windows,
        doors=doors,
        rooms=rooms,
        stairs=stairs,
        junctions=junctions,
        binary=binary,
        bands=bands,
        pen_width=pen,
    )


def to_floor_plan(found: Detection, source_uri: str, dpi: float) -> FloorPlan:
    """Package a detection as a FloorPlan: the form that is saved, exported and edited.

    Everything goes on one floor, level 0. Doors and windows share the floor's
    `openings` list; `kind` tells them apart. Stairs and junctions are working
    data and are not part of the plan.
    """

    floor = Floor(rooms=found.rooms, walls=found.walls, openings=[*found.doors, *found.windows])

    return FloorPlan(source_uri=source_uri, dpi=dpi, floors=[floor])