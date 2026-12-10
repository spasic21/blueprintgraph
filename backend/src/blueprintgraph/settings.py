"""Every tuning value in the detection pipeline, in one place, grouped by step.

Each step function takes its own group (e.g. bridge_windows() takes
WindowSettings), so a step can be run and tested on its own. detect_plan()
takes a PipelineSettings holding all the groups. To try different values,
replace only the ones you are changing:

    detect_plan(gray, dpi, PipelineSettings(windows=WindowSettings(max_gap_mm=25)))

Units: names ending in _mm are millimetres on paper (converted to pixels with
the scan's DPI), _mm2 square millimetres on paper, _pens multiples of the
measured pen width, _degrees angles. Unsuffixed values are counts or ratios.

All groups are frozen, so a default instance can be shared safely.
"""

from dataclasses import dataclass, field
from enum import StrEnum


class BinarizeMethod(StrEnum):
    OTSU = "otsu"
    ADAPTIVE = "adaptive"


@dataclass(frozen=True)
class BinarizeSettings:
    """Turning the grayscale scan into ink and paper (preprocess/binarize.py)."""

    method: BinarizeMethod = BinarizeMethod.OTSU
    adaptive_block_mm: float = 5.0  # ADAPTIVE only: neighbourhood each threshold is taken over
    adaptive_bias: int = 10  # ADAPTIVE only: how much darker than its neighbourhood ink must be


@dataclass(frozen=True)
class InkSettings:
    """Separating thick ink (walls) from pen lines (detect/masks.py: thick_ink)."""

    fill_pens: float = 1.5  # closing that joins hatching and grain into solid bands
    min_wall_pens: float = 2.5  # opening that removes anything thinner than this


@dataclass(frozen=True)
class WallSettings:
    """Walls from thick bands of ink (detect/bands.py)."""

    min_length_mm: float = 5.0  # shortest wall (the kernel is at least 1.5 x max_thickness_mm)
    max_thickness_mm: float = 6.5  # thicker bands are dropped
    min_aspect: float = 2.5  # length / thickness: walls are long and thin, chimneys boxy
    kernel_thicknesses: float = 1.5  # line kernels are at least this many max_thickness_mm long

    # Double walls: two thin parallel strips drawn as one wall (e.g. a sliding door's
    # pocket) are merged. A real space between two walls is far wider than this gap.
    double_max_gap_mm: float = 1.5  # widest gap between the strips' faces
    double_min_overlap: float = 0.8  # share of the shorter strip the other must run alongside
    double_angle_tolerance_degrees: float = 2.0  # how far from parallel the strips may be

    # Text: a wall is one continuous piece of ink; bold lettering read as a wall is many.
    min_ink_ratio: float = 1.0  # longest piece of ink under a wall, as a multiple of its length


@dataclass(frozen=True)
class StairSettings:
    """Finding stairs, and dropping walls that are a stair's outline (detect/stairs.py)."""

    min_treads: int = 4
    min_tread_mm: float = 5.0  # shortest tread line
    min_step_mm: float = 1.5  # closest tread spacing
    max_step_mm: float = 10.0  # widest tread spacing
    step_tolerance: float = 0.3  # how far each step may differ from the first, as a share of it
    min_tread_overlap: float = 0.6  # how much neighbouring treads must overlap, as a share of the shorter
    min_depth: float = 0.4  # flight depth / tread length: rules out shallow stacks like a bed end

    outline_margin_steps: float = 1.5  # how far a stair's box is grown, to reach its outline
    outline_min_share: float = 0.7  # share of a wall inside a stair's box for it to be an outline
    outline_strip_thicknesses: float = 0.75  # strip checked either side of a wall, in its thicknesses
    outline_max_channel: float = 0.18  # emptiest row between its lines (see clear_channel) to be hollow
    outline_line: float = 0.8  # ink share along a row for it to count as a drawn line


@dataclass(frozen=True)
class WindowSettings:
    """Windows: bridged across wall gaps, and drawn inside unbroken walls (detect/openings.py)."""

    strip_thicknesses: float = 0.75  # strip checked either side of a wall, in its thicknesses

    # Bridging: gaps between pieces of one wall.
    max_gap_mm: float = 30.0  # widest gap that can be a window
    min_coverage: float = 0.8  # share of the gap one line along the wall must span
    end_margin: float = 0.1  # share of the gap ignored at each end, where jamb lines sit
    angle_tolerance_degrees: float = 2.0  # how far from parallel two pieces of one wall may be

    # Inline: glass lines drawn inside an unbroken wall.
    min_lines: int = 3  # separate lines that must run along the window
    min_run_mm: float = 3.0  # shortest run of ink along the wall that counts as a line
    min_width_mm: float = 5.0  # narrowest window
    line_coverage: float = 0.8  # share of a stretch a row must ink to count as a line
    clear_gap: float = 0.3  # a row inked at most this much separates two lines
    extra_lines: int = 2  # lines beyond the wall's usual count that mark glass
    min_hatch: float = 0.05  # median share of short marks for a wall to count as hatched
    hatch_drop: float = 0.5  # share of the wall's hatching below which it has stopped (a window)


@dataclass(frozen=True)
class JunctionSettings:
    """Snapping wall ends onto the walls they meet (detect/junctions.py)."""

    reach: float = 1.0  # how far an end may move, and overshoot, in wall thicknesses


@dataclass(frozen=True)
class DoorSettings:
    """Doorways between free wall ends (detect/doors.py)."""

    max_width_mm: float = 40.0  # widest doorway
    angle_tolerance_degrees: float = 10.0  # how far from facing each other two ends may point
    max_blocked_share: float = 0.25  # share of a doorway that may run inside another wall's body

    # Short wall pieces across a doorway, too short for the wall detector's kernels.
    stub_min_length_mm: float = 5.0  # shortest piece; handwritten digits are shorter
    stub_min_fill: float = 0.6  # share of the wall's thickness its ink must fill, all along it

    # Free wall ends that stop short of where the drawing ends the wall (extend_wall_ends).
    end_max_thicknesses: float = 3.0  # furthest an end may move, in wall thicknesses
    end_min_closing: float = 0.8  # share of the wall's width the line closing its end must cover
    end_min_fill: float = 0.25  # least ink inside each stretch moved over, as a share of the body's


@dataclass(frozen=True)
class RoomSettings:
    """Rooms, and which rooms each doorway joins (detect/rooms.py)."""

    min_area_mm2: float = 30.0  # smaller enclosed patches are slivers, not rooms
    simplify_mm: float = 0.5  # how far a room's outline may stray from the floor's edge
    link_reach: float = 3.0  # how far to look past a doorway for a room, in wall thicknesses


@dataclass(frozen=True)
class PipelineSettings:
    """Settings for every step of detect_plan()."""

    binarize: BinarizeSettings = field(default_factory=BinarizeSettings)
    ink: InkSettings = field(default_factory=InkSettings)
    walls: WallSettings = field(default_factory=WallSettings)
    stairs: StairSettings = field(default_factory=StairSettings)
    windows: WindowSettings = field(default_factory=WindowSettings)
    junctions: JunctionSettings = field(default_factory=JunctionSettings)
    doors: DoorSettings = field(default_factory=DoorSettings)
    rooms: RoomSettings = field(default_factory=RoomSettings)
