from blueprintgraph.models import Point, Wall
from blueprintgraph.spatial import Grid, box_around, wall_box


def wall(x1: float, y1: float, x2: float, y2: float) -> Wall:
    return Wall(start=Point(x=x1, y=y1), end=Point(x=x2, y=y2), thickness_px=10)


def test_grid_finds_exactly_the_boxes_that_overlap() -> None:
    walls = [wall(0, 0, 1000, 0), wall(500, 500, 500, 900), wall(2000, 2000, 2100, 2000), wall(0, 40, 600, 40)]
    grid = Grid.of((wall_box(w) for w in walls), reach=20)

    assert grid.near(box_around([Point(x=490, y=10)], 20)) == [0]
    assert grid.near(box_around([Point(x=490, y=10)], 30)) == [0, 3]
    assert grid.near(box_around([Point(x=1500, y=1500)], 20)) == []


def test_grid_returns_items_in_the_order_they_were_added() -> None:
    """Callers break ties by list order, so the grid must keep it however cells are visited."""
    grid = Grid(cell=10)

    for x in (90, 5, 50, 30, 70):
        grid.add(box_around([Point(x=x, y=0)]))

    assert grid.near((0, -1, 100, 1)) == [0, 1, 2, 3, 4]


def test_grid_finds_boxes_much_larger_than_its_cells() -> None:
    grid = Grid(cell=1)
    grid.add(wall_box(wall(0, 0, 500, 0)))

    assert grid.near(box_around([Point(x=250, y=0.5)], 1)) == [0]
