import pytest

from blueprintgraph.models import Opening, OpeningKind, Point


@pytest.mark.parametrize("kind", list(OpeningKind))
def test_only_windows_are_not_traversable(kind: OpeningKind) -> None:
    opening = Opening(kind=kind, position=Point(x=0, y=0), width_px=10)

    assert opening.is_traversable is (kind is not OpeningKind.WINDOW)
