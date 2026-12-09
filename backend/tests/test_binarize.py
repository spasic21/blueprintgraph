import numpy as np
import pytest

from blueprintgraph.preprocess.binarize import _block_size_px, binarize
from blueprintgraph.settings import BinarizeMethod, BinarizeSettings

DPI_RANGE = [72, 96, 150, 200, 300, 400, 600]


def make_plan(width: int = 300, height: int = 200) -> np.ndarray:
    """Light page with a known dark horizontal band at rows 50-53."""

    image = np.full((height, width), 240, dtype=np.uint8)
    image[50:54, 20 : width - 20] = 35

    return image


def test_block_size_is_always_odd_add_at_least_three() -> None:
    for dpi in DPI_RANGE:
        size = _block_size_px(dpi, BinarizeSettings().adaptive_block_mm)

        assert size % 2 == 1, f"Even block size {size} at {dpi} dpi"
        assert size >= 3


def test_ink_becomes_white_and_paper_black() -> None:
    image = make_plan()

    for method in BinarizeMethod:
        result = binarize(image, dpi=300, settings=BinarizeSettings(method=method))

        assert (result[50:54, 20:280] == 255).all(), f"{method} lost the ink"
        assert (result[0:40, :] == 0).all(), f"{method} called blank paper ink"


def test_rejects_color_image() -> None:
    with pytest.raises(ValueError):
        binarize(np.zeros((10, 10, 3), dtype=np.uint8))
