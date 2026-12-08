import cv2
import numpy as np
import pytest

from blueprintgraph.preprocess.clean import MAX_SAFE_GAP_MM, clean


def make_binary(width: int = 400, height: int = 300) -> np.ndarray:
    """A horizontal wall with a 6px brak, plus scattered single-pixel speckle."""

    image = np.zeros((height, width), dtype=np.uint8)
    image[100:106, 40 : width - 40] = 255
    image[103, 180:186] = 0

    rng = np.random.default_rng(3)
    image[rng.random((height, width)) < 0.002] = 255

    return image


def count_components(binary: np.ndarray) -> int:
    """Number of separate white blobs, excluding the background label."""

    count, _ = cv2.connectedComponents((binary > 0).astype(np.uint8))

    return count - 1


def test_speckle_is_removed() -> None:
    image = make_binary()

    assert count_components(image) > 100

    result = clean(image, dpi=300)

    assert count_components(result) == 1


def test_gap_in_wall_is_bridged() -> None:
    image = make_binary()

    assert image[103, 182] == 0

    result = clean(image, dpi=300)

    assert result[103, 182] == 255


def test_input_is_not_modified() -> None:
    image = make_binary()
    original = image.copy()

    clean(image, dpi=300)

    assert np.array_equal(image, original)


def test_rejects_gap_wide_enough_to_seal_doorways():
    with pytest.raises(ValueError, match="doorway"):
        clean(make_binary(), gap_mm=MAX_SAFE_GAP_MM)
