"""Convert grayscale blueprints to binary images

The output has **ink as white (255)** and paper as black (0).
OpenCV's morphology and connected-components functions all treat white as
foreground, and blueprints are dark-on-light, so every stage after this one
depends on the inversion happening here.
"""

import cv2
import numpy as np

from blueprintgraph.settings import BinarizeMethod, BinarizeSettings
from blueprintgraph.units import mm_to_px


def _block_size_px(dpi: float, millimeters: float) -> int:
    """Adaptive-threshold neighborhood size in pixels, guaranteed odd and >= 3."""

    size = mm_to_px(millimeters, dpi)
    size = max(size, 3)

    if size % 2 == 0:
        size += 1

    return size


def _validate(image: np.ndarray) -> None:
    """Reject inputs OpenCV would reject later with a worse message."""

    if image.ndim != 2:
        raise ValueError(
            f"Expected a 2D grayscale image, got {image.ndim}D with shape {image.shape}",
        )

    if image.dtype != np.uint8:
        raise ValueError(f"Expected a uint8 image, got {image.dtype}")

    if image.size == 0:
        raise ValueError("Image is empty")


def binarize(image: np.ndarray, dpi: float = 300.0, settings: BinarizeSettings = BinarizeSettings()) -> np.ndarray:
    """Convert a grayscale image to binary with ink as white (255)."""

    _validate(image)

    if settings.method is BinarizeMethod.OTSU:
        _, binary_image = cv2.threshold(
            image,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
        )
        return binary_image

    return cv2.adaptiveThreshold(
        image,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        _block_size_px(dpi, settings.adaptive_block_mm),
        settings.adaptive_bias,
    )
