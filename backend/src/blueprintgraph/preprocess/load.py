from pathlib import Path

import cv2
import numpy as np


def load_grayscale(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise ValueError(f"Could not decode {path}")

    return image
