"""
Line segment detection using DeepLSD

TODO: Implement
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from geometric_detection import FloatArray

# Segments shorter than this length in pixels are noise and should be dropped.
# TODO: tune this parameter
DEFAULT_MIN_LENGTH = 20.0


def detect_lines(image: NDArray[np.uint8], *, min_length: float = DEFAULT_MIN_LENGTH) -> FloatArray:
    """
    Detect line segments in an image.

    Args:
        image: (H, W) grayscale or (H, W, 3) for RGB.
        min_length: drop segments shorter than this (in pixels).

    Returns:
        Float array (N, 4), one row (x1, y1, x2, y2) per segment. N may be 0.
    """
    raise NotImplementedError("TODO")


def filter_short(segments: FloatArray, min_length: float) -> FloatArray:
    """
    Return only the segments with length >= min_length pixels.
    """
    raise NotImplementedError("TODO")
