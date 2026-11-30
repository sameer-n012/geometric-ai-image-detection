"""
Training-free detection of AI-generated images from projective geometry.

========== Pipeline ==========
1. lines.py: detect line segments in the image (DeepSL)
2. vp.py: group lines into vanishing points (RANSAC)
3. camera.py: estimate camera parameters (focal length, principal point) from vanishing points
4. scores.py: compute 3 scores from the vanishing points and camera parameters
5. visualizer.py: draw lines, vanishing points, and camera parameters on the image


========== Coordinate Convention ==========
This convention should be used consistently by all code in this package.

Image coordinates are given in pixels, in the same format as OpenCV:
    - x increases to the right (column index), y increases downwards (row index)
    - The CENTER of the top-left pixel is (0, 0). This means the image covers
        [-0.5, W - 0.5] x [-0.5, H - 0.5] and the image center is
        ((W - 1) / 2, (H - 1) / 2).
    - An image size is always given as (width, height).

Arrays of line segments are float arrays of shape (N, 4). Each row
(x1, y1, x2, y2) represents one segment.

Homogeneous coordinates:
    - A point (x, y) is (x, y, 1) up to scale.
    - A point at infinity in direction (dx, dy) is (dx, dy, 0). Since vanishing
        points are stored as unit-norm 3-vectors, a VP at infinity (e.g. in the
        event of parallel image lines) does not require a special case.
    - A line is represented as (a, b, c) with a*x + b*y + c = 0.
    - `segments_to_lines` scales lines so that a^2 + b^2 = 1; then
        |a*x + b*y + c| is the distance of (x, y) from the line in pixels.
    - A homogenous point (x, y, w) is considered "at infinity" if |w| is at
        most epsilon times its norm. This is set in `INFINITY_TOLERANCE` and
        roughly corresponds to a distance of 1 / epsilon pixels from the origin.


The camera model is a pinhole camera with zero skew and square pixels:
    K = [[f, 0, px],
         [0, f, py],
         [0, 0,  1]]
    where f is given in pixels and (px, py) the principal point.
"""
from __future__ import annotations
import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]


INFINITY_TOLERANCE = 1e-9


def as_segments(segments: NDArray[np.floating] | list[list[float]]) -> FloatArray:
    """
    Return `segments` as a float64 array of shape (N, 4).
    Raise ValueError for a wrong shape.
    """
    arr = np.asarray(segments, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, 4), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"Segments must have shape (N, 4), got {arr.shape}")
    return arr


def image_center(image_size: tuple[int, int]) -> FloatArray:
    """
    Return the image center (x, y) for an image of size (width, height).
    """
    width, height = image_size
    return np.array([(width - 1) / 2.0, (height - 1) / 2.0])


def normalize_h(points: FloatArray) -> FloatArray:
    """
    Scale homogeneous vectors (shape (3,) or (N, 3)) to unit norm.
    Raise ValueError for a zero vector.
    """
    norms = np.linalg.norm(points, axis=-1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Cannot normalize a zero homogeneous vector")
    return points / norms


def is_finite_point(point: FloatArray) -> bool:
    """
    Return True if the homogeneous point (3,) is not at infinity.
    """
    unit = normalize_h(np.asarray(point, dtype=np.float64))
    return bool(abs(unit[2]) > INFINITY_TOLERANCE)


def to_euclidean(point: FloatArray) -> FloatArray:
    """
    Return (x, y) of a finite homogeneous point.
    Raise ValueError for a point at infinity.
    """
    p = np.asarray(point, dtype=np.float64)
    if not is_finite_point(p):
        raise ValueError(f"Point {p} is at infinity")
    return p[:2] / p[2]


def to_homogeneous(xy: FloatArray) -> FloatArray:
    """
    Return (x, y, 1) for points of shape (2,) or (N, 2).
    """
    xy = np.asarray(xy, dtype=np.float64)
    ones = np.ones(xy.shape[:-1] + (1,))
    return np.concatenate([xy, ones], axis=-1)


def segment_midpoints(segments: FloatArray) -> FloatArray:
    """
    Return the midpoints (N, 2) of segments (N, 4).
    """
    s = as_segments(segments)
    return (s[:, 0:2] + s[:, 2:4]) / 2.0


def segment_vectors(segments: FloatArray) -> FloatArray:
    """
    Return the vectors (N, 2) from the first to the second endpoint.
    """
    s = as_segments(segments)
    return s[:, 2:4] - s[:, 0:2]


def segment_lengths(segments: FloatArray) -> FloatArray:
    """
    Return the lengths (N,) of segments (N, 4) in pixels.
    """
    return np.linalg.norm(segment_vectors(segments), axis=1)


def segments_to_lines(segments: FloatArray) -> FloatArray:
    """
    Return the infinite lines (N, 3) through the segments, scaled so that a^2 + b^2 = 1.
    Raise ValueError if a segment has zero length.
    """
    s = as_segments(segments)
    p1 = to_homogeneous(s[:, 0:2])
    p2 = to_homogeneous(s[:, 2:4])
    lines = np.cross(p1, p2)
    ab = np.linalg.norm(lines[:, 0:2], axis=1)
    if np.any(ab == 0):
        raise ValueError("Segment has zero length")
    return lines / ab[:, None]
