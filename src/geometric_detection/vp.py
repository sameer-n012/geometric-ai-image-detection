"""
Vanishing point estimation using seeded RANSAC over line segments, then least-squares refit.

TODO: Implement. The return type `VanishingPoints` is already implemented.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from geometric_detection import FloatArray, normalize_h

UNASSIGNED = -1


class VanishingPoints:
    """
    Vanishing points of a single image and the assignment of segments to them.

    points: (K, 3) unit-norm homogeneous VPs, sorted by support (most segments first).
    labels: (N,), one per input segment: the index of its VP in `points`, or UNASSIGNED (-1).
    vertical: index of the vertical VP in `points`. It can be None if no VP was
        identified as vertical. All other VPs are considered horizontal directions.
    """

    def __init__(self, points: FloatArray, labels: NDArray[np.int_], vertical: int | None) -> None:

        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        lab = np.asarray(labels, dtype=np.int_).reshape(-1)

        if pts.shape[0] > 0:
            pts = normalize_h(pts)

        if lab.size and (lab.min() < UNASSIGNED or lab.max() >= pts.shape[0]):
            raise ValueError(f"labels must be in [-1, {pts.shape[0] - 1}]")

        if vertical is not None and not 0 <= vertical < pts.shape[0]:
            raise ValueError(f"vertical index {vertical} out of range for {pts.shape[0]} VPs")

        self.points = pts
        self.labels = lab
        self.vertical = vertical

    @property
    def count(self) -> int:
        """
        Number of vanishing points.
        """
        return int(self.points.shape[0])

    def support(self, index: int) -> int:
        """
        Number of segments assigned to VP `index`.
        """
        return int(np.count_nonzero(self.labels == index))

    def horizontal_indices(self) -> list[int]:
        """
        Indices of the non-vertical VPs, in order of support (most first).
        """
        others = [i for i in range(self.count) if i != self.vertical]
        return sorted(others, key=lambda i: -self.support(i))

    def __repr__(self) -> str:
        return f"VanishingPoints(count={self.count}, vertical={self.vertical}, segments={self.labels.size})"


def estimate_vps(
    segments: FloatArray,
    image_size: tuple[int, int],
    rng: np.random.Generator,
    *,
    max_vps: int = 3,
    inlier_angle_deg: float = 2.0,
    min_support: int = 10,
) -> VanishingPoints:
    """
    Find up to `max_vps` vanishing points using sequential RANSAC, then refit each on its inliers.

    Args:
        segments: (N, 4) segments.
        image_size: (width, height).
        rng: the random generator to use.
        max_vps: maximum number of VPs.
        inlier_angle_deg: a segment is considered an inlier of a VP if the angle
            between the segment and the line from its midpoint to the VP is at
            most this.
        min_support: drop VPs with fewer inlier segments.

    Returns:
        VanishingPoints with `vertical` set by `find_vertical`.
    """
    raise NotImplementedError("TODO")


def find_vertical(points: FloatArray, image_size: tuple[int, int]) -> int | None:
    """
    Return the index of the VP that best matches the image's vertical direction,
    or None. The VP whose direction from the image center is closest to the
    image y-axis, if that angle is below a threshold.
    """
    raise NotImplementedError("TODO")
